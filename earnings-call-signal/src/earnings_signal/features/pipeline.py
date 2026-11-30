"""Phase 4 feature agents and append-only storage for one local call."""

from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select
import json
from sqlalchemy.orm import Session, sessionmaker

from earnings_signal.agents.linguistic import assess_answer, detect_potential_inconsistencies
from earnings_signal.features.acoustic import UNITS, extract_turn_features
from earnings_signal.features.alignment import align_turns_to_transcription
from earnings_signal.models import (
    AcousticFeature, AgentRun, AnalystQuestion, AudioFile, ContradictionFlag,
    EvidenceSpan, LinguisticFeature, ManagementAnswer, Transcript, TranscriptSegment, ValidationResult,
    Speaker,
)
from earnings_signal.models.ids import stable_id
from earnings_signal.providers.interfaces import DiarizationProvider, LinguisticProvider
from earnings_signal.providers.linguistic import LocalRulesLinguisticProvider
from earnings_signal.schemas import DiarizationResult, TranscriptSegmentSchema, TranscriptionResult
from earnings_signal.validation.evidence import verify_evidence_span


LINGUISTIC_VERSION = "local_rules_v1"
ACOUSTIC_VERSION = "numpy_fft_v1"


def run_linguistic_only(sessions: sessionmaker[Session], call_id: str,
                        linguistic_provider: LinguisticProvider | None = None) -> dict[str, int]:
    """Extract Q&A features when a historical transcript exists without timed audio."""
    with sessions() as db:
        source = db.scalar(select(Transcript).where(Transcript.call_id == call_id,
                                                     Transcript.format != "whisper_json"))
        if source is None:
            raise ValueError("source transcript must be imported first")
        source_id = source.id
    _run_linguistic(sessions, call_id, source_id, linguistic_provider)
    with sessions() as db:
        count = db.scalar(select(func.count()).select_from(LinguisticFeature).where(
            LinguisticFeature.call_id == call_id)) or 0
        return {"linguistic_features": count, "linked_answers": count // 5}


def _schema(row: TranscriptSegment) -> TranscriptSegmentSchema:
    return TranscriptSegmentSchema(
        id=row.id, call_id=row.call_id, speaker_id=row.speaker_id, speaker_name=row.speaker_name,
        speaker_role=row.speaker_role, segment_type=row.segment_type,
        start_time=row.start_time, end_time=row.end_time, text=row.text,
        source=row.source, confidence=row.confidence,
    )


def persist_transcription(
    sessions: sessionmaker[Session], call_id: str, audio_id: str, result: TranscriptionResult,
) -> tuple[str, list[TranscriptSegmentSchema]]:
    """Store timestamped model output beside the original PDF transcript."""
    transcript_id = stable_id("transcript", call_id, audio_id, result.model_version, result.mode)
    with sessions.begin() as db:
        audio = db.get(AudioFile, audio_id)
        if audio is None or audio.call_id != call_id:
            raise ValueError("audio is not registered to this call")
        if any(segment.call_id != call_id for segment in result.segments):
            raise ValueError("transcription contains a segment from another call")
        prior = db.get(Transcript, transcript_id)
        if prior is None:
            db.add(Transcript(id=transcript_id, call_id=call_id, data_source_id=audio.data_source_id,
                              original_text=result.model_dump_json(), format="whisper_json",
                              transcription_confidence=result.transcription_confidence))
            for index, segment in enumerate(result.segments):
                if segment.speaker_id:
                    existing_speaker = db.get(Speaker, segment.speaker_id)
                    if existing_speaker is None:
                        db.add(Speaker(id=segment.speaker_id, call_id=call_id,
                                       name=segment.speaker_name,
                                       role=segment.speaker_role or "unknown",
                                       identity_confidence=None))
                    elif existing_speaker.call_id != call_id:
                        raise ValueError("transcription speaker belongs to a different call")
                db.add(TranscriptSegment(
                    id=stable_id("whisper_db_segment", transcript_id, str(index)),
                    call_id=call_id, transcript_id=transcript_id, speaker_id=segment.speaker_id,
                    speaker_name=segment.speaker_name,
                    speaker_role=segment.speaker_role or "unknown", segment_type=segment.segment_type,
                    start_time=segment.start_time, end_time=segment.end_time,
                    text=segment.text, source=segment.source, confidence=segment.confidence,
                    sequence_number=index,
                ))
        elif prior.original_text != result.model_dump_json():
            raise ValueError("existing transcription differs; no overwrite performed")
    with sessions() as db:
        rows = db.scalars(select(TranscriptSegment).where(TranscriptSegment.transcript_id == transcript_id).order_by(TranscriptSegment.sequence_number)).all()
        return transcript_id, [_schema(row) for row in rows]


def _run_linguistic(sessions: sessionmaker[Session], call_id: str, pdf_transcript_id: str,
                    linguistic_provider: LinguisticProvider | None = None) -> list[dict]:
    provider = linguistic_provider or LocalRulesLinguisticProvider()
    version = provider.model_version
    run_id = stable_id("agent_run", call_id, pdf_transcript_id, version)
    with sessions() as db:
        if db.get(AgentRun, run_id):
            return []
        rows = db.scalars(select(TranscriptSegment).where(TranscriptSegment.transcript_id == pdf_transcript_id).order_by(TranscriptSegment.sequence_number)).all()
        segments = {row.id: _schema(row) for row in rows}
        prepared = [segment for segment in segments.values() if segment.segment_type == "prepared_remarks"]
        answers = [segment for segment in segments.values() if segment.segment_type == "management_answer"]
        links = db.execute(select(AnalystQuestion.segment_id, ManagementAnswer.segment_id).join(
            ManagementAnswer, ManagementAnswer.question_id == AnalystQuestion.id
        ).where(AnalystQuestion.call_id == call_id)).all()
    start = datetime.now(timezone.utc)
    analyses = [(segments[qid], segments[aid], provider.assess_answer(segments[qid], segments[aid]))
                for qid, aid in links]
    for _, answer, assessment in analyses:
        for evidence in assessment.evidence_spans:
            if not verify_evidence_span(answer.text, evidence.text, evidence.char_start, evidence.char_end):
                raise ValueError("linguistic agent returned evidence absent from transcript")
    flags = detect_potential_inconsistencies(prepared, answers)
    output_refs: list[str] = []
    with sessions.begin() as db:
        if db.get(AgentRun, run_id):
            return
        for question, answer, assessment in analyses:
            metrics = {
                "directness": assessment.directness_score,
                "linguistic_evasiveness": assessment.evasion_score,
                "hedging": assessment.hedging_score,
                "topic_avoidance": assessment.topic_avoidance_score,
                "unanswered_questions": float(not assessment.answered_directly),
            }
            for name, value in metrics.items():
                feature_id = stable_id("linguistic_feature", run_id, answer.id, name)
                db.add(LinguisticFeature(id=feature_id, call_id=call_id, segment_id=answer.id,
                                         name=name, value=value, unit="score_0_to_1",
                                         method=version,
                                         quality_flag=("heuristic_low_confidence" if version == LINGUISTIC_VERSION
                                                       else "llm_evidence_verified"),
                                         agent_run_id=run_id))
                output_refs.append(feature_id)
            for index, evidence in enumerate(assessment.evidence_spans):
                evidence_id = stable_id("evidence", run_id, answer.id, str(index))
                db.add(EvidenceSpan(id=evidence_id, call_id=call_id, segment_id=answer.id,
                                    exact_text=evidence.text, char_start=evidence.char_start,
                                    char_end=evidence.char_end, start_time=None, end_time=None,
                                    quality_flag="text_verified_audio_time_unavailable"))
                output_refs.append(evidence_id)
        for flag in flags:
            flag_id = stable_id("contradiction", run_id, flag.topic, flag.prepared_segment_id, flag.answer_segment_id)
            db.add(ContradictionFlag(id=flag_id, call_id=call_id, topic=flag.topic,
                                     prepared_segment_id=flag.prepared_segment_id,
                                     answer_segment_id=flag.answer_segment_id,
                                     score=flag.contradiction_score, explanation=flag.explanation,
                                     confidence=flag.confidence, agent_run_id=run_id))
            output_refs.append(flag_id)
        agent_name = "linguistic_local_rules" if version == LINGUISTIC_VERSION else f"linguistic_{version.split(':')[0]}"
        db.add(AgentRun(id=run_id, call_id=call_id, agent_name=agent_name,
                        model_version=version, code_version="0.1.0", started_at=start,
                        ended_at=datetime.now(timezone.utc), status="completed", attempt=1,
                        input_refs=[pdf_transcript_id], output_refs=output_refs,
                        confidence=(round(sum(a.confidence for _, _, a in analyses) / len(analyses), 3)
                                    if analyses else None)))
    return [assessment.model_dump() for _, _, assessment in analyses]


def _run_acoustic(
    sessions: sessionmaker[Session], call_id: str, audio_id: str,
    transcript_id: str, segments: list[TranscriptSegmentSchema], audio_path: Path,
    audio_source_status: str,
) -> None:
    run_id = stable_id("agent_run", call_id, transcript_id, audio_id, ACOUSTIC_VERSION)
    with sessions() as db:
        if db.get(AgentRun, run_id):
            return
    started = datetime.now(timezone.utc)
    feature_rows = []
    for segment in segments:
        for name, feature in extract_turn_features(audio_path, segment).items():
            flag = feature.quality_flag
            if audio_source_status == "synthetic_non_speech" and flag != "timestamp_invalid":
                flag = "unavailable" if feature.value is None else "synthetic_non_speech"
            feature_rows.append(AcousticFeature(
                id=stable_id("acoustic_feature", run_id, segment.id, name),
                call_id=call_id, segment_id=segment.id, audio_file_id=audio_id,
                name=name, value=feature.value, unit=feature.unit, method=feature.method,
                start_time=segment.start_time, end_time=segment.end_time,
                quality_flag=flag, error_message=feature.error_message, agent_run_id=run_id,
            ))
    with sessions.begin() as db:
        db.add_all(feature_rows)
        db.add(AgentRun(id=run_id, call_id=call_id, agent_name="acoustic_numpy_fft",
                        model_version=ACOUSTIC_VERSION, code_version="0.1.0", started_at=started,
                        ended_at=datetime.now(timezone.utc), status="completed", attempt=1,
                        input_refs=[audio_id, transcript_id], output_refs=[row.id for row in feature_rows],
                        confidence=0.0 if audio_source_status == "synthetic_non_speech" else 0.5))


def _run_aligned_acoustic(
    sessions: sessionmaker[Session], call_id: str, audio_id: str,
    source_transcript_id: str, model_transcript_id: str,
    model_segments: list[TranscriptSegmentSchema], audio_path: Path,
    audio_source_status: str, artifact_dir: Path | None,
) -> list:
    run_id = stable_id("agent_run", call_id, audio_id, source_transcript_id, model_transcript_id, "text_alignment_v1")
    with sessions() as db:
        source_rows = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.transcript_id == source_transcript_id
        ).order_by(TranscriptSegment.sequence_number)).all()
        source_segments = [_schema(row) for row in source_rows]
        audio = db.get(AudioFile, audio_id)
        duration = audio.duration_seconds
        if duration is None:
            raise ValueError("audio quality must be checked before alignment")
        existing = db.get(AgentRun, run_id)
    aligned = align_turns_to_transcription(source_segments, model_segments, duration)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        path = artifact_dir / f"{call_id}_text_audio_alignment_v1.json"
        if not path.exists():
            path.write_text(json.dumps([item.model_dump() for item in aligned], indent=2), encoding="utf-8")
    if existing:
        return aligned
    started = datetime.now(timezone.utc)
    outputs = []
    with sessions.begin() as db:
        run = AgentRun(id=run_id, call_id=call_id, agent_name="acoustic_text_aligned",
                       model_version="text_alignment_v1", code_version="0.1.0", started_at=started,
                       ended_at=None, status="running", attempt=1,
                       input_refs=[source_transcript_id, model_transcript_id, audio_id],
                       output_refs=[], confidence=None)
        db.add(run)
        for source_segment, mapping in zip(source_segments, aligned):
            validation_id = stable_id("alignment_validation", run_id, source_segment.id)
            db.add(ValidationResult(id=validation_id, call_id=call_id, check_name="text_audio_alignment",
                                    status="passed" if mapping.status == "aligned" and audio_source_status != "synthetic_non_speech" else "warning",
                                    details=mapping.model_dump()))
            outputs.append(validation_id)
            timed = source_segment.model_copy(update={"start_time": mapping.start_time, "end_time": mapping.end_time})
            values = extract_turn_features(audio_path, timed) if mapping.status == "aligned" else None
            for name in UNITS:
                feature = values[name] if values else None
                feature_id = stable_id("aligned_acoustic_feature", run_id, source_segment.id, name)
                if mapping.status != "aligned":
                    value, flag, error = None, "alignment_uncertain", f"text/audio alignment status: {mapping.status}"
                else:
                    value = feature.value
                    flag = feature.quality_flag if feature.value is None else "text_audio_aligned"
                    error = feature.error_message
                    if audio_source_status == "synthetic_non_speech" and value is not None:
                        flag = "synthetic_non_speech"
                db.add(AcousticFeature(id=feature_id, call_id=call_id, segment_id=source_segment.id,
                                       audio_file_id=audio_id, name=name, value=value,
                                       unit=UNITS[name],
                                       method="numpy_fft_v1+text_alignment_v1",
                                       start_time=mapping.start_time, end_time=mapping.end_time,
                                       quality_flag=flag, error_message=error, agent_run_id=run_id))
                outputs.append(feature_id)
            if (mapping.status == "aligned" and source_segment.segment_type == "management_answer"
                    and audio_source_status != "synthetic_non_speech"):
                spans = db.scalars(select(EvidenceSpan).where(
                    EvidenceSpan.call_id == call_id, EvidenceSpan.segment_id == source_segment.id,
                    EvidenceSpan.quality_flag == "text_verified_audio_time_unavailable"
                )).all()
                for span in spans:
                    evidence_id = stable_id("aligned_evidence", run_id, span.id)
                    db.add(EvidenceSpan(id=evidence_id, call_id=call_id, segment_id=source_segment.id,
                                        exact_text=span.exact_text, char_start=span.char_start,
                                        char_end=span.char_end, start_time=mapping.start_time,
                                        end_time=mapping.end_time, quality_flag="aligned_turn_window"))
                    outputs.append(evidence_id)
        run.ended_at = datetime.now(timezone.utc)
        run.status = "completed"
        run.output_refs = outputs
        run.confidence = (0.0 if audio_source_status == "synthetic_non_speech" else
                          round(sum(item.match_coverage for item in aligned if item.status == "aligned") / max(1, len(aligned)), 3))
    return aligned


def run_feature_pipeline(
    sessions: sessionmaker[Session], call_id: str, audio_id: str,
    audio_path: str | Path, transcription: TranscriptionResult, audio_source_status: str,
    artifact_dir: str | Path | None = None,
    linguistic_provider: LinguisticProvider | None = None,
) -> dict[str, int]:
    with sessions() as db:
        source = db.scalar(select(Transcript).where(Transcript.call_id == call_id, Transcript.format != "whisper_json"))
        if source is None:
            raise ValueError("source transcript must be imported first")
        source_id = source.id
    model_transcript_id, model_segments = persist_transcription(sessions, call_id, audio_id, transcription)
    provider = linguistic_provider or LocalRulesLinguisticProvider()
    assessment_outputs = _run_linguistic(sessions, call_id, source_id, provider)
    _run_acoustic(sessions, call_id, audio_id, model_transcript_id, model_segments,
                  Path(audio_path), audio_source_status)
    aligned = _run_aligned_acoustic(sessions, call_id, audio_id, source_id, model_transcript_id,
                                    model_segments, Path(audio_path), audio_source_status,
                                    Path(artifact_dir) if artifact_dir else None)
    if artifact_dir:
        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        artifact_version = provider.model_version.replace(":", "_").replace("/", "_")
        artifact = Path(artifact_dir) / f"{call_id}_linguistic_assessments_{artifact_version}.json"
        if not artifact.exists():
            with sessions() as db:
                source_rows = db.scalars(select(TranscriptSegment).where(TranscriptSegment.transcript_id == source_id)).all()
                by_id = {row.id: _schema(row) for row in source_rows}
                assessments = assessment_outputs
                flags = [flag.model_dump() for flag in detect_potential_inconsistencies(
                    [s for s in by_id.values() if s.segment_type == "prepared_remarks"],
                    [s for s in by_id.values() if s.segment_type == "management_answer"])]
                artifact.write_text(json.dumps({"method": provider.model_version, "assessments": assessments,
                                                "potential_inconsistencies": flags}, indent=2), encoding="utf-8")
    with sessions() as db:
        def count(model):
            return db.scalar(select(func.count()).select_from(model).where(model.call_id == call_id)) or 0
        return {
            "linguistic_assessments": count(LinguisticFeature) // 5,
            "linguistic_features": count(LinguisticFeature),
            "acoustic_segments": len(model_segments),
            "aligned_speaker_turns": (0 if audio_source_status == "synthetic_non_speech" else
                                      sum(item.status == "aligned" for item in aligned)),
            "alignment_warnings": (len(aligned) if audio_source_status == "synthetic_non_speech" else
                                   sum(item.status != "aligned" for item in aligned)),
            "acoustic_features": count(AcousticFeature),
            "evidence_spans": count(EvidenceSpan),
            "potential_inconsistencies": count(ContradictionFlag),
        }


def run_audio_only_feature_pipeline(
    sessions: sessionmaker[Session], call_id: str, audio_id: str,
    audio_path: str | Path, transcription: TranscriptionResult,
    audio_source_status: str, diarization_provider: DiarizationProvider | None = None,
) -> dict[str, object]:
    """Persist a sourced-call transcription and extract timed acoustic features.

    This path is for calls that do not yet have an independently sourced and
    speaker-labeled transcript. Optional diarization adds anonymous voice
    clusters only; role and person identity remain unknown. Linguistic and
    contradiction analysis are not run on this audio-only path.
    """
    diarization_result = None
    diarization_summary = {"assigned_segments": 0,
                           "unassigned_segments": len(transcription.segments),
                           "speaker_status": "unknown_without_diarization",
                           "warnings": []}
    failure_message = None
    if diarization_provider is not None:
        try:
            diarization_result = diarization_provider.diarize(audio_path)
            from earnings_signal.diarization.assignment import assign_diarized_speakers
            assigned, diarization_summary = assign_diarized_speakers(
                call_id, transcription.segments, diarization_result)
            transcription = transcription.model_copy(update={
                "mode": f"{transcription.mode}+diarized",
                "segments": assigned,
                "warnings": list(transcription.warnings) + list(diarization_result.warnings),
            })
        except Exception as exc:
            failure_message = str(exc)[:500]
    transcript_id, segments = persist_transcription(sessions, call_id, audio_id, transcription)
    if diarization_provider is not None:
        _record_diarization_run(sessions, call_id, audio_id, transcript_id,
                                diarization_result, segments, failure_message)
    _run_acoustic(sessions, call_id, audio_id, transcript_id, segments,
                  Path(audio_path), audio_source_status)
    with sessions() as db:
        return {
            "transcript_id": transcript_id,
            "transcription_segments": len(segments),
            "acoustic_features": db.scalar(select(func.count()).select_from(AcousticFeature).where(
                AcousticFeature.call_id == call_id, AcousticFeature.audio_file_id == audio_id)) or 0,
            "speaker_status": diarization_summary["speaker_status"],
            "diarization_assigned_segments": diarization_summary["assigned_segments"],
            "warnings": list(transcription.warnings) + list(diarization_summary["warnings"]) + (
                ["diarization_failed_speakers_left_unknown"] if failure_message else []) + [
                "audio_only_path_no_linguistic_features",
                "speaker_identity_not_verified"],
            "diarization_error": failure_message,
        }


def _record_diarization_run(sessions, call_id, audio_id, transcript_id,
                            result: DiarizationResult | None,
                            segments: list[TranscriptSegmentSchema], error: str | None) -> None:
    provider = result.provider if result else "configured_diarization_provider"
    model_version = result.model_version if result else "unknown"
    run_id = stable_id("agent_run", call_id, audio_id, transcript_id,
                       provider, model_version, "diarization_v1")
    with sessions.begin() as db:
        if db.get(AgentRun, run_id) is not None:
            return
        now = datetime.now(timezone.utc)
        db.add(AgentRun(
            id=run_id, call_id=call_id, agent_name="speaker_diarization",
            model_version=model_version, code_version="diarization_v1",
            started_at=now, ended_at=now,
            status="failed" if error else "completed", attempt=1,
            input_refs=[audio_id, transcript_id],
            output_refs=[segment.id for segment in segments if segment.speaker_id],
            confidence=None, error_message=error,
        ))
