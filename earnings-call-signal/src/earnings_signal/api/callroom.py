"""Build the Callroom view from stored calls, transcript turns, and audio features."""

from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from earnings_signal.models import (AcousticFeature, AgentRun, AnalystQuestion, AudioFile,
                                    Company, DataSource, EarningsCall, ManagementAnswer,
                                    Speaker, Transcript, TranscriptSegment)


METRICS = ("words_per_minute", "speaking_rate", "pause_count", "average_pause_duration",
           "long_pause_count", "pitch_mean", "pitch_variance", "pitch_range", "rms_energy",
           "vocal_energy", "segment_duration")
ALIGNED_FLAGS = {"text_audio_aligned", "human_alignment_reviewed"}


def _iso(value):
    return value.isoformat() if value is not None else None


def _seconds(start, end):
    return {"start_seconds": start, "end_seconds": end,
            "precision": "aligned_turn_window"} if start is not None and end is not None else None


def _latest_assessment(root: Path, call_id: str) -> dict:
    files = sorted((root / "data/processed").glob(f"{call_id}_linguistic_assessments_*.json"),
                   key=lambda item: item.stat().st_mtime, reverse=True)
    for path in files:
        try:
            artifact = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if artifact.get("assessments"):
            return artifact
    return {}


def _latest_ticker_run(root: Path, ticker: str, call_id: str) -> dict:
    matches = []
    for path in (root / "data/outputs").glob(f"ticker_agent_{ticker.lower()}_*.json"):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if call_id in (manifest.get("call_ids") or []):
            matches.append(manifest)
    return max(matches, key=lambda row: row.get("started_at", ""), default={})


def _audio_values(db: Session, call_id: str, segment_id: str) -> dict:
    rows = db.scalars(select(AcousticFeature).where(
        AcousticFeature.call_id == call_id,
        AcousticFeature.segment_id == segment_id,
        AcousticFeature.quality_flag.in_(ALIGNED_FLAGS),
        AcousticFeature.value.is_not(None),
    )).all()
    return {row.name: {"value": row.value, "unit": row.unit, "method": row.method}
            for row in rows}


def _audio_window(db: Session, call_id: str, segment_id: str) -> dict | None:
    row = db.scalars(select(AcousticFeature).where(
        AcousticFeature.call_id == call_id,
        AcousticFeature.segment_id == segment_id,
        AcousticFeature.quality_flag.in_(ALIGNED_FLAGS),
        AcousticFeature.start_time.is_not(None),
        AcousticFeature.end_time.is_not(None),
    ).limit(1)).first()
    if row is None:
        return None
    return {"audio_file_id": row.audio_file_id, "start_seconds": row.start_time,
            "end_seconds": row.end_time, "precision": "automatically_aligned_turn_window"}


def _history_for_answer(db: Session, call: EarningsCall, speaker_name: str,
                        metric_name: str, unit: str, method: str) -> dict:
    company_calls = db.scalars(select(EarningsCall).where(
        EarningsCall.company_id == call.company_id,
        EarningsCall.call_date < call.call_date,
    ).order_by(EarningsCall.call_date.desc())).all()
    observations = {}
    normalized = " ".join(speaker_name.casefold().split())
    for prior in company_calls:
        speakers = db.scalars(select(Speaker).where(
            Speaker.call_id == prior.id, Speaker.role == "management")).all()
        matched = [row for row in speakers
                   if " ".join((row.name or "").casefold().split()) == normalized]
        if len(matched) != 1:
            continue
        # Keep this comparison strictly to management Q&A answers, excluding prepared remarks.
        answer_ids = set(db.scalars(select(ManagementAnswer.segment_id).where(
            ManagementAnswer.call_id == prior.id,
            ManagementAnswer.speaker_id == matched[0].id,
        )).all())
        # Some imported transcripts have not yet materialized ManagementAnswer rows.
        if not answer_ids:
            answer_ids = set(db.scalars(select(TranscriptSegment.id).where(
                TranscriptSegment.call_id == prior.id,
                TranscriptSegment.speaker_id == matched[0].id,
                TranscriptSegment.speaker_role == "management",
                TranscriptSegment.segment_type == "management_answer",
            )).all())
        if not answer_ids:
            continue
        feature_rows = db.scalars(select(AcousticFeature).where(
            AcousticFeature.call_id == prior.id,
            AcousticFeature.segment_id.in_(answer_ids),
            AcousticFeature.name == metric_name,
            AcousticFeature.unit == unit,
            AcousticFeature.method == method,
            AcousticFeature.quality_flag.in_(ALIGNED_FLAGS),
            AcousticFeature.value.is_not(None),
        ).order_by(AcousticFeature.created_at, AcousticFeature.id)).all()
        for row in feature_rows:
            observations[(prior.id, row.segment_id)] = float(row.value)
    values = list(observations.values())
    call_ids = sorted({call_id for call_id, _ in observations})
    mean = sum(values) / len(values) if values else None
    example = None
    if values:
        key = min(observations, key=lambda key: (abs(observations[key] - mean), key))
        example = {"call_id": key[0], "segment_id": key[1], "value": observations[key]}
    return {"mean": mean, "min": min(values, default=None), "max": max(values, default=None),
            "example": example, "turn_count": len(values), "call_count": len(call_ids),
            "call_ids": call_ids,
            "identity_basis": "transcript_name_match; voice identity not independently verified"}


def build_callroom_report(db: Session, call_id: str, root: Path, model_provider: str = "") -> dict:
    call = db.get(EarningsCall, call_id)
    if call is None:
        raise LookupError(call_id)
    company = db.get(Company, call.company_id)
    transcripts = db.scalars(select(Transcript).where(Transcript.call_id == call_id)).all()
    transcript = next((row for row in reversed(transcripts) if row.format != "whisper_json"),
                      transcripts[-1] if transcripts else None)
    source = db.get(DataSource, transcript.data_source_id) if transcript else None
    segments = (db.scalars(select(TranscriptSegment).where(
        TranscriptSegment.call_id == call_id,
        *((TranscriptSegment.transcript_id == transcript.id,) if transcript else ()),
    ).order_by(TranscriptSegment.sequence_number)).all())
    segment_map, audio_turns, qa_links, metric_history = {}, [], defaultdict(list), defaultdict(list)
    history_cache = {}
    audio_rows = db.scalars(select(AudioFile).where(AudioFile.call_id == call_id).order_by(AudioFile.created_at)).all()
    speakers = {row.id: row for row in db.scalars(select(Speaker).where(Speaker.call_id == call_id)).all()}
    questions = db.scalars(select(AnalystQuestion).where(AnalystQuestion.call_id == call_id)).all()
    answers = db.scalars(select(ManagementAnswer).where(ManagementAnswer.call_id == call_id)).all()
    question_ids = {row.segment_id for row in questions}
    question_segment_by_id = {row.id: row.segment_id for row in questions}
    answer_question = {row.segment_id: question_segment_by_id[row.question_id]
                       for row in answers if row.question_id in question_segment_by_id}
    for answer in answers:
        question_segment_id = question_segment_by_id.get(answer.question_id)
        if question_segment_id:
            qa_links[question_segment_id].append(answer.segment_id)
    # Preserve imported segment labels even if question/answer link rows were not created.
    question_ids.update(row.id for row in segments if row.segment_type == "analyst_question")
    ordered_questions = [row for row in segments if row.id in question_ids]
    for segment in segments:
        section = {"prepared_remarks": "prepared_remarks", "analyst_question": "analyst_question",
                   "management_answer": "management_answer"}.get(segment.segment_type, segment.segment_type)
        speaker = speakers.get(segment.speaker_id)
        segment_map[segment.id] = {
            "segment_id": segment.id, "section": section,
            "speaker": segment.speaker_name or (speaker.name if speaker else None),
            "speaker_verified": bool(speaker and speaker.identity_confidence is not None and
                                     speaker.identity_confidence >= 0.8),
            "text": segment.text, "window": _seconds(segment.start_time, segment.end_time),
            "is_summary": False,
        }
        if section not in {"management_answer", "prepared_remarks"}:
            continue
        metrics = _audio_values(db, call_id, segment.id)
        if not metrics:
            continue
        audio_window = _audio_window(db, call_id, segment.id)
        audio_turns.append({"segment_id": segment.id, "speaker": segment_map[segment.id]["speaker"],
                            "section": section,
                            "window": audio_window,
                            "audio_url": (f"/api/calls/{call_id}/segments/{segment.id}/review-audio"
                                          if audio_window else None),
                            "metrics": metrics,
                            "quality_warnings": ([] if segment_map[segment.id]["speaker_verified"]
                                                 else ["speaker identity not independently verified"]),
                            "speaker_verified": segment_map[segment.id]["speaker_verified"]})
        if section == "management_answer" and segment_map[segment.id]["speaker"]:
            for metric_name in METRICS:
                if metric_name not in metrics:
                    continue
                measurement = metrics[metric_name]
                cache_key = (segment_map[segment.id]["speaker"], metric_name, measurement["unit"], measurement["method"])
                if cache_key not in history_cache:
                    history_cache[cache_key] = _history_for_answer(db, call, *cache_key)
                history = history_cache[cache_key]
                if history["turn_count"]:
                    metric_history[segment.id].append({"metric": metric_name, **history})
    # Link imported management answers to the closest preceding analyst question if explicit links are absent.
    for answer in (row for row in segments if row.segment_type == "management_answer"):
        if answer.id in answer_question:
            continue
        prior = [q for q in ordered_questions if q.sequence_number < answer.sequence_number]
        if prior:
            qa_links[prior[-1].id].append(answer.id)
    artifact = _latest_assessment(root, call_id)
    raw_assessments = artifact.get("assessments") or []
    assessments = []
    for row in raw_assessments:
        question_id = row.get("question_id")
        segment_id = question_segment_by_id.get(question_id, question_id)
        if segment_id in question_ids:
            assessments.append({**row, "question_id": segment_id})
    assessed_questions = {row["question_id"] for row in assessments}
    recordings = {audio.id: {"quality": audio.quality_metrics or {},
                             "duration_seconds": audio.duration_seconds,
                             "sample_rate_hz": audio.sample_rate_hz, "channels": audio.channels}
                 for audio in audio_rows}
    sections = defaultdict(list)
    for turn in audio_turns:
        sections[turn["section"]].append(turn)
    section_summary = {}
    management_counts = defaultdict(int)
    for segment in segments:
        if segment.segment_type in {"management_answer", "prepared_remarks"}:
            management_counts[segment.segment_type] += 1
    for name, turns in sections.items():
        metric_rows = {}
        for metric_name in METRICS:
            values = [turn["metrics"][metric_name]["value"] for turn in turns
                      if metric_name in turn["metrics"]]
            if values:
                metric_rows[metric_name] = {"value": sum(values) / len(values),
                                            "unit": turns[0]["metrics"][metric_name].get("unit")}
        section_summary[name] = {"aligned_turns": len(turns), "management_turns": management_counts[name],
                                 "metrics": metric_rows}
    agent_runs = db.scalars(select(AgentRun).where(AgentRun.call_id == call_id)).all()
    ticker = company.ticker if company else ""
    ticker_run = _latest_ticker_run(root, ticker, call_id) if ticker else {}
    try:
        runtime = (datetime.fromisoformat(ticker_run["finished_at"]) -
                   datetime.fromisoformat(ticker_run["started_at"])).total_seconds()
        if runtime < 0:
            runtime = None
    except (KeyError, TypeError, ValueError):
        runtime = None
    current_qa_count = sum(1 for row in segments if row.segment_type == "analyst_question")
    linked_answer_count = len({answer for linked in qa_links.values() for answer in linked})
    answered_question_count = sum(1 for linked in qa_links.values() if linked)
    audio_valid = sum(1 for row in audio_rows if (row.quality_metrics or {}).get("status") == "ok")
    warnings = []
    if audio_valid < len(audio_rows):
        warnings.append(f"{len(audio_rows) - audio_valid} registered audio file(s) were unavailable or failed checks.")
    unverified = sum(1 for row in speakers.values() if row.role == "management" and
                     (row.identity_confidence is None or row.identity_confidence < 0.8))
    if unverified:
        warnings.append("Speaker names are transcript labels; voice identities have not been independently verified.")
    if not assessments:
        warnings.append("No structured Q&A assessment artifact was found for this call.")
    elif len(assessed_questions) < current_qa_count:
        warnings.append(f"Q&A assessment coverage: {len(assessed_questions)} of {current_qa_count} analyst questions.")
    provider = (model_provider or "").lower()
    cost = {"direct_api_usd": 0.0, "note": "Local inference; electricity and hardware cost not included."} if provider in {"ollama", "local", "local_rules"} else {"direct_api_usd": None, "note": "Provider cost was not recorded for this run."}
    return {
        "schema_version": 2,
        "transcript_analysis_status": "completed" if transcript and segments else "partial",
        "call": {"call_id": call.id, "ticker": company.ticker if company else None,
                 "company_name": company.name if company else None, "quarter": call.fiscal_quarter,
                 "call_date": _iso(call.call_date), "transcript_id": transcript.id if transcript else None,
                 "transcript_source": ({"provider": source.provider_name, "url": source.source_url,
                                        "quality": source.quality_status, "content_hash": source.content_hash}
                                       if source else None),
                 "segments": segment_map, "qa_links": dict(qa_links),
                 "audio": {"turns": audio_turns, "sections": section_summary,
                           "recordings": recordings}},
        "transcript_analysis": {"claims": [], "assessments": assessments,
                                "warnings": warnings, "successful_groups": len(assessed_questions),
                                "analysis_groups": current_qa_count},
        "additional_features": {"qa_voice_history": dict(metric_history)},
        "claim_audit": [], "external_fact_check_performed": False,
        "evaluation": {"runtime_seconds": runtime,
                       "runtime_label": ("Latest ticker research run (may cover multiple calls)"
                                         if runtime is not None else "Not recorded: run manifest unavailable"),
                       "run_id": ticker_run.get("run_id"), "run_status": ticker_run.get("status"),
                       "cost": cost,
                       "questions": current_qa_count, "linked_answers": linked_answer_count,
                       "answered_questions": answered_question_count,
                       "answer_link_coverage": (answered_question_count / current_qa_count
                                                if current_qa_count else None),
                       "aligned_management_turns": sum(1 for row in audio_turns
                                                      if row["section"] == "management_answer"),
                       "reviewed_by_human": False,
                       "status": "partial" if warnings else "complete"},
        "quality_warnings": warnings,
        "earlier_quarters": [],
    }
