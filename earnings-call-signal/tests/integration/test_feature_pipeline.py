from pathlib import Path
from sqlalchemy import select, func

from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.features.pipeline import run_audio_only_feature_pipeline, run_feature_pipeline
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import AcousticFeature, AgentRun, EvidenceSpan, LinguisticFeature, Speaker, Transcript
from earnings_signal.schemas import (DiarizationResult, DiarizedTurn, FixtureManifest,
                                     TranscriptSegmentSchema, TranscriptionResult)
from earnings_signal.validation.evidence import verify_evidence_span
from earnings_signal.models import TranscriptSegment


ROOT = Path(__file__).resolve().parents[2]


def test_feature_pipeline_stores_evidence_and_quality_flags(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    standard, _, _ = process_registered_audio(sessions, audio_id, ROOT / manifest.audio.path,
                                               tmp_path / "processed", tmp_path / "outputs", 16000, 1, 0.8)
    with sessions() as db:
        rows = db.scalars(select(TranscriptSegment).where(TranscriptSegment.call_id == manifest.call.id).order_by(TranscriptSegment.sequence_number)).all()
        timed = [TranscriptSegmentSchema(id=r.id, call_id=r.call_id, speaker_id=r.speaker_id,
                                         speaker_name=r.speaker_name, speaker_role=r.speaker_role,
                                         segment_type=r.segment_type, start_time=r.start_time,
                                         end_time=r.end_time, text=r.text, source=r.source,
                                         confidence=r.confidence) for r in rows]
    transcription = TranscriptionResult(mode="existing_transcript_timestamps", model_version="mock-v1", segments=timed)
    first = run_feature_pipeline(sessions, manifest.call.id, audio_id, standard, transcription,
                                 audio_source_status="synthetic_non_speech")
    second = run_feature_pipeline(sessions, manifest.call.id, audio_id, standard, transcription,
                                  audio_source_status="synthetic_non_speech")
    assert first == second
    assert first["linguistic_assessments"] == 1
    assert first["acoustic_segments"] == 4
    assert first["aligned_speaker_turns"] == 0
    with sessions() as db:
        assert db.scalar(select(func.count()).select_from(AgentRun)) == 3
        assert db.scalar(select(func.count()).select_from(LinguisticFeature)) >= 4
        assert db.scalar(select(func.count()).select_from(AcousticFeature)) > 0
        assert db.scalar(select(func.count()).select_from(Transcript).where(Transcript.format == "whisper_json")) == 1
        evidence = db.scalars(select(EvidenceSpan)).all()
        assert evidence
        assert all(span.start_time is None for span in evidence)
        for span in evidence:
            segment = db.get(TranscriptSegment, span.segment_id)
            assert verify_evidence_span(segment.text, span.exact_text, span.char_start, span.char_end)
        acoustic = db.scalars(select(AcousticFeature)).all()
        assert all(f.quality_flag in {"synthetic_non_speech", "unavailable"} for f in acoustic)


def test_audio_only_pipeline_persists_unknown_speaker_and_acoustic_rows(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'audio_only.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    transcription = TranscriptionResult(
        mode="mock", model_version="mock-audio-only",
        segments=[TranscriptSegmentSchema(
            id=f"model-segment-{index}", call_id=manifest.call.id, speaker_id=None,
            speaker_name=None, speaker_role="unknown", segment_type="unknown",
            start_time=float(index * 2), end_time=float(index * 2 + 1), text="fixture speech",
            source="mock", confidence=0.9)
            for index in range(2)],
    )
    result = run_audio_only_feature_pipeline(
        sessions, manifest.call.id, audio_id, ROOT / manifest.audio.path,
        transcription, "synthetic_non_speech")
    assert result["transcription_segments"] == 2
    assert result["acoustic_features"] > 0
    assert result["speaker_status"] == "unknown_without_diarization"
    with sessions() as db:
        stored = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.transcript_id == result["transcript_id"])).all()
        acoustic = db.scalars(select(AcousticFeature).where(
            AcousticFeature.audio_file_id == audio_id)).all()
        assert len(stored) == 2 and all(row.speaker_id is None for row in stored)
        assert acoustic and all(row.quality_flag in {"synthetic_non_speech", "unavailable"}
                                 for row in acoustic)


def test_audio_only_pipeline_persists_anonymous_diarization_clusters(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'diarized.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)

    class FixedDiarizationProvider:
        def diarize(self, audio_path):
            return DiarizationResult(
                provider="mock_diarization", model_version="fixed-v1",
                turns=[DiarizedTurn(start_time=0, end_time=1, speaker_label="SPEAKER_00"),
                       DiarizedTurn(start_time=2, end_time=3, speaker_label="SPEAKER_01")])

    transcription = TranscriptionResult(
        mode="mock", model_version="mock-audio-only-diarized",
        segments=[TranscriptSegmentSchema(
            id=f"diarized-model-segment-{index}", call_id=manifest.call.id, speaker_id=None,
            speaker_name=None, speaker_role="unknown", segment_type="unknown",
            start_time=float(index * 2), end_time=float(index * 2 + 1), text="fixture speech",
            source="mock", confidence=0.9)
            for index in range(2)],
    )
    result = run_audio_only_feature_pipeline(
        sessions, manifest.call.id, audio_id, ROOT / manifest.audio.path,
        transcription, "synthetic_non_speech", FixedDiarizationProvider())
    assert result["speaker_status"] == "anonymous_clusters_roles_unverified"
    assert result["diarization_assigned_segments"] == 2
    with sessions() as db:
        speakers = db.scalars(select(Speaker).where(Speaker.call_id == manifest.call.id)).all()
        diarization_run = db.scalar(select(AgentRun).where(
            AgentRun.call_id == manifest.call.id, AgentRun.agent_name == "speaker_diarization"))
        stored = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.transcript_id == result["transcript_id"])).all()
        clusters = [speaker for speaker in speakers if speaker.name in {"SPEAKER_00", "SPEAKER_01"}]
        assert {speaker.name for speaker in clusters} == {"SPEAKER_00", "SPEAKER_01"}
        assert all(speaker.role == "unknown" and speaker.identity_confidence is None for speaker in clusters)
        assert diarization_run is not None and diarization_run.status == "completed"
        assert len(stored) == 2 and all(row.speaker_id for row in stored)
