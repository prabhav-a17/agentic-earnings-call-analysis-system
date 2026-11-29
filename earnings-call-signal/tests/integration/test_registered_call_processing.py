"""Database-backed call processing integration test using the local fixture."""

from pathlib import Path

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import EarningsCall
from earnings_signal.schemas import FixtureManifest
from earnings_signal.workflow import process_registered_call

ROOT = Path(__file__).resolve().parents[2]


def test_registered_call_processing_runs_quality_and_transcript_features(tmp_path):
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    engine = create_db_engine(f"sqlite:///{tmp_path / 'workflow.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)

    result = process_registered_call(
        sessions, manifest.call.id, tmp_path / "processed", tmp_path / "outputs",
        16000, 1.0, 0.8,
    )
    assert result["status"] == "completed"
    assert result["source_transcript_available"] is True
    assert result["transcription_enabled"] is False
    assert "whisper_not_enabled_no_timestamped_audio_transcription" in result["warnings"]
    assert result["audio_files"][0]["feature_mode"] == "transcript_only"
    assert result["audio_files"][0]["features"]["linked_answers"] >= 1
    assert Path(result["audio_files"][0]["standardized_path"]).is_file()
    with sessions() as db:
        assert db.get(EarningsCall, manifest.call.id).workflow_state == "features_extracted"
    engine.dispose()
