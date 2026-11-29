from pathlib import Path

from sqlalchemy.orm import Session

from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import AudioFile
from earnings_signal.schemas import FixtureManifest


ROOT = Path(__file__).resolve().parents[2]


def test_fixture_audio_processing_stores_quality_and_artifacts(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    import_local_transcript(sessions, manifest.company, manifest.call,
                            manifest.transcript, ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    with sessions.begin() as db:
        row = db.get(AudioFile, audio_id)
        row.quality_metrics = {**row.quality_metrics,
                               "rss_published_at": "2026-08-26T21:00:00+00:00",
                               "rss_guid": "fixture-guid", "date_anomaly": False}
    path, quality, plots = process_registered_audio(
        sessions, audio_id, ROOT / manifest.audio.path,
        tmp_path / "processed", tmp_path / "outputs", 16000, 1, 0.8,
    )
    assert path.exists()
    assert quality.duration_seconds == 12
    assert all(Path(plot).exists() for plot in plots.values())
    with sessions() as db:
        row = db.get(AudioFile, audio_id)
        assert row.sample_rate_hz == 16000
        assert row.quality_metrics["speaker_alignment_status"] == "unverified"
        assert row.quality_metrics["rss_published_at"] == "2026-08-26T21:00:00+00:00"
        assert row.quality_metrics["rss_guid"] == "fixture-guid"
        assert row.quality_metrics["date_anomaly"] is False
