from datetime import datetime, timezone

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AudioFile, Company, DataSource, EarningsCall, Signal
from earnings_signal.validation.timing_db import evidence_from_database


def test_database_evidence_keeps_the_four_times_separate(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'db.sqlite'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="co", ticker="ABC", name="ABC"))
        db.add(EarningsCall(id="call", company_id="co", fiscal_quarter="Q1",
                            call_date=datetime(2025, 3, 20, 3, 10, tzinfo=timezone.utc)))
        db.add(DataSource(id="src", call_id="call", provider_name="podscan_rss_castify_media", file_type="audio/mpeg",
                          collected_at=datetime(2026, 11, 20, 15, 0, tzinfo=timezone.utc), quality_status="ok",
                          content_hash="h"))
        db.add(AudioFile(id="aud", call_id="call", data_source_id="src", duration_seconds=3712.4,
                         quality_metrics={"rss_published_at": "2025-03-20T03:10:00+00:00"}))
        db.add(Signal(id="sig", call_id="call", direction="unavailable", model_version="m", config_hash="c",
                      created_at=datetime(2026, 11, 21, 9, 0, tzinfo=timezone.utc)))
    with sessions() as db:
        row = evidence_from_database(db, ["call"])["call"]
    assert row["recording_duration_seconds"] == "3712.4"
    assert row["publisher_published_at"] == "2025-03-20T03:10:00+00:00"
    assert row["publisher_source"].endswith("podscan_rss_castify_media")
    assert row["project_imported_at"].startswith("2026-11-20T15:00")
    assert row["signal_ready_at"].startswith("2026-11-21T09:00") and row["signal_ready_source"] == "signals.created_at"
    engine.dispose()
