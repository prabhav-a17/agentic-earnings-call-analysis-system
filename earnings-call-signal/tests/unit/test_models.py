from datetime import datetime, timezone

from sqlalchemy import inspect

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Base, Company, DataSource, EarningsCall, Transcript
from earnings_signal.models.ids import stable_id


def test_expected_tables_exist(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_schema(engine)
    assert set(inspect(engine).get_table_names()) == {
        "companies", "earnings_calls", "data_sources", "audio_files", "transcripts",
        "transcript_segments", "speakers", "analyst_questions", "management_answers",
        "linguistic_features", "acoustic_features", "historical_baselines",
        "contradiction_flags", "signals", "evidence_spans", "agent_runs",
        "validation_results", "human_reviews", "audit_logs",
    }
    assert len(Base.metadata.tables) == 19


def test_stable_ids_and_minimal_call_roundtrip(tmp_path):
    assert stable_id("company", "ACME") == stable_id("company", "ACME")
    assert stable_id("company", "ACME") != stable_id("company", "OTHER")
    engine = create_db_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_schema(engine)
    Session = session_factory(engine)
    with Session.begin() as db:
        db.add(Company(id=stable_id("company", "ACME"), ticker="ACME", name="Acme Research Co"))
        db.add(EarningsCall(id=stable_id("call", "ACME", "2026Q3"), company_id=stable_id("company", "ACME"), fiscal_quarter="2026Q3", call_date=datetime(2026, 10, 29, tzinfo=timezone.utc)))
    with Session.begin() as db:
        db.add(DataSource(id="source-1", call_id=stable_id("call", "ACME", "2026Q3"), provider_name="local_file", file_type="text/plain", local_path="data/fixtures/acme_2026q3.txt", content_hash="sha256:example", quality_status="fixture", collected_at=datetime.now(timezone.utc)))
        db.add(Transcript(id="transcript-1", call_id=stable_id("call", "ACME", "2026Q3"), data_source_id="source-1", original_text="Example", format="text/plain"))
    with Session() as db:
        assert db.get(Company, stable_id("company", "ACME")).ticker == "ACME"
        assert db.get(Transcript, "transcript-1").original_text == "Example"
