import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy import select, func

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.models import (AnalystQuestion, ManagementAnswer, Transcript,
                                    TranscriptSegment, Speaker, DataSource, AudioFile,
                                    Company, EarningsCall)
from earnings_signal.schemas import FixtureManifest


ROOT = Path(__file__).resolve().parents[2]


def test_fixture_import_is_idempotent_and_links_qa(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'call.db'}")
    create_schema(engine)
    Session = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    path = ROOT / manifest.transcript.path
    first = import_local_transcript(Session, manifest.company, manifest.call, manifest.transcript, path)
    second = import_local_transcript(Session, manifest.company, manifest.call, manifest.transcript, path)
    assert first == second
    assert first.segment_count == 4
    assert first.question_count == first.answer_count == 1
    with Session() as db:
        assert db.scalar(select(func.count()).select_from(Transcript)) == 1
        assert db.scalar(select(func.count()).select_from(TranscriptSegment)) == 4
        assert db.scalar(select(func.count()).select_from(Speaker)) == 3
        assert db.scalar(select(func.count()).select_from(DataSource)) == 1
        question = db.scalar(select(AnalystQuestion))
        answer = db.scalar(select(ManagementAnswer))
        assert answer.question_id == question.id
        assert db.scalar(select(Transcript)).original_text == path.read_text()


def test_import_rejects_changed_file_without_overwrite(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'call.db'}")
    create_schema(engine)
    Session = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    altered = tmp_path / "changed.json"
    altered.write_text(json.dumps({"segments": [{"text": "Changed"}]}))
    with pytest.raises(ValueError, match="hash"):
        import_local_transcript(Session, manifest.company, manifest.call, manifest.transcript, altered)
    with Session() as db:
        assert db.scalar(select(func.count()).select_from(Transcript)) == 0


def test_transcript_import_preserves_call_date_publication_quality(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'call.db'}")
    create_schema(engine)
    Session = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    call = manifest.call.model_copy(update={"id": "podcast-call", "company_id": "podcast-company"})
    company = manifest.company.model_copy(update={"id": "podcast-company", "ticker": "TEST"})
    with Session.begin() as db:
        db.add(Company(id=company.id, ticker=company.ticker, name=company.name))
        db.add(EarningsCall(id=call.id, company_id=company.id, fiscal_quarter="Q3",
                            call_date=call.call_date, workflow_state="downloaded",
                            data_quality_status="publication_date_proxy"))
    transcript = manifest.transcript.model_copy(update={"quality_status": "downloaded_unprocessed"})
    transcript_file = tmp_path / "transcript.json"
    transcript_payload = json.loads((ROOT / transcript.path).read_text(encoding="utf-8"))
    transcript_payload["call_id"] = call.id
    transcript_file.write_text(json.dumps(transcript_payload), encoding="utf-8")
    transcript = transcript.model_copy(update={
        "content_hash": "sha256:" + hashlib.sha256(transcript_file.read_bytes()).hexdigest()
    })
    import_local_transcript(Session, company, call, transcript, transcript_file)
    with Session() as db:
        stored_call = db.get(EarningsCall, call.id)
        assert stored_call.data_quality_status == "publication_date_proxy"
        assert stored_call.workflow_state == "segmented"
    engine.dispose()


def test_audio_registration_keeps_hash_and_is_idempotent(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'call.db'}")
    create_schema(engine)
    Session = session_factory(engine)
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    import_local_transcript(Session, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    first = register_local_audio(Session, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    second = register_local_audio(Session, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    assert first == second
    with Session() as db:
        assert db.scalar(select(func.count()).select_from(AudioFile)) == 1
        assert db.get(AudioFile, first).quality_metrics["status"] == "not_analyzed_phase_2"
