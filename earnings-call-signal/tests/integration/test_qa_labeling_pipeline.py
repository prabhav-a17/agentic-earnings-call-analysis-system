from datetime import datetime, timezone
from html import escape

from sqlalchemy import select

from earnings_signal.agents.qa_labeling import run_labeling
from earnings_signal.agents.sourcing import PROVIDER_NAME
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AgentRun, AudioFile, Company, DataSource, EarningsCall
from earnings_signal.schemas import TranscriptionResult
from tests.unit.test_qa_labeling import DESCRIPTION, segments

MEDIA = "https://casti.fyi/audio/exm/q3.mp3"


def setup(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'qa.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="exm", ticker="EXM", name="Example Co"))
        db.add(EarningsCall(id="exm-fy2026q3-20261020", company_id="exm", fiscal_quarter="FY2026Q3",
                            call_date=datetime(2026, 10, 20, tzinfo=timezone.utc)))
        db.add(DataSource(id="src", call_id="exm-fy2026q3-20261020", provider_name=PROVIDER_NAME, source_url=MEDIA,
                          file_type="audio/mpeg", collected_at=datetime.now(timezone.utc),
                          quality_status="downloaded_unprocessed", content_hash="sha256:x"))
        db.add(AudioFile(id="audio-0000000001", call_id="exm-fy2026q3-20261020", data_source_id="src",
                         quality_metrics={"standardized_path": str(tmp_path / "call.wav"), "duration_seconds": 300}))
    processed, feeds = tmp_path / "processed", tmp_path / "feeds"
    processed.mkdir()
    feeds.mkdir()
    transcript = TranscriptionResult(mode="whisper", model_version="base", segments=segments())
    (processed / "exm-fy2026q3-20261020_audio-000000_whisper_full.json").write_text(transcript.model_dump_json())
    (feeds / "exm_abc123.xml").write_text(
        f'<?xml version="1.0"?><rss><channel><title>Example</title><item><title>Q3</title>'
        f'<description>{escape(DESCRIPTION)}</description><enclosure url="{MEDIA}" type="audio/mpeg"/>'
        f"</item></channel></rss>")
    return sessions, processed, feeds


def test_labels_call_from_snapshot_description_and_records_agent_runs(tmp_path):
    sessions, processed, feeds = setup(tmp_path)
    result = run_labeling(sessions, "exm-fy2026q3-20261020", processed, feeds, run_token="t1", edge_segments=0)
    assert result["qa_start"]["method"] == "chapter_marker"
    assert result["feed_snapshot"].endswith("exm_abc123.xml")
    assert result["label_status"] == "unverified" and result["audio_path"].endswith("call.wav")
    assert [(row["speaker_label"], row["speaker_code"]) for row in result["intervals"]] == [
        (result["intervals"][0]["speaker_label"], "voice_unidentified"), ("John Park", "voice_1")]
    with sessions() as db:
        runs = db.scalars(select(AgentRun).order_by(AgentRun.agent_name)).all()
        assert [(run.agent_name, run.model_version, run.status) for run in runs] == [
            ("qa_speaker_labeling", "rules", "completed"), ("qa_start_detection", "chapter_marker", "completed")]


def test_failed_llm_attempt_is_recorded_before_rules(tmp_path):
    sessions, processed, feeds = setup(tmp_path)

    class BrokenLLM:
        model_version = "fake-llm"

        def run_tools(self, *args, **kwargs):
            raise RuntimeError("rate limited")

    run_labeling(sessions, "exm-fy2026q3-20261020", processed, feeds, BrokenLLM(), run_token="t1")
    with sessions() as db:
        runs = db.scalars(select(AgentRun).where(AgentRun.agent_name == "qa_speaker_labeling")
                          .order_by(AgentRun.attempt)).all()
        assert [(run.attempt, run.status, run.model_version) for run in runs] == [
            (1, "failed", "llm"), (2, "completed", "rules")]
        assert runs[0].error_message == "rate limited"


def test_dry_run_records_nothing(tmp_path):
    sessions, processed, feeds = setup(tmp_path)
    run_labeling(sessions, "exm-fy2026q3-20261020", processed, feeds, record=False)
    with sessions() as db:
        assert db.scalars(select(AgentRun)).all() == []
