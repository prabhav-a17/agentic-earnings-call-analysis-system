from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select

from earnings_signal.agents.podscan_import import import_episodes, run_import_agent
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AgentRun, AudioFile, DataSource, EarningsCall
from tests.unit.test_podscan_import import FEED
from earnings_signal.agents.podscan_import import discover_episodes


class FakeFetcher:
    def download(self, url: str, path: Path, maximum_bytes: int) -> None:
        path.write_bytes(b"audio" if url.endswith("first.mp3") else b"alt")


def test_imports_audio_with_provenance_and_is_idempotent(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'archive.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    episodes = discover_episodes(FEED, datetime(2026, 11, 17, 22, tzinfo=timezone.utc))
    first = import_episodes(sessions, episodes, tmp_path / "raw", FakeFetcher())
    second = import_episodes(sessions, episodes, tmp_path / "raw", FakeFetcher())
    assert first["downloaded"] == 2
    assert second["already_present"] == 2
    with sessions() as db:
        assert db.scalar(select(func.count()).select_from(EarningsCall)) == 1
        assert db.scalar(select(func.count()).select_from(AudioFile)) == 2
        sources = db.scalars(select(DataSource).order_by(DataSource.quality_status)).all()
        assert {source.quality_status for source in sources} == {"downloaded_unprocessed", "duplicate_candidate"}
        assert all(source.content_hash.startswith("sha256:") for source in sources)
        assert all(source.source_url.startswith("https://casti.fyi/") for source in sources)


def test_stale_rss_length_is_flagged_not_discarded(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'archive.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    episode = discover_episodes(FEED, datetime(2026, 11, 17, 22, tzinfo=timezone.utc))[0]
    stale = episode.__class__(**{**episode.__dict__, "feed_length": 999})
    result = import_episodes(sessions, [stale], tmp_path / "raw", FakeFetcher())
    assert result["episodes"][0]["rss_length_mismatch"] is True
    with sessions() as db:
        source = db.scalar(select(DataSource))
        assert source.quality_status == "rss_length_mismatch"


def test_agent_records_failed_attempt_then_retries(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'retry.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    episode = discover_episodes(FEED, datetime(2026, 11, 17, 22, tzinfo=timezone.utc))[0]

    class FlakyFetcher(FakeFetcher):
        calls = 0

        def download(self, url, path, maximum_bytes):
            self.calls += 1
            if self.calls == 1:
                raise OSError("temporary network failure")
            super().download(url, path, maximum_bytes)

    record = run_import_agent(sessions, episode, tmp_path / "raw", FlakyFetcher(), max_retries=1)
    assert record["status"] == "downloaded"
    with sessions() as db:
        runs = db.scalars(select(AgentRun).order_by(AgentRun.attempt)).all()
        assert [(run.attempt, run.status) for run in runs] == [(1, "failed"), (2, "completed")]
        assert "temporary network failure" in runs[0].error_message
        assert len(runs[1].output_refs) == 2
