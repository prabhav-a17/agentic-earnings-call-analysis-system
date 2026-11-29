from pathlib import Path

from sqlalchemy import select

from earnings_signal.agents import sourcing
from earnings_signal.agents.sourcing import import_company, search_company
from earnings_signal.config import AudioSettings
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AgentRun, AudioFile, DataSource, EarningsCall, Transcript
from earnings_signal.schemas import AudioQualitySchema, TranscriptionResult
from tests.unit.test_sourcing import FakeFetcher


class AudioFetcher(FakeFetcher):
    def __init__(self, fail_first=0):
        super().__init__()
        self.failures = fail_first

    def download(self, url, path, maximum_bytes):
        if "/audio/" in url:
            if self.failures:
                self.failures -= 1
                raise OSError("temporary network failure")
            path.write_bytes(b"audio-" + url.encode())
        else:
            super().download(url, path, maximum_bytes)


class FakeTranscriber:
    def __init__(self):
        self.calls = []

    def transcribe(self, path, call_id):
        self.calls.append(call_id)
        return TranscriptionResult(mode="fake", model_version="fake", segments=[])


def fake_quality(sessions, audio_id, source_path, processed_dir, output_dir, *args):
    quality = AudioQualitySchema(duration_seconds=3000, sample_rate_hz=16000, channels=1, rms=0.1, peak=0.5,
                                 silence_fraction=0.2, clipping_fraction=0.0, status="ok", warnings=[])
    return Path(processed_dir) / f"{audio_id}.wav", quality, {}


def setup(tmp_path, monkeypatch, fetcher):
    monkeypatch.setattr(sourcing, "process_registered_audio", fake_quality)
    engine = create_db_engine(f"sqlite:///{tmp_path / 'sourcing.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    result = search_company("Coca-Cola", "KO", fetcher, tmp_path / "work", max_calls=2)
    return sessions, result


def test_imports_selected_calls_with_provenance_and_agent_runs(tmp_path, monkeypatch):
    fetcher = AudioFetcher(fail_first=1)
    sessions, result = setup(tmp_path, monkeypatch, fetcher)
    transcriber = FakeTranscriber()
    records = import_company(sessions, result, tmp_path / "raw", tmp_path / "processed", tmp_path / "outputs",
                             fetcher, AudioSettings(), "run-1", max_retries=1, transcriber=transcriber)
    assert [record["status"] for record in records] == ["downloaded", "downloaded"]
    assert [record["call_id"] for record in records] == ["ko-fy2026q3-20261021", "ko-fy2026q2-20260722"]
    assert transcriber.calls == ["ko-fy2026q3-20261021"]
    assert records[1]["transcription"] == {"status": "skipped"}
    assert records[0]["transcription"]["database_transcript_persisted"] is True
    assert records[0]["transcription"]["feature_extraction_status"] == "completed"
    assert records[0]["quality"]["call_length_ok"] is True
    with sessions() as db:
        sources = db.scalars(select(DataSource)).all()
        assert {source.provider_name for source in sources} == {"itunes_search_public_rss"}
        assert all(source.content_hash.startswith("sha256:") and source.collected_at for source in sources)
        assert all("Rights remain with the publisher" in source.licensing_notes for source in sources)
        assert db.scalar(select(EarningsCall).where(EarningsCall.id == "ko-fy2026q3-20261021")).fiscal_quarter == "FY2026Q3"
        assert db.scalar(select(Transcript).where(Transcript.call_id == "ko-fy2026q3-20261021")) is not None
        audio = db.scalars(select(AudioFile)).all()
        assert all(row.quality_metrics["decided_by"] == "rules" for row in audio)
        runs = db.scalars(select(AgentRun).where(AgentRun.call_id == "ko-fy2026q3-20261021")
                          .order_by(AgentRun.started_at)).all()
        assert [(run.agent_name, run.attempt, run.status) for run in runs] == [
            ("sourcing_feed_judgement", 1, "completed"), ("sourcing_download", 1, "failed"),
            ("sourcing_download", 2, "completed"), ("sourcing_quality_check", 1, "completed"),
            ("sourcing_transcription", 1, "completed"), ("acoustic_numpy_fft", 1, "completed")]
        assert "temporary network failure" in runs[1].error_message


def test_transcribe_all_and_reported_download_failure(tmp_path, monkeypatch):
    fetcher = AudioFetcher(fail_first=99)
    sessions, result = setup(tmp_path, monkeypatch, fetcher)
    records = import_company(sessions, result, tmp_path / "raw", tmp_path / "processed", tmp_path / "outputs",
                             fetcher, AudioSettings(), "run-1", max_retries=1, transcriber=FakeTranscriber(),
                             transcribe_all=True)
    assert [record["status"] for record in records] == ["failed", "failed"]
    assert "temporary network failure" in records[0]["error"]
    with sessions() as db:
        failed = db.scalars(select(AgentRun).where(AgentRun.agent_name == "sourcing_download")).all()
        assert len(failed) == 4 and {run.status for run in failed} == {"failed"}
        assert db.scalars(select(DataSource)).all() == []

    fetcher.failures = 0
    transcriber = FakeTranscriber()
    records = import_company(sessions, result, tmp_path / "raw", tmp_path / "processed", tmp_path / "outputs",
                             fetcher, AudioSettings(), "run-2", max_retries=1, transcriber=transcriber,
                             transcribe_all=True)
    assert [record["status"] for record in records] == ["downloaded", "downloaded"]
    assert len(transcriber.calls) == 2
