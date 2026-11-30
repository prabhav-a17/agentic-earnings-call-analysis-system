from datetime import datetime, timezone

from sqlalchemy import select

from earnings_signal.baselines.pipeline import run_baseline_pipeline
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (AcousticFeature, AudioFile, Company, DataSource, EarningsCall,
                                    HistoricalBaseline, LinguisticFeature, Speaker, Transcript,
                                    TranscriptSegment)


def _dt(day):
    return datetime(2026, 1, day, tzinfo=timezone.utc)


def _call(db, call_id, day, value, role="management", collected=None,
          identity_confidence=None):
    db.add(EarningsCall(id=call_id, company_id="nvda", fiscal_quarter=call_id,
                        call_date=_dt(day), workflow_state="features_extracted",
                        data_quality_status="ok"))
    source_id = f"source-{call_id}"
    db.add(DataSource(id=source_id, call_id=call_id, provider_name="local_file",
                      local_path=f"/{call_id}.json", file_type="application/json",
                      collected_at=_dt(collected or day), quality_status="ok",
                      content_hash=f"hash-{call_id}"))
    db.add(Transcript(id=f"transcript-{call_id}", call_id=call_id,
                      data_source_id=source_id, original_text="example", format="json"))
    speaker_id = f"speaker-{call_id}"
    db.add(Speaker(id=speaker_id, call_id=call_id, name="Executive One", role=role,
                   identity_confidence=identity_confidence))
    segment_id = f"segment-{call_id}"
    db.add(TranscriptSegment(id=segment_id, call_id=call_id, transcript_id=f"transcript-{call_id}",
                             speaker_id=speaker_id, speaker_name="Executive One", speaker_role=role,
                             segment_type="management_answer", text="example", source="local_file",
                             sequence_number=0))
    if value is not None:
        db.add(LinguisticFeature(id=f"feature-{call_id}", call_id=call_id,
                                 segment_id=segment_id, name="hedging", value=value,
                                 unit="score_0_to_1", method="local_rules_v1",
                                 quality_flag="heuristic_low_confidence"))


def test_baseline_uses_prior_calls_and_is_idempotent(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'baselines.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        for index, value in enumerate([0.1, 0.2, 0.3], start=1):
            _call(db, f"old-{index}", index, value, identity_confidence=1.0)
        _call(db, "current", 10, 0.5)
        _call(db, "future", 11, 0.9, identity_confidence=1.0)
        _call(db, "late-source", 5, 0.9, collected=12, identity_confidence=1.0)
        _call(db, "old-role", 6, 0.9, role="analyst", identity_confidence=1.0)
    first = run_baseline_pipeline(sessions, "current", 3)
    second = run_baseline_pipeline(sessions, "current", 3)
    assert first == second
    row = next(item for item in first["features"] if item["feature_name"] == "linguistic:hedging")
    assert row["source_call_ids"] == ["old-1", "old-2", "old-3"]
    assert row["observation_count"] == 3
    assert row["z_score"] is None
    assert "speaker_identity_unverified" in row["quality_flags"]
    assert "role_changed" in row["quality_flags"]
    assert first["status"] == "quality_gated"
    with sessions() as db:
        stored = db.scalars(select(HistoricalBaseline).where(HistoricalBaseline.speaker_id == "speaker-current")).all()
        assert len(stored) == 16
        assert next(item for item in stored if item.feature_name == "linguistic:hedging").source_call_ids == ["old-1", "old-2", "old-3"]
    with sessions.begin() as db:
        _call(db, "old-4", 4, 0.4, identity_confidence=1.0)
    revised = run_baseline_pipeline(sessions, "current", 3)
    revised_row = next(item for item in revised["features"] if item["feature_name"] == "linguistic:hedging")
    assert revised_row["source_call_ids"] == ["old-1", "old-2", "old-3", "old-4"]
    assert revised_row["baseline_id"] != row["baseline_id"]
    with sessions() as db:
        assert db.get(HistoricalBaseline, row["baseline_id"]) is not None
        assert db.get(HistoricalBaseline, revised_row["baseline_id"]) is not None
    retrospective = run_baseline_pipeline(sessions, "current", 3,
                                          allow_retrospective_sources=True)
    backfilled = next(item for item in retrospective["features"]
                      if item["feature_name"] == "linguistic:hedging")
    assert "late-source" in backfilled["source_call_ids"]
    assert "retrospective_source" in backfilled["quality_flags"]
    assert retrospective["status"] == "retrospective_unverified"
    assert backfilled["z_score"] is None


def test_single_call_reports_insufficient_history(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'baselines.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        _call(db, "current", 10, 0.5)
    output = run_baseline_pipeline(sessions, "current", 3)
    assert output["status"] == "insufficient_history"
    assert output["features"][0]["z_score"] is None
    assert output["features"][0]["source_call_ids"] == []


def test_unverified_historical_speaker_is_excluded_from_baseline(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'verified_history.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        _call(db, "verified-1", 1, 1.0, identity_confidence=1.0)
        _call(db, "verified-2", 2, 2.0, identity_confidence=1.0)
        _call(db, "unverified", 3, 9.0)
        _call(db, "current", 10, 4.0, identity_confidence=1.0)
    output = run_baseline_pipeline(sessions, "current", 2)
    row = next(item for item in output["features"] if item["feature_name"] == "linguistic:hedging")
    assert row["source_call_ids"] == ["verified-1", "verified-2"]
    assert row["z_score"] is not None
    assert "unverified_historical_speaker_excluded" in row["quality_flags"]


def test_name_matched_baseline_is_available_as_exploratory_when_voice_is_unverified(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'name_matched.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        for index, value in enumerate([1.0, 2.0, 3.0], start=1):
            _call(db, f"old-{index}", index, value)
        _call(db, "current", 10, 4.0)
    output = run_baseline_pipeline(sessions, "current", 3,
                                   allow_transcript_name_baseline=True)
    row = next(item for item in output["features"] if item["feature_name"] == "linguistic:hedging")
    assert row["observation_count"] == 3
    assert row["z_score"] is not None
    assert "speaker_identity_unverified" in row["quality_flags"]
    assert row["comparison_basis"] == "transcript speaker name and role; voice identity not verified"


def test_baseline_uses_recorded_rss_publication_time_for_historical_audio(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'rss_availability.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        for index, value in enumerate([0.1, 0.2, 0.3], start=1):
            call_id = f"rss-old-{index}"
            _call(db, call_id, index, value, identity_confidence=1.0)
            source_id = f"source-{call_id}"
            source = db.get(DataSource, source_id)
            source.provider_name = "podscan_rss_castify_media"
            source.collected_at = _dt(20)
            db.add(AudioFile(id=f"audio-{call_id}", call_id=call_id,
                             data_source_id=source_id, duration_seconds=30,
                             sample_rate_hz=16000, channels=1,
                             quality_metrics={"rss_published_at": _dt(index).isoformat(),
                                              "status": "ok", "silence_fraction": 0.1}))
        _call(db, "current", 10, 0.5, identity_confidence=1.0)
    result = run_baseline_pipeline(sessions, "current", 3)
    row = next(item for item in result["features"] if item["feature_name"] == "linguistic:hedging")
    assert row["source_call_ids"] == ["rss-old-1", "rss-old-2", "rss-old-3"]
    assert "retrospective_source" not in row["quality_flags"]


def test_audio_quality_shift_excludes_incomparable_call(tmp_path):
    engine = create_db_engine(f"sqlite:///{tmp_path / 'audio.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        for call_id, day, silence, value in [
            ("old-1", 1, 0.1, 100.0), ("old-2", 2, 0.15, 110.0),
            ("old-3", 3, 0.8, 120.0), ("current", 10, 0.1, 130.0),
        ]:
            _call(db, call_id, day, None, identity_confidence=1.0)
            audio_id = f"audio-{call_id}"
            db.add(AudioFile(id=audio_id, call_id=call_id,
                             data_source_id=f"source-{call_id}", duration_seconds=60,
                             sample_rate_hz=16000, channels=1,
                             quality_metrics={"status": "ok", "silence_fraction": silence}))
            db.add(AcousticFeature(id=f"acoustic-{call_id}", call_id=call_id,
                                   segment_id=f"segment-{call_id}", audio_file_id=audio_id,
                                   name="words_per_minute", value=value, unit="words/min",
                                   method="numpy_fft_v1+text_alignment_v1",
                                   quality_flag="text_audio_aligned"))
    result = run_baseline_pipeline(sessions, "current", 3, max_silence_fraction_delta=0.2)
    row = next(item for item in result["features"] if item["feature_name"] == "acoustic:words_per_minute")
    assert row["source_call_ids"] == ["old-1", "old-2"]
    assert row["z_score"] is None
    assert "audio_quality_changed" in row["quality_flags"]
