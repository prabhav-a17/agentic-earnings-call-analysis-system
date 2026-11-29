"""End-to-end fixture run from local import through a gated signal report."""

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from sqlalchemy import select

from earnings_signal.baselines.pipeline import run_baseline_pipeline
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import (DataSource, EarningsCall, LinguisticFeature, Signal,
                                    Speaker, Transcript, TranscriptSegment)
from earnings_signal.schemas import FixtureManifest
from earnings_signal.workflow import process_registered_call


ROOT = Path(__file__).resolve().parents[2]


def test_fixture_runs_through_features_baseline_signal_and_human_report(tmp_path, monkeypatch, capsys):
    manifest = FixtureManifest.model_validate_json(
        (ROOT / "data/fixtures/manifest.json").read_text(encoding="utf-8"))
    config_root = tmp_path / "configs"
    config_root.mkdir()
    (config_root / "signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/outputs").mkdir(parents=True)
    engine = create_db_engine(f"sqlite:///{tmp_path / 'data/processed/earnings_signal.db'}")
    create_schema(engine)
    sessions = session_factory(engine)

    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio,
                                    ROOT / manifest.audio.path)
    processed = process_registered_call(
        sessions, manifest.call.id, tmp_path / "data/processed", tmp_path / "data/outputs",
        target_sample_rate=16000, minimum_duration_seconds=1,
        maximum_silence_fraction=0.8,
    )
    assert processed["status"] == "completed"
    assert processed["audio_files"][0]["feature_mode"] == "transcript_only"

    prior_dates = [datetime(2025, 10, 1, tzinfo=timezone.utc),
                   datetime(2026, 1, 1, tzinfo=timezone.utc),
                   datetime(2026, 4, 1, tzinfo=timezone.utc)]
    with sessions.begin() as db:
        current_speaker = db.scalar(select(Speaker).where(
            Speaker.call_id == manifest.call.id, Speaker.name == "Jordan Lee"))
        assert current_speaker is not None
        current_speaker.identity_confidence = 1.0
        for index, day in enumerate(prior_dates):
            call_id = f"prior-call-{index}"
            source_id = f"prior-source-{index}"
            transcript_id = f"prior-transcript-{index}"
            speaker_id = f"prior-speaker-{index}"
            segment_id = f"prior-segment-{index}"
            db.add(EarningsCall(id=call_id, company_id=manifest.company.id,
                                fiscal_quarter=f"prior-{index}", call_date=day,
                                workflow_state="features_extracted", data_quality_status="ok"))
            db.add(DataSource(id=source_id, call_id=call_id, provider_name="local_file",
                              local_path=f"{call_id}.json", file_type="application/json",
                              collected_at=day - timedelta(days=1), quality_status="ok",
                              content_hash=f"hash-{index}"))
            db.add(Transcript(id=transcript_id, call_id=call_id, data_source_id=source_id,
                              original_text="Prior management answer", format="json"))
            db.add(Speaker(id=speaker_id, call_id=call_id, name="Jordan Lee", role="management",
                           identity_confidence=1.0))
            db.add(TranscriptSegment(id=segment_id, call_id=call_id, transcript_id=transcript_id,
                                     speaker_id=speaker_id, speaker_name="Jordan Lee",
                                     speaker_role="management", segment_type="management_answer",
                                     text="We are evaluating conditions.", source="fixture",
                                     sequence_number=0))
            db.add(LinguisticFeature(id=f"prior-feature-{index}", call_id=call_id,
                                     segment_id=segment_id, name="hedging", value=0.1 + index * 0.2,
                                     unit="score_0_to_1", method="local_rules_v1",
                                     quality_flag="heuristic_low_confidence"))
    baseline = run_baseline_pipeline(sessions, manifest.call.id, minimum_observations=3)
    assert baseline["status"] == "available"

    script = ROOT / "scripts/generate_signal.py"
    spec = importlib.util.spec_from_file_location("generate_signal_fixture_test", script)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    monkeypatch.setattr(generator, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["generate_signal.py", "--call-id", manifest.call.id])
    generator.main()

    output = json.loads(capsys.readouterr().out)
    report_path = Path(output["artifact_path"])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    markdown = report_path.with_suffix(".md").read_text(encoding="utf-8")
    assert report["signal_id"] == output["signal_id"]
    assert report["composite_score"] is None
    assert report["direction"] == "unavailable"
    assert report["human_review_status"] == "needs_more_evidence"
    assert report["research_score"] is not None
    assert report["research_score_version"] == "unvalidated_composite_v1"
    assert "voice_uncertainty_not_calibrated" in report["warnings"]
    assert report["evidence"]
    assert "Experimental composite score" in markdown
    assert "no portfolio or execution action" in markdown.lower()
    with sessions() as db:
        call = db.get(EarningsCall, manifest.call.id)
        signal = db.scalar(select(Signal).where(Signal.id == report["signal_id"]))
        assert call.workflow_state == "pending_review"
        assert signal is not None and signal.direction == "unavailable"
        assert signal.research_score is not None
        assert signal.research_score_version == "unvalidated_composite_v1"
        assert signal.composite_score is None
        assert signal.review_status == "needs_more_evidence"

    validation_script = ROOT / "scripts/validate_signals.py"
    validation_spec = importlib.util.spec_from_file_location("validate_signals_fixture_test", validation_script)
    validator = importlib.util.module_from_spec(validation_spec)
    validation_spec.loader.exec_module(validator)
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["validate_signals.py"])
    validator.main()
    validation = json.loads((tmp_path / "data/outputs/phase7_validation.json").read_text(encoding="utf-8"))
    check = next(item for item in validation["asof_checks"] if item["signal_id"] == report["signal_id"])
    assert check["status"] == "fail"
    assert check["signal_artifact_refreshed"] is True
    assert check["sources_after_call"]
    assert validation["historical_research"]["status"] == "not_evaluated"
    assert validation["historical_research"]["reason"] == "returns_dataset_not_supplied"
    assert validation["historical_research"]["sample_count"] == 0
    final_report = json.loads(report_path.read_text(encoding="utf-8"))
    final_markdown = report_path.with_suffix(".md").read_text(encoding="utf-8")
    assert final_report["asof_validation"]["status"] == "fail"
    assert final_report["validation_status"] == "fail"
    assert "Sources first available after the call date" in final_markdown
    with sessions() as db:
        assert db.get(EarningsCall, manifest.call.id).workflow_state == "validation_failed"
        assert db.get(Signal, report["signal_id"]).validation_status == "warnings"
    engine.dispose()
