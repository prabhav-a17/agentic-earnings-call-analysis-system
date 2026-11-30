"""Exercise the offline return evaluator against stored candidate scores."""

import csv
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Company, DataSource, EarningsCall, Signal


ROOT = Path(__file__).resolve().parents[2]


def _load_validator():
    path = ROOT / "scripts/validate_signals.py"
    spec = importlib.util.spec_from_file_location("validate_signals_score_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_asof_eligible_candidate_scores_receive_chronological_return_evaluation(
        tmp_path, monkeypatch, capsys):
    validator = _load_validator()
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/outputs").mkdir(parents=True)
    (tmp_path / "configs/signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    engine = create_db_engine(f"sqlite:///{tmp_path / 'data/processed/earnings_signal.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    returns_path = tmp_path / "forward_returns.csv"

    with sessions.begin() as db:
        db.add(Company(id="company-test", ticker="TST", name="Test Company"))
        with returns_path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["signal_id", "forward_return_30d", "forward_return_60d", "forward_return_90d"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index in range(36):
                call_day = datetime(2020 + index // 12, index % 12 + 1, 1, tzinfo=timezone.utc)
                call_id = f"call-{index:02d}"
                source_id = f"source-{index:02d}"
                signal_id = f"signal-{index:02d}"
                db.add(EarningsCall(id=call_id, company_id="company-test",
                                    fiscal_quarter=f"Q{index + 1}", call_date=call_day,
                                    workflow_state="pending_review", data_quality_status="ok"))
                db.add(DataSource(id=source_id, call_id=call_id, provider_name="local_file",
                                  source_url=None, local_path="local-fixture", file_type="audio/wav",
                                  collected_at=call_day - timedelta(days=1), quality_status="ok",
                                  content_hash=f"hash-{index}"))
                db.add(Signal(id=signal_id, call_id=call_id, composite_score=None,
                              research_score=float(index) / 10,
                              research_score_version="candidate-score-v1", direction="unavailable",
                              research_score_weights={"hedging": 1.0},
                              confidence=None, raw_features={"hedging": float(index) / 100},
                              standardized_features={}, feature_weights={}, warnings=[],
                              model_version="unvalidated", config_hash="config",
                              validation_status="pending", review_status="needs_more_evidence"))
                writer.writerow({"signal_id": signal_id,
                                 "forward_return_30d": index / 1000,
                                 "forward_return_60d": index / 900,
                                 "forward_return_90d": index / 800})

    monkeypatch.setattr(sys, "argv", ["validate_signals.py", "--returns-csv", str(returns_path),
                                      "--allow-unverified-timing"])
    validator.main()
    capsys.readouterr()

    report = json.loads((tmp_path / "data/outputs/phase7_validation.json").read_text(encoding="utf-8"))
    research = report["historical_research"]
    candidate = research["experimental_composite_score"]
    assert candidate["scores_are_experimental_not_released_signals"] is True
    version = candidate["score_versions"]["candidate-score-v1@config"]
    assert version["candidate_score_count"] == 36
    assert version["observation_count"] == 36
    assert version["effective_feature_weight_variants"] == [
        {"weights": {"hedging": 1.0}, "call_count": 36}]
    assert [row["horizon_days"] for row in version["horizons"]] == [30, 60, 90]
    assert all(row["sample_size"] == 36 for row in version["horizons"])
    assert research["rejected_non_asof_or_retrospective_rows"] == 0
    assert all(item["status"] == "pass" for item in report["asof_checks"])
    engine.dispose()


def test_timing_gate_controls_and_call_review_flow_through_validation(tmp_path, monkeypatch, capsys):
    validator = _load_validator()
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/outputs").mkdir(parents=True)
    (tmp_path / "configs/signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    engine = create_db_engine(f"sqlite:///{tmp_path / 'data/processed/earnings_signal.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    returns_path = tmp_path / "forward_returns.csv"
    review_path = tmp_path / "review.csv"
    review_path.write_text(
        "call_id,ticker,fiscal_quarter,status,verified_call_at_et,podcast_published_at_utc\n"
        "call-00,TST,Q1,wrong_recording,2020-01-01T17:00:00-05:00,2020-06-16T10:00:00+00:00\n",
        encoding="utf-8")
    with sessions.begin() as db:
        db.add(Company(id="company-test", ticker="TST", name="Test Company"))
        with returns_path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["signal_id", "timing_status", "timing_reasons", "signal_date",
                      "announcement_reaction_return", "forward_return_1d", "forward_return_5d", "forward_return_30d"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index in range(24):
                call_day = datetime(2020 + index // 4, 3 * (index % 4) + 1, 15, tzinfo=timezone.utc)
                call_id, signal_id = f"call-{index:02d}", f"signal-{index:02d}"
                db.add(EarningsCall(id=call_id, company_id="company-test", fiscal_quarter=f"Q{index + 1}",
                                    call_date=call_day, workflow_state="pending_review",
                                    data_quality_status="ok"))
                db.add(DataSource(id=f"source-{index:02d}", call_id=call_id, provider_name="local_file",
                                  source_url=None, local_path="local-fixture", file_type="audio/wav",
                                  collected_at=call_day - timedelta(days=1), quality_status="ok",
                                  content_hash=f"hash-{index}"))
                db.add(Signal(id=signal_id, call_id=call_id, composite_score=None, research_score=None,
                              direction="unavailable", confidence=None,
                              raw_features={"hedging": (index % 5) / 10}, standardized_features={},
                              feature_weights={}, warnings=[], model_version="unvalidated",
                              config_hash="config", validation_status="pending",
                              review_status="needs_more_evidence"))
                reaction = ((index * 7) % 11 - 5) / 100
                status = "ineligible" if index == 23 else "eligible"
                writer.writerow({"signal_id": signal_id, "timing_status": status,
                                 "timing_reasons": "call_end_unknown" if status == "ineligible" else "",
                                 "signal_date": call_day.date().isoformat(),
                                 "announcement_reaction_return": reaction, "forward_return_1d": reaction / 2,
                                 "forward_return_5d": 0.5 * reaction, "forward_return_30d": reaction / 3})
    monkeypatch.setattr(sys, "argv", ["validate_signals.py", "--returns-csv", str(returns_path),
                                      "--call-review", str(review_path)])
    validator.main()
    capsys.readouterr()
    research = json.loads((tmp_path / "data/outputs/phase7_validation.json").read_text(
        encoding="utf-8"))["historical_research"]
    assert research["excluded_by_call_review"] == [{"call_id": "call-00", "status": "wrong_recording"}]
    assert research["horizons_in_returns_csv"] == [1, 5, 30]
    assert set(research["controls"]["raw_return"].values()) == {"announcement_reaction_return"}
    assert research["excluded_by_timing"] == [{"call_id": "call-23", "status": "ineligible",
                                               "reasons": "call_end_unknown"}]
    combined = research["outcomes"]["raw_return"]["combined"]
    assert [item["horizon_days"] for item in combined] == [1, 5, 30]
    assert combined[1]["sample_size"] == 22 and combined[1]["control"] == "announcement_reaction_return"
    engine.dispose()
