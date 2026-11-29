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

    monkeypatch.setattr(sys, "argv", ["validate_signals.py", "--returns-csv", str(returns_path)])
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
