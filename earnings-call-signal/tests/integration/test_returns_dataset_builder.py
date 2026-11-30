"""Exercise the complete local price CSV to forward-label export."""

import csv
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import pytest

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Company, EarningsCall, Signal

ROOT = Path(__file__).resolve().parents[2]


def _load_builder():
    path = ROOT / "scripts/build_returns_dataset.py"
    spec = importlib.util.spec_from_file_location("build_returns_dataset_integration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_price_csv_builds_forward_labels_with_provenance(tmp_path, monkeypatch, capsys):
    builder = _load_builder()
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "configs/signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    engine = create_db_engine(f"sqlite:///{tmp_path / 'data/processed/earnings_signal.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions.begin() as db:
        db.add(Company(id="company-nvda-test", ticker="NVDA", name="Test Company"))
        db.add(EarningsCall(id="call-nvda-test", company_id="company-nvda-test",
                            fiscal_quarter="Q1", call_date=datetime(2025, 1, 3, 22,
                                                                   tzinfo=timezone.utc),
                            workflow_state="pending_review", data_quality_status="ok"))
        db.add(Signal(id="signal-nvda-test", call_id="call-nvda-test", composite_score=None,
                      direction="unavailable", confidence=None, raw_features={},
                      standardized_features={}, feature_weights={}, warnings=[],
                      model_version="test", config_hash="test", validation_status="passed",
                      review_status="needs_more_evidence"))

    prices_path = tmp_path / "prices.csv"
    with prices_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ticker", "date", "adjusted_close"])
        for ticker, prices in {
            "NVDA": [("2025-01-03", 95), ("2025-01-06", 100),
                     ("2025-02-03", 110), ("2025-03-05", 120), ("2025-04-04", 130)],
            "SPY": [("2025-01-06", 50), ("2025-02-03", 55),
                    ("2025-03-05", 60), ("2025-04-04", 65)],
        }.items():
            for day, price in prices:
                writer.writerow([ticker, day, price])

    output_path = tmp_path / "data/processed/forward_returns.csv"
    monkeypatch.setattr(sys, "argv", [
        "build_returns_dataset.py", "--prices-csv", str(prices_path),
        "--output", str(output_path), "--benchmark-ticker", "SPY",
        "--source-name", "authorized_fixture_vendor",
        "--source-url", "https://example.test/prices",
        "--licensing-notes", "Internal test data permitted for research",
        "--source-collected-at", "2025-01-05T12:00:00-05:00",
        "--allow-unverified-timing",
    ])
    builder.main()
    capsys.readouterr()

    with output_path.open(newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    assert row["signal_id"] == "signal-nvda-test"
    assert float(row["forward_return_30d"]) == pytest.approx(0.1)
    assert float(row["forward_excess_return_30d"]) == pytest.approx(0.0)
    manifest = json.loads(output_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["price_source"]["provider_name"] == "authorized_fixture_vendor"
    assert manifest["price_source"]["metadata_complete"] is True
    assert manifest["price_source"]["collected_at"] == "2025-01-05T17:00:00+00:00"
    assert manifest["forward_returns_used_only_for_offline_evaluation"] is True
    engine.dispose()
