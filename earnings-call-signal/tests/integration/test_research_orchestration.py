"""Exercise run-manifest creation when first-time local replay fails."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
from datetime import datetime, timezone

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Company, EarningsCall, HistoricalBaseline, Signal, Speaker


ROOT = Path(__file__).resolve().parents[2]


def _load_runner():
    path = ROOT / "scripts/run_research_pipeline.py"
    spec = importlib.util.spec_from_file_location("run_research_pipeline_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_returns_lineage_fingerprints_price_sidecar_and_flags_missing_provenance(tmp_path):
    runner = _load_runner()
    returns = tmp_path / "returns.csv"
    returns.write_text("signal_id,forward_return_30d\nsignal,0.01\n", encoding="utf-8")
    sidecar = returns.with_suffix(".manifest.json")
    sidecar.write_text(json.dumps({"price_source": {"provider_name": "vendor",
                                                      "metadata_complete": True},
                                   "warnings": []}), encoding="utf-8")
    lineage = runner._returns_dataset_lineage(returns)
    assert lineage["manifest_path"] == str(sidecar)
    assert lineage["manifest_sha256"]
    assert lineage["source_metadata"]["provider_name"] == "vendor"
    assert lineage["warnings"] == []

    sidecar.unlink()
    lineage = runner._returns_dataset_lineage(returns)
    assert lineage["manifest_path"] is None
    assert lineage["warnings"] == ["returns_manifest_missing: price-source provenance was not supplied"]


def test_failed_first_replay_still_writes_manifest_without_calls(tmp_path, monkeypatch):
    runner = _load_runner()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for directory in ("configs", "data/models", "data/processed", "data/outputs",
                      "src", "scripts", "migrations"):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    for filename in ("alembic.ini", "requirements.txt", "pyproject.toml"):
        (tmp_path / filename).write_text((ROOT / filename).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "data/models/base.pt").write_bytes(b"local test checkpoint placeholder")
    (tmp_path / "data/processed").mkdir(exist_ok=True)

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if command[1] == "scripts/import_podscan_transcripts.py":
            return subprocess.CompletedProcess(command, 1, "", "fixture import failure")
        if command[1] == "scripts/validate_signals.py":
            return subprocess.CompletedProcess(command, 0, '{"status": "no_signals"}', "")
        if command[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(command, 0, "deadbeef\n", "")
        if command[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(command, 0, "", "")
        raise AssertionError(f"unexpected child command: {command}")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_research_pipeline.py", "--replay-local-inputs"])

    with pytest.raises(SystemExit, match="1"):
        runner.main()

    manifest_paths = list((tmp_path / "data/outputs").glob("research_batch_*.json"))
    assert len(manifest_paths) == 1
    manifest = json.loads(manifest_paths[0].read_text(encoding="utf-8"))
    assert manifest["call_ids_chronological"] == []
    assert manifest["failed_steps"] == 1
    assert manifest["skipped_steps"] == 1
    assert manifest["steps"][0]["return_code"] == 1
    assert manifest["steps"][1]["skipped"] is True
    assert any(command[1] == "scripts/validate_signals.py" for command in calls)
    assert not any("generate_signal.py" in command for command in calls)


def test_run_manifest_captures_baseline_and_signal_records(tmp_path, monkeypatch, capsys):
    runner = _load_runner()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for directory in ("configs", "data/processed", "data/outputs", "src", "scripts", "migrations"):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/signal_config.yaml").write_text(
        (ROOT / "configs/signal_config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    for filename in ("alembic.ini", "requirements.txt", "pyproject.toml"):
        (tmp_path / filename).write_text((ROOT / filename).read_text(encoding="utf-8"), encoding="utf-8")
    engine = create_db_engine(f"sqlite:///{tmp_path / 'data/processed/earnings_signal.db'}")
    create_schema(engine)
    sessions = session_factory(engine)
    call_date = datetime(2025, 4, 15, 20, tzinfo=timezone.utc)
    with sessions.begin() as db:
        db.add(Company(id="company_manifest", ticker="TEST", name="Test Corp"))
        db.add(EarningsCall(id="call_manifest", company_id="company_manifest", fiscal_quarter="Q1",
                            call_date=call_date, workflow_state="pending_review", data_quality_status="ok"))
        db.add(Speaker(id="speaker_manifest", call_id="call_manifest", name="Executive",
                       role="management", identity_confidence=1.0))
        db.add(HistoricalBaseline(id="baseline_manifest", speaker_id="speaker_manifest",
                                  feature_name="linguistic:hedging", as_of=call_date,
                                  mean=0.2, standard_deviation=0.1, observation_count=4,
                                  quality_flag="ok", source_call_ids=["older_call_1", "older_call_2"]))
        db.add(Signal(id="signal_manifest", call_id="call_manifest", composite_score=None,
                      research_score=0.15, research_score_version="candidate-v1",
                      research_score_weights={"hedging": 1.0}, direction="unavailable",
                      confidence=None, raw_features={"hedging": 0.15}, standardized_features={},
                      feature_weights={}, warnings=[], model_version="candidate-test",
                      config_hash="config-test", validation_status="warnings",
                      review_status="needs_more_evidence"))

    def fake_run(command, **kwargs):
        if command[:2] in (["git", "rev-parse"], ["git", "status"]):
            return subprocess.CompletedProcess(command, 0, "test-commit\n", "")
        return subprocess.CompletedProcess(command, 0, "{}", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_research_pipeline.py"])
    runner.main()
    manifest_path = next((tmp_path / "data/outputs").glob("research_batch_*.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["manifest_version"] == 2
    assert manifest["baseline_records"] == [{
        "baseline_id": "baseline_manifest", "speaker_id": "speaker_manifest",
        "call_id": "call_manifest", "feature_name": "linguistic:hedging",
        "as_of": call_date.isoformat(), "mean": 0.2, "standard_deviation": 0.1,
        "observation_count": 4, "quality_flag": "ok",
        "source_call_ids": ["older_call_1", "older_call_2"],
    }]
    assert manifest["signals"][0]["signal_id"] == "signal_manifest"
    assert manifest["signals"][0]["research_score_version"] == "candidate-v1"
    assert manifest["signals"][0]["warnings"] == []
    assert manifest["feature_coverage"] == [{
        "call_id": "call_manifest", "ticker": "TEST", "fiscal_quarter": "Q1",
        "call_date": call_date.isoformat(), "transcript_count": 0,
        "transcript_segment_count": 0, "linguistic_feature_count": 0,
        "acoustic_feature_count": 0, "has_research_features": False,
    }]
    capsys.readouterr()
    engine.dispose()
