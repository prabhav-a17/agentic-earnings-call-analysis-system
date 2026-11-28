"""Run retrospective as-of leakage checks and optional offline return research."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import DataSource, EarningsCall, Signal, ValidationResult
from earnings_signal.models.ids import stable_id
from earnings_signal.validation.research import assert_asof_eligible, evaluate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns-csv", type=Path,
                        help="optional local CSV: signal_id,call_date,composite_score,forward_return_30d/60d/90d")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    create_schema(engine)
    sessions = session_factory(engine)
    report = {"asof_checks": [], "historical_research": None}
    asof_eligible_signal_ids = set()
    with sessions.begin() as db:
        stored_signals = db.scalars(select(Signal)).all()
        for signal in stored_signals:
            call = db.get(EarningsCall, signal.call_id)
            sources = db.scalars(select(DataSource).where(DataSource.call_id == signal.call_id)).all()
            late_sources = []
            for source in sources:
                try:
                    assert_asof_eligible(call.call_date, source.collected_at)
                except ValueError:
                    late_sources.append({"source_id": source.id, "provider": source.provider_name,
                                         "collected_at": source.collected_at.isoformat()})
            status = "fail" if late_sources else "pass"
            if status == "pass" and "retrospective_source_data" not in signal.warnings:
                asof_eligible_signal_ids.add(signal.id)
            if signal.validation_status != "superseded":
                signal.validation_status = "warnings" if late_sources else "passed"
            details = {"call_date": call.call_date.isoformat(), "sources_after_call": late_sources,
                       "signal_has_retrospective_warning": "retrospective_source_data" in signal.warnings}
            report["asof_checks"].append({"signal_id": signal.id, "call_id": signal.call_id,
                                          "status": status, **details})
            result_id = stable_id("asof_validation", signal.id)
            validation = db.get(ValidationResult, result_id)
            if validation is None:
                validation = ValidationResult(id=result_id, call_id=signal.call_id,
                                              signal_id=signal.id, check_name="source_asof_availability",
                                              status=status, details=details)
                db.add(validation)
            else:
                validation.status = status
                validation.details = details
        if args.returns_csv:
            with args.returns_csv.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            required = {"signal_id", "call_date", "composite_score", "forward_return_30d",
                        "forward_return_60d", "forward_return_90d"}
            if not rows or not required.issubset(rows[0]):
                raise ValueError(f"returns CSV must contain columns: {', '.join(sorted(required))}")
            signal_by_id = {signal.id: signal for signal in stored_signals}
            normalized = []
            rejected_rows = 0
            for row in rows:
                signal = signal_by_id.get(row["signal_id"])
                if signal is None:
                    raise ValueError(f"returns row references unknown signal_id: {row['signal_id']}")
                if signal.id not in asof_eligible_signal_ids:
                    rejected_rows += 1
                    continue
                call = db.get(EarningsCall, signal.call_id)
                item = {"signal_id": signal.id,
                        "call_date": call.call_date.date().isoformat(),
                        "composite_score": signal.composite_score}
                for horizon in (30, 60, 90):
                    value = row.get(f"forward_return_{horizon}d", "")
                    item[f"forward_return_{horizon}d"] = float(value) if value else None
                normalized.append(item)
            report["historical_research"] = evaluate_dataset(normalized, args.train_fraction)
            report["historical_research"]["rejected_non_asof_or_retrospective_rows"] = rejected_rows
    output = ROOT / "data/outputs" / "phase7_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"asof_checks": len(report["asof_checks"]),
                      "asof_failures": sum(item["status"] == "fail" for item in report["asof_checks"]),
                      "historical_research": report["historical_research"] is not None,
                      "artifact_path": str(output)}, indent=2))


if __name__ == "__main__":
    main()
