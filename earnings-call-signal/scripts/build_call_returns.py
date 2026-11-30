"""Build per-call forward returns for every reviewed call, without the project database.

  python scripts/build_call_returns.py --prices-csv data/raw/prices/wrds_adjusted_prices.csv \\
      --source data/raw/prices/market_data_source.json

Uses the official call times in data/reference/call_metadata_review.csv, optional
timing evidence exported from the project database (--timing-evidence), and the
price file written by prepare_wrds_prices.py. Windows start only after each signal
could have existed (src/earnings_signal/validation/timing.py); calls whose
availability cannot be established get no returns and the reasons. Writes, by
default to the ignored data/processed/ folder:

* call_returns.csv: one row per call ID with the timing evidence and status, the
  announcement reaction (control only), and 1/5/30/60/90-day returns from the entry
  close, raw, SPY benchmark and excess, with window dates;
* call_returns.manifest.json: price source, license note, collection time, file
  hashes, availability rule, window definitions and eligibility counts.

validate_signals.py --returns-csv accepts this file directly: it maps each call ID
to that call's current signal in whichever database it runs against.
"""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.providers.local import LocalCSVMarketDataProvider
from earnings_signal.validation.call_review import load_call_review
from datetime import timedelta

from earnings_signal.validation.returns import (ALL_HORIZONS, HORIZON_DEFINITIONS,
                                                build_forward_return_labels, label_fieldnames)
from earnings_signal.validation.timing import (AVAILABILITY_RULE, DEFAULT_PROCESSING_LATENCY,
                                               assess_with_evidence, load_timing_evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prices-csv", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="market_data_source.json from prepare_wrds_prices.py")
    parser.add_argument("--call-review", type=Path, default=ROOT / "data/reference/call_metadata_review.csv")
    parser.add_argument("--benchmark-ticker", default="SPY")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/call_returns.csv")
    parser.add_argument("--timing-evidence", type=Path,
                        help="CSV from export_call_timing_evidence.py (recording durations, import times)")
    parser.add_argument("--processing-latency-hours", type=float,
                        default=DEFAULT_PROCESSING_LATENCY.total_seconds() / 3600)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    provider = LocalCSVMarketDataProvider(args.prices_csv)
    reviewed = load_call_review(args.call_review)
    evidence = load_timing_evidence(args.timing_evidence) if args.timing_evidence else {}
    latency = timedelta(hours=args.processing_latency_hours)
    calls = []
    for call in sorted(reviewed.values(), key=lambda c: (c.event_at or datetime.min.replace(tzinfo=timezone.utc))):
        calls.append({"signal_id": call.call_id, "call_id": call.call_id, "ticker": call.ticker,
                      "timing": assess_with_evidence(call.call_id, call, evidence.get(call.call_id), latency)})
    labels = build_forward_return_labels(calls, provider.prices, args.benchmark_ticker)
    for row, call in zip(labels, calls):
        row["fiscal_quarter"] = reviewed[call["call_id"]].fiscal_quarter
        row["review_status"] = reviewed[call["call_id"]].status
        row.pop("signal_id")
    fields = label_fieldnames(True, ["call_id", "fiscal_quarter", "review_status"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in labels:
            writer.writerow({**row, "warnings": json.dumps(row["warnings"], separators=(",", ":"))})
    eligible = [row for row in labels if row["timing_status"] == "eligible"]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "price_source": source,
        "license_note_complete": bool(str(source.get("authorized_use_and_sharing_notes") or "").strip()
                                      and "pending" not in str(source.get("authorized_use_and_sharing_notes")).lower()),
        "price_file_sha256": sha256(args.prices_csv.read_bytes()).hexdigest(),
        "price_rows": provider.row_count,
        "price_coverage": {t: [rows[0][0].isoformat(), rows[-1][0].isoformat()] for t, rows in provider.prices.items()},
        "call_review_sha256": sha256(args.call_review.read_bytes()).hexdigest(),
        "timing_evidence_file": str(args.timing_evidence) if args.timing_evidence else None,
        "availability_rule": AVAILABILITY_RULE,
        "processing_latency_hours": args.processing_latency_hours,
        "benchmark_ticker": args.benchmark_ticker,
        "horizon_definitions": HORIZON_DEFINITIONS,
        "calls_in_review": len(labels),
        "timing_status_counts": {status: sum(row["timing_status"] == status for row in labels)
                                 for status in sorted({row["timing_status"] for row in labels})},
        "ineligible_or_excluded": [{"call_id": row["call_id"], "status": row["timing_status"],
                                    "reasons": row["timing_reasons"]}
                                   for row in labels if row["timing_status"] != "eligible"],
        "returns_available_by_horizon": {str(h): sum(row[f"forward_return_{h}d"] is not None for row in eligible)
                                         for h in ALL_HORIZONS},
        "forward_returns_used_only_for_offline_evaluation": True,
        "limitations": ["announcement_reaction_return predates every signal and is a control only",
                        "historical signal availability is modeled as public availability plus a fixed latency",
                        "publisher timestamps are publisher-reported evidence, not proof of first publication",
                        "daily closes cannot resolve intraday timing; closes are taken as 4 p.m. New York time",
                        "no earnings-surprise (I/B/E/S) data supplied, so the 1-day window has no surprise control"],
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("calls_in_review", "timing_status_counts", "ineligible_or_excluded",
                                               "returns_available_by_horizon", "price_coverage",
                                               "license_note_complete")}, indent=2))
    print(f"wrote {args.output} and {args.output.with_suffix('.manifest.json').name}")


if __name__ == "__main__":
    main()
