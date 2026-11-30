"""Build per-call forward returns for every reviewed call, without the project database.

  python scripts/build_call_returns.py --prices-csv data/raw/prices/wrds_adjusted_prices.csv \\
      --source data/raw/prices/market_data_source.json

Uses the verified call times in data/reference/call_metadata_review.csv and the
price file written by prepare_wrds_prices.py. Writes, by default to the ignored
data/processed/ folder:

* call_returns.csv: one row per call ID with the 1-day reaction, 5-day drift and
  30/60/90-day windows, raw, SPY benchmark and excess returns, and window dates;
* call_returns.manifest.json: price source, license note, collection time, file
  hashes, window definitions and coverage counts.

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
from earnings_signal.validation.returns import ALL_HORIZONS, HORIZON_DEFINITIONS, build_forward_return_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prices-csv", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="market_data_source.json from prepare_wrds_prices.py")
    parser.add_argument("--call-review", type=Path, default=ROOT / "data/reference/call_metadata_review.csv")
    parser.add_argument("--benchmark-ticker", default="SPY")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/call_returns.csv")
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    provider = LocalCSVMarketDataProvider(args.prices_csv)
    reviewed = load_call_review(args.call_review)
    calls = []
    for call in sorted(reviewed.values(), key=lambda c: (c.event_at or datetime.min.replace(tzinfo=timezone.utc))):
        item = {"signal_id": call.call_id, "call_id": call.call_id, "ticker": call.ticker,
                "call_date": call.event_at, "warnings": call.warnings,
                "event_time_source": f"call_review:{call.status}"}
        if call.usable:
            item.update(event_at=call.event_at, available_at=call.available_at)
        else:
            item["exclude"] = True
        calls.append(item)
    labels = build_forward_return_labels(calls, provider.prices, args.benchmark_ticker)
    for row, call in zip(labels, calls):
        row["fiscal_quarter"] = reviewed[call["call_id"]].fiscal_quarter
        row["review_status"] = reviewed[call["call_id"]].status
        row.pop("signal_id")
    fields = ["call_id", "ticker", "fiscal_quarter", "review_status", "signal_date", "event_at", "available_at",
              "reaction_window_start", "return_window_start", "benchmark_ticker"]
    for horizon in ALL_HORIZONS:
        fields += [f"forward_return_{horizon}d", f"return_window_end_{horizon}d",
                   f"benchmark_return_{horizon}d", f"forward_excess_return_{horizon}d"]
    fields.append("warnings")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in labels:
            writer.writerow({**row, "warnings": json.dumps(row["warnings"], separators=(",", ":"))})
    usable = [row for row in labels if row["review_status"] != "wrong_recording"]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "price_source": source,
        "license_note_complete": bool(str(source.get("authorized_use_and_sharing_notes") or "").strip()
                                      and "pending" not in str(source.get("authorized_use_and_sharing_notes")).lower()),
        "price_file_sha256": sha256(args.prices_csv.read_bytes()).hexdigest(),
        "price_rows": provider.row_count,
        "price_coverage": {t: [rows[0][0].isoformat(), rows[-1][0].isoformat()] for t, rows in provider.prices.items()},
        "call_review_sha256": sha256(args.call_review.read_bytes()).hexdigest(),
        "benchmark_ticker": args.benchmark_ticker,
        "horizon_definitions": HORIZON_DEFINITIONS,
        "entry_rule": "first 4 p.m. close after the later of call start + 90 minutes and the replay's feed publication",
        "calls_in_review": len(labels),
        "excluded_calls": [row["call_id"] for row in labels if row["review_status"] == "wrong_recording"],
        "returns_available_by_horizon": {str(h): sum(row[f"forward_return_{h}d"] is not None for row in usable)
                                         for h in ALL_HORIZONS},
        "forward_returns_used_only_for_offline_evaluation": True,
        "limitations": ["the 1-day reaction includes the earnings release and is not tradable by a signal "
                        "produced after the call",
                        "daily closes cannot resolve intraday timing; closes are taken as 4 p.m. New York time",
                        "no earnings-surprise (I/B/E/S) data supplied, so the 1-day window has no surprise control"],
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("calls_in_review", "excluded_calls", "returns_available_by_horizon",
                                               "price_coverage", "license_note_complete")}, indent=2))
    print(f"wrote {args.output} and {args.output.with_suffix('.manifest.json').name}")


if __name__ == "__main__":
    main()
