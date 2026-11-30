"""Write data/processed/call_market_context.csv: each library call's post-call move.

Return from the last close at or before the verified call start to the first close after it,
for the stock and the benchmark over identical dates. Needs only the verified start time,
so it covers every reviewed call (unlike the signal-timing rule). Inputs and output are
derived from licensed WRDS data and stay local (data/raw and data/processed are ignored).

    python scripts/build_market_context.py --prices-csv data/raw/prices/wrds_adjusted_prices.csv
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.review.library import MARKET_CSV, load_manifest  # noqa: E402
from earnings_signal.review.market import build_market_rows, write_market_rows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prices-csv", default=str(ROOT / "data/raw/prices/wrds_adjusted_prices.csv"))
    parser.add_argument("--call-review", default=str(ROOT / "data/reference/call_metadata_review.csv"))
    parser.add_argument("--manifest", default=str(ROOT / "configs/review_library.json"))
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--output", default=str(MARKET_CSV))
    args = parser.parse_args()
    calls = load_manifest(args.manifest)
    rows = build_market_rows(args.prices_csv, args.call_review, [c["call_id"] for c in calls],
                             ticker=calls[0]["ticker"] if calls else "NVDA", benchmark=args.benchmark,
                             source="WRDS CRSP daily (adjusted); last close at/before call start to first close after")
    write_market_rows(rows, args.output)
    for row in rows:
        print(row["call_id"], row["anchor_close_date"] or "-", "->", row["reaction_end_date"] or "-",
              row["reaction_return"] or "no data", row["excess_return"] or "")
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
