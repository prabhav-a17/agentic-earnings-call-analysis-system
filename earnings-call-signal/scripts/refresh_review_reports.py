"""Rebuild the saved library reports from themselves: no transcripts, no model, a few seconds.

Verdicts, reasons and quotes are reused exactly as saved; only the parts computed from them
(each executive's comparison with earlier calls, the topic grid, market context, the index)
are recomputed. Run it after pulling a change to how reports are assembled.

    python scripts/refresh_review_reports.py
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.review.library import (MARKET_CSV, REVIEW_DIR, assemble, load_scored_from_reports,  # noqa: E402
                                            write_index, write_reports)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(REVIEW_DIR))
    parser.add_argument("--market-csv", default=str(MARKET_CSV))
    args = parser.parse_args()
    out_dir, market_csv = Path(args.out_dir), Path(args.market_csv)

    calls = load_scored_from_reports(out_dir)
    if not calls:
        print(f"No saved library reports in {out_dir}. Build them first: python scripts/build_review_library.py")
        return 1
    had_market = False
    for call in calls:
        saved = json.loads((out_dir / f"{call.meta['call_id']}.json").read_text(encoding="utf-8"))
        had_market = had_market or bool(saved.get("market", {}).get("available"))
    if had_market and not market_csv.exists():
        print(f"{market_csv} is missing, so refreshing would drop the stock moves already in the reports. "
              "Rebuild it first: python scripts/build_market_context.py")
        return 1

    reports = assemble(calls, market_csv if market_csv.exists() else None)
    write_reports(reports, out_dir)
    write_index(out_dir)
    print(f"Refreshed {len(reports)} reports in {out_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
