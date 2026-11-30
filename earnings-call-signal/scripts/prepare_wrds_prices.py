"""Turn a WRDS price export into the price file and source record the return builders need.

  python scripts/prepare_wrds_prices.py --wrds-csv ~/Downloads/crsp_daily.csv \\
      --exported-at "2026-11-30T15:10:00-05:00" \\
      --license-note "Georgia Tech WRDS subscription; academic course use; raw data not shared outside the team"

Steps for the WRDS web query are in docs/WRDS_PRICE_EXPORT.md. The script:

1. reads a CRSP daily (current or legacy format) or Compustat Security Daily export,
2. builds one adjusted series per ticker (total-return index for CRSP) and checks for
   duplicate dates, missing returns and sessions present for one ticker but not the other,
3. writes data/raw/prices/wrds_adjusted_prices.csv (ignored by Git) and a completed
   market_data_source.json next to it,
4. reports which reviewed NVIDIA calls the file covers for each return window, and
5. optionally converts an I/B/E/S surprise export (--ibes-csv) for the 1-day control.

It prints the build_returns_dataset.py command to run next.
"""

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.providers.wrds_prices import convert_wrds_export, load_eps_surprises, write_prices
from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.returns import ALL_HORIZONS, first_close_after
from earnings_signal.validation.timing import assess_with_evidence


def coverage(review_path: Path, dates_by_ticker: dict, ticker: str = "NVDA") -> dict:
    """Which reviewed calls have each return window inside the price file.

    Uses the strict availability rule with the review alone; calls that need database
    evidence (recording durations) show as ineligible until it is supplied.
    """
    if not review_path.is_file() or ticker not in dates_by_ticker:
        return {}
    dates = sorted(dates_by_ticker[ticker])
    out = {"calls": 0, "eligible_timing": 0, "covered_by_horizon": {str(h): 0 for h in ALL_HORIZONS},
           "ineligible_timing": [], "not_covered": []}
    for call in load_call_review(review_path).values():
        if call.ticker != ticker or not call.usable:
            continue
        out["calls"] += 1
        timing = assess_with_evidence(call.call_id, call, None)
        if not timing.eligible:
            out["ineligible_timing"].append({"call_id": call.call_id, "reasons": timing.reasons})
            continue
        out["eligible_timing"] += 1
        entry = first_close_after(dates, timing.signal_available_at)
        local_day = call.event_at.date()
        missing = []
        for horizon in ALL_HORIZONS:
            if horizon in (1, 5):
                ok = entry + horizon < len(dates)
            else:
                ok = entry < len(dates) and dates[-1] >= local_day + timedelta(days=horizon)
            out["covered_by_horizon"][str(horizon)] += ok
            if not ok:
                missing.append(f"{horizon}d")
        if missing:
            out["not_covered"].append({"call_id": call.call_id, "missing_windows": missing})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wrds-csv", type=Path, required=True, help="CSV downloaded from the WRDS query form")
    parser.add_argument("--exported-at", required=True,
                        help="when you downloaded the file, ISO time with zone, e.g. 2026-11-30T15:10:00-05:00")
    parser.add_argument("--license-note", required=True,
                        help="your team's authorization statement for using this data")
    parser.add_argument("--tickers", default="NVDA,SPY")
    parser.add_argument("--output", type=Path, default=ROOT / "data/raw/prices/wrds_adjusted_prices.csv")
    parser.add_argument("--ibes-csv", type=Path, help="optional I/B/E/S surprise export for the 1-day control")
    parser.add_argument("--call-review", type=Path, default=ROOT / "data/reference/call_metadata_review.csv")
    args = parser.parse_args()
    exported = datetime.fromisoformat(args.exported_at.replace("Z", "+00:00"))
    if exported.tzinfo is None:
        parser.error("--exported-at needs a time zone, e.g. -05:00")
    tickers = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
    result = convert_wrds_export(args.wrds_csv, tickers)
    missing_tickers = sorted(tickers - set(result["report"]["tickers"]))
    if missing_tickers:
        parser.error(f"the export has no rows for: {', '.join(missing_tickers)}")
    write_prices(result["rows"], args.output)
    dates_by_ticker = {}
    for ticker, day, _ in result["rows"]:
        dates_by_ticker.setdefault(ticker, set()).add(day)
    exported_utc = exported.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    source = {
        "provider": "Wharton Research Data Services (WRDS)",
        "dataset": result["dataset"],
        "source_url": "https://wrds-www.wharton.upenn.edu/",
        "license_or_terms_reference": "WRDS subscriber agreement of the user's institution (academic, non-commercial use)",
        "authorized_use_and_sharing_notes": args.license_note,
        "collected_at_utc": exported_utc,
        "price_definition": ("total-return index compounded from daily returns (dividends and splits included)"
                             if result["format"].startswith("crsp") else
                             "prccd / ajexdi * trfd (split- and dividend-adjusted)"),
        "raw_export_sha256": sha256(args.wrds_csv.read_bytes()).hexdigest(),
        "normalized_file_sha256": sha256(args.output.read_bytes()).hexdigest(),
    }
    source_path = args.output.with_name("market_data_source.json")
    source_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    report = {"normalized_prices": str(args.output), "source_record": str(source_path), **result["report"],
              "nvda_call_coverage": coverage(args.call_review, dates_by_ticker)}
    if args.ibes_csv:
        surprises = load_eps_surprises(args.ibes_csv)
        surprise_path = args.output.with_name("eps_surprises.csv")
        surprise_path.write_text("ticker,announcement_date,eps_surprise\n" + "".join(
            f"{row['ticker']},{row['announcement_date'].isoformat()},{row['eps_surprise']:.10g}\n"
            for row in sorted(surprises, key=lambda r: (r["ticker"], r["announcement_date"]))), encoding="utf-8")
        report["eps_surprises"] = {"path": str(surprise_path), "rows": len(surprises)}
    print(json.dumps(report, indent=2))
    command = ["python scripts/build_returns_dataset.py", f'--prices-csv "{args.output}"',
               "--benchmark-ticker SPY", '--source-name "WRDS"',
               f'--source-url "{source["source_url"]}"', f'--licensing-notes "{args.license_note}"',
               f'--source-collected-at "{exported_utc}"']
    if args.ibes_csv:
        command.append(f'--eps-surprise-csv "{args.output.with_name("eps_surprises.csv")}"')
    print("\nNext:\n  " + " \\\n    ".join(command))


if __name__ == "__main__":
    main()
