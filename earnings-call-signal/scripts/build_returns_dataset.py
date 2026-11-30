"""Create offline forward-return labels (1-day reaction, 5-day drift, 30/60/90 days) from local prices.

Calls listed in data/reference/call_metadata_review.csv use their verified start
time; calls marked wrong_recording get no returns. Other calls keep the stored
call date and only the 30/60/90-day windows.
"""

import argparse
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Company, EarningsCall, Signal
from earnings_signal.providers.local import LocalCSVMarketDataProvider
from earnings_signal.providers.wrds_prices import load_eps_surprises, match_surprise
from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.returns import (ALL_HORIZONS, HORIZON_DEFINITIONS,
                                                build_forward_return_labels)


def _database_url(url: str) -> str:
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        return "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    return url


def _load_prices(path: Path) -> tuple[dict[str, list[tuple[date, float]]], int]:
    provider = LocalCSVMarketDataProvider(path)
    return provider.prices, provider.row_count


def build_price_source_manifest(path: Path, source_name: str, source_url: str | None,
                                licensing_notes: str, source_collected_at: str | None,
                                row_count: int, manifest_created_at: str) -> dict:
    """Record provenance for a local price file without inferring its usage rights."""
    notes = licensing_notes.strip()
    name = source_name.strip()
    collected_at = None
    if source_collected_at and source_collected_at.strip():
        parsed = datetime.fromisoformat(source_collected_at.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("source collection timestamp must include a timezone")
        collected_at = parsed.astimezone(timezone.utc).isoformat()
    return {
        "provider_name": name or "unspecified_local_price_file",
        "source_url": source_url.strip() if source_url and source_url.strip() else None,
        "local_path": str(path),
        "collected_at": collected_at,
        "manifest_created_at": manifest_created_at,
        "row_count": row_count,
        "licensing_notes": notes or None,
        "metadata_complete": bool(name and notes and collected_at),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices-csv", type=Path, required=True,
                        help="local daily adjusted-close CSV with ticker,date,adjusted_close")
    parser.add_argument("--output", type=Path, default=Path("data/processed/forward_returns.csv"))
    parser.add_argument("--benchmark-ticker", help="optional benchmark present in the same price CSV, e.g. SPY")
    parser.add_argument("--source-name", default="",
                        help="price vendor or source name, recorded in the local manifest")
    parser.add_argument("--source-url", help="source page or download URL, if available")
    parser.add_argument("--licensing-notes", default="",
                        help="applicable usage terms or authorization notes; do not assume redistribution rights")
    parser.add_argument("--source-collected-at",
                        help="when this price file was obtained, as an ISO timestamp with timezone")
    parser.add_argument("--signal-id", action="append", help="limit to these signal IDs; repeat as needed")
    parser.add_argument("--call-review", type=Path,
                        help="reviewed call inventory with verified start times "
                             "(default: data/reference/call_metadata_review.csv when present)")
    parser.add_argument("--eps-surprise-csv", type=Path,
                        help="optional earnings surprises (ticker,announcement_date,eps_surprise or an I/B/E/S "
                             "export); adds an eps_surprise column used as the 1-day window's control")
    parser.add_argument("--no-call-review", action="store_true",
                        help="ignore the reviewed call inventory and use stored call dates only")
    parser.add_argument("--force", action="store_true", help="replace existing output and manifest")
    args = parser.parse_args()
    prices_path = args.prices_csv if args.prices_csv.is_absolute() else ROOT / args.prices_csv
    if not prices_path.is_file():
        parser.error(f"prices CSV not found: {prices_path}")
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    manifest_path = output_path.with_suffix(".manifest.json")
    if not args.force and (output_path.exists() or manifest_path.exists()):
        parser.error(f"output already exists; choose another --output or pass --force: {output_path}")

    prices, price_row_count = _load_prices(prices_path)
    config = load_config(ROOT / "configs/signal_config.yaml")
    engine = create_db_engine(_database_url(config.paths.database_url))
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions() as db:
        query = (select(Signal, EarningsCall, Company)
                 .join(EarningsCall, Signal.call_id == EarningsCall.id)
                 .join(Company, EarningsCall.company_id == Company.id)
                 .where(Signal.validation_status != "superseded")
                 .order_by(EarningsCall.call_date, Signal.id))
        if args.signal_id:
            query = query.where(Signal.id.in_(args.signal_id))
        records = db.execute(query).all()
    if args.signal_id:
        found = {signal.id for signal, _, _ in records}
        missing = sorted(set(args.signal_id) - found)
        if missing:
            parser.error(f"unknown or superseded signal IDs: {', '.join(missing)}")
    if not records:
        parser.error("no stored signals found; generate signals before building return labels")
    review_path = None if args.no_call_review else (
        args.call_review if args.call_review else ROOT / "data/reference/call_metadata_review.csv")
    if review_path is not None and not review_path.is_absolute():
        review_path = ROOT / review_path
    if args.call_review and not review_path.is_file():
        parser.error(f"call review not found: {review_path}")
    reviewed = load_call_review(review_path) if review_path is not None and review_path.is_file() else {}
    signal_rows = []
    for signal, call, company in records:
        item = {"signal_id": signal.id, "call_id": call.id, "ticker": company.ticker,
                "call_date": call.call_date}
        review = reviewed.get(call.id)
        if review is not None:
            item["warnings"] = review.warnings
            if review.usable:
                item.update(event_at=review.event_at, available_at=review.available_at,
                            event_time_source=f"call_review:{review.status}")
            else:
                item.update(exclude=True, event_time_source=f"call_review:{review.status}")
        signal_rows.append(item)
    labels = build_forward_return_labels(signal_rows, prices, args.benchmark_ticker)
    surprises = load_eps_surprises(args.eps_surprise_csv) if args.eps_surprise_csv else None
    if surprises is not None:
        for row in labels:
            row["eps_surprise"] = match_surprise(surprises, row["ticker"],
                                                 datetime.fromisoformat(row["signal_date"]).date())
            if row["eps_surprise"] is None:
                row["warnings"].append("eps_surprise_not_found_within_3_days")
    fieldnames = ["signal_id", "call_id", "ticker", "signal_date", "event_time_source", "event_at",
                  "available_at", "reaction_window_start", "return_window_start", "benchmark_ticker"]
    if surprises is not None:
        fieldnames.append("eps_surprise")
    for horizon in ALL_HORIZONS:
        fieldnames.extend([f"forward_return_{horizon}d", f"return_window_end_{horizon}d"])
        if args.benchmark_ticker:
            fieldnames.extend([f"benchmark_return_{horizon}d", f"forward_excess_return_{horizon}d"])
    fieldnames.append("warnings")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in labels:
            writer.writerow({**row, "warnings": json.dumps(row["warnings"], separators=(",", ":"))})

    run_at = datetime.now(timezone.utc).isoformat()
    price_source = build_price_source_manifest(
        prices_path, args.source_name, args.source_url, args.licensing_notes,
        args.source_collected_at, price_row_count, run_at,
    )
    manifest = {"created_at": run_at, "signal_count": len(signal_rows),
                "price_row_count": price_row_count,
                "price_file_sha256": sha256(prices_path.read_bytes()).hexdigest(),
                "price_source": price_source,
                "benchmark_ticker": args.benchmark_ticker,
                "event_anchor": ("verified calls: first close after the replay could be processed "
                                 "(later of call start + 90 min and feed publication); other calls: first "
                                 "trading close strictly after the stored call date"),
                "horizon_definitions": HORIZON_DEFINITIONS,
                "horizons": list(ALL_HORIZONS),
                "call_review": ({"path": str(review_path),
                                 "sha256": sha256(review_path.read_bytes()).hexdigest(),
                                 "calls_in_review": len(reviewed)}
                                if reviewed else None),
                "event_time_source_counts": {
                    source: sum(row["event_time_source"] == source for row in labels)
                    for source in sorted({row["event_time_source"] for row in labels})},
                "forward_returns_used_only_for_offline_evaluation": True,
                "missing_window_count_by_horizon": {
                    str(horizon): sum(row.get(f"forward_return_{horizon}d") is None for row in labels)
                    for horizon in ALL_HORIZONS},
                "limitations": ["daily data cannot resolve intraday event timing",
                                "the 1-day reaction includes the earnings release and is not tradable by a "
                                "signal produced after the call",
                                "adjusted-close results depend on the supplied vendor's corporate-action revisions",
                                "labels are outcomes, never live inference features"],
                "warnings": ([] if price_source["metadata_complete"] else
                             ["price_source_provenance_incomplete: record source name and licensing notes"])}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"signal_count": len(signal_rows), "price_rows": price_row_count,
                      "output_csv": str(output_path), "manifest": str(manifest_path),
                      "benchmark_ticker": args.benchmark_ticker}, indent=2))


if __name__ == "__main__":
    main()
