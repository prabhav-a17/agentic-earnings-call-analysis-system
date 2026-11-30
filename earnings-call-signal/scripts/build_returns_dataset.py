"""Create offline forward-return labels (1/5 trading days, 30/60/90 calendar days) from local prices.

Windows start at the first close after each signal could have existed, under the
availability rule in src/earnings_signal/validation/timing.py. Evidence comes from
data/reference/call_metadata_review.csv (official start times, feed stamps) and from
this database (recording durations, import times, signal-ready times). Calls whose
availability cannot be established get no returns and say why; the old date-proxy
windows are available only with --allow-unverified-timing and are labeled as such.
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
from datetime import timedelta

from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.timing import (AVAILABILITY_RULE, DEFAULT_PROCESSING_LATENCY,
                                               assess_with_evidence, load_timing_evidence)
from earnings_signal.validation.timing_db import evidence_from_database
from earnings_signal.validation.returns import (ALL_HORIZONS, HORIZON_DEFINITIONS,
                                                build_forward_return_labels, label_fieldnames)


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
                        help="ignore the reviewed call inventory (every call then lacks verified timing)")
    parser.add_argument("--timing-evidence", type=Path,
                        help="optional CSV from export_call_timing_evidence.py; overrides evidence read here")
    parser.add_argument("--processing-latency-hours", type=float,
                        default=DEFAULT_PROCESSING_LATENCY.total_seconds() / 3600,
                        help="hours from public availability to a ready signal (default: %(default)s)")
    parser.add_argument("--allow-unverified-timing", action="store_true",
                        help="give calls without eligible timing the legacy date-proxy 30/60/90-day windows "
                             "(labeled legacy_unverified; excluded from strict evaluation)")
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
        db_evidence = evidence_from_database(db, sorted({call.id for _, call, _ in records}))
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
    file_evidence = load_timing_evidence(args.timing_evidence) if args.timing_evidence else {}
    latency = timedelta(hours=args.processing_latency_hours)
    signal_rows = []
    for signal, call, company in records:
        evidence = {**db_evidence.get(call.id, {}),
                    **{k: v for k, v in file_evidence.get(call.id, {}).items() if v}}
        item = {"signal_id": signal.id, "call_id": call.id, "ticker": company.ticker,
                "call_date": call.call_date,
                "timing": assess_with_evidence(call.id, reviewed.get(call.id), evidence, latency)}
        if args.allow_unverified_timing and not item["timing"].eligible and item["timing"].status != "excluded":
            del item["timing"]
        signal_rows.append(item)
    labels = build_forward_return_labels(signal_rows, prices, args.benchmark_ticker,
                                         allow_unverified_timing=args.allow_unverified_timing)
    surprises = load_eps_surprises(args.eps_surprise_csv) if args.eps_surprise_csv else None
    if surprises is not None:
        for row in labels:
            row["eps_surprise"] = (match_surprise(surprises, row["ticker"],
                                                  datetime.fromisoformat(row["signal_date"]).date())
                                   if row.get("signal_date") else None)
            if row["eps_surprise"] is None:
                row["warnings"].append("eps_surprise_not_found_within_3_days")
    fieldnames = label_fieldnames(bool(args.benchmark_ticker), ["signal_id", "call_id"])
    if surprises is not None:
        fieldnames.insert(fieldnames.index("warnings"), "eps_surprise")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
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
                "availability_rule": AVAILABILITY_RULE,
                "processing_latency_hours": args.processing_latency_hours,
                "entry_rule": HORIZON_DEFINITIONS["entry_close"],
                "horizon_definitions": HORIZON_DEFINITIONS,
                "horizons": list(ALL_HORIZONS),
                "call_review": ({"path": str(review_path),
                                 "sha256": sha256(review_path.read_bytes()).hexdigest(),
                                 "calls_in_review": len(reviewed)}
                                if reviewed else None),
                "timing_evidence_file": str(args.timing_evidence) if args.timing_evidence else None,
                "timing_status_counts": {
                    status: sum(row["timing_status"] == status for row in labels)
                    for status in sorted({row["timing_status"] for row in labels})},
                "ineligible_or_excluded": [
                    {"call_id": row["call_id"], "status": row["timing_status"], "reasons": row["timing_reasons"]}
                    for row in labels if row["timing_status"] in ("ineligible", "excluded")],
                "forward_returns_used_only_for_offline_evaluation": True,
                "missing_window_count_by_horizon": {
                    str(horizon): sum(row.get(f"forward_return_{horizon}d") is None for row in labels)
                    for horizon in ALL_HORIZONS},
                "limitations": ["daily data cannot resolve intraday event timing; closes are taken as 4 p.m. "
                                "New York time",
                                "signal availability for historical calls is modeled as public availability plus "
                                "a fixed processing latency; recorded signal-ready times of backfilled calls "
                                "reflect when the project ran, not what was possible at the time",
                                "publisher timestamps are publisher-reported evidence, not proof of first "
                                "publication",
                                "announcement_reaction_return predates every signal and is a control only",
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
