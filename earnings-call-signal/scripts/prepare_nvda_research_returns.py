"""Build offline NVDA outcomes from verified event dates and authorized adjusted closes."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from datetime import date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (30, 60, 90)
RETURN_FIELDS = [f"forward_return_{h}d" for h in HORIZONS]


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns: {', '.join(required)}")
        return list(reader)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_prices(path):
    prices = {}
    for row in read_csv(path, ["date", "ticker", "adjusted_close"]):
        if row["ticker"].strip().upper() != "NVDA":
            continue
        day = date.fromisoformat(row["date"])
        price = Decimal(row["adjusted_close"])
        if day in prices or not price.is_finite() or price <= 0:
            raise ValueError(f"Duplicate date or invalid NVDA adjusted close: {day}")
        prices[day] = price
    if not prices:
        raise ValueError("Price CSV has no NVDA observations.")
    return prices


def calculate(audit, prices, unit):
    dates = sorted(prices)
    results = []
    excluded = Counter()
    seen = set()
    for row in audit:
        if row["ticker"] != "NVDA":
            continue
        if row["status"] != "verified":
            excluded[row["status"]] += 1
            continue
        stamp = datetime.fromisoformat(row["verified_call_at_et"])
        if stamp.utcoffset() is None or (stamp.hour, stamp.minute) < (16, 0):
            raise ValueError(f"Expected a timezone-aware after-close event: {row['call_id']}")
        event = stamp.date()
        call_id = row["call_id"]
        if not call_id or call_id in seen:
            raise ValueError(f"Missing or duplicate verified call ID: {call_id}")
        seen.add(call_id)
        i = bisect_left(dates, event)
        result = {"call_id": call_id, "call_date": event.isoformat(),
                  "start_date": event.isoformat() if event in prices else ""}
        for h in HORIZONS:
            target = event + timedelta(days=h)
            j = (i + h if unit == "trading" else bisect_right(dates, target) - 1)
            ready = (event in prices and i < j < len(dates)
                     and (unit == "trading" or dates[-1] >= target))
            result[f"end_date_{h}d"] = dates[j].isoformat() if ready else ""
            result[f"forward_return_{h}d"] = (
                str(prices[dates[j]] / prices[event] - 1) if ready else ""
            )
        results.append(result)
    return sorted(results, key=lambda row: row["call_date"]), excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--horizon-unit", choices=["calendar", "trading"], required=True)
    parser.add_argument("--audit", type=Path, default=ROOT / "data/reference/call_metadata_review.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/outputs/nvda_market")
    parser.add_argument("--signal-map", type=Path, help="Optional eligible call_id,signal_id CSV")
    args = parser.parse_args()

    source = json.loads(args.source.read_text(encoding="utf-8"))
    required = ("provider", "dataset", "source_url", "license_or_terms_reference",
                "authorized_use_and_sharing_notes", "collected_at_utc", "price_definition")
    missing = [key for key in required if not str(source.get(key) or "").strip()]
    if missing:
        parser.error("Complete the source record first: " + ", ".join(missing))
    if datetime.fromisoformat(source["collected_at_utc"]).utcoffset() != timedelta(0):
        parser.error("collected_at_utc must have a UTC offset of zero.")

    prices = read_prices(args.prices)
    audit = read_csv(args.audit, ["call_id", "ticker", "status", "verified_call_at_et"])
    rows, excluded = calculate(audit, prices, args.horizon_unit)
    fields = ["call_id", "call_date", "start_date"]
    for h, field in zip(HORIZONS, RETURN_FIELDS):
        fields.extend([f"end_date_{h}d", field])
    mapped = []
    if args.signal_map:
        signals = read_csv(args.signal_map, ["call_id", "signal_id"])
        by_call = {row["call_id"]: row for row in rows}
        ids = set()
        calls = set()
        for row in signals:
            call_id, signal_id = row["call_id"], row["signal_id"].strip()
            if call_id not in by_call or not signal_id or signal_id in ids or call_id in calls:
                raise ValueError(f"Expected one unique signal for a verified call: {call_id}")
            ids.add(signal_id)
            calls.add(call_id)
            outcome = by_call[call_id]
            mapped.append({"signal_id": signal_id, "call_date": outcome["call_date"],
                           "composite_score": "", **{key: outcome[key] for key in RETURN_FIELDS}})
        if not mapped:
            parser.error("The signal map has no rows.")
    write_csv(args.output_dir / "nvda_forward_returns_by_call.csv", fields, rows)
    if mapped:
        write_csv(args.output_dir / "nvda_returns_for_validation.csv",
                  ["signal_id", "call_date", "composite_score", *RETURN_FIELDS], mapped)
    report = {
        "source": source,
        "price_sha256": sha256(args.prices.read_bytes()).hexdigest(),
        "audit_sha256": sha256(args.audit.read_bytes()).hexdigest(),
        "price_start": min(prices).isoformat(), "price_end": max(prices).isoformat(),
        "price_observations": len(prices), "horizon_unit": args.horizon_unit,
        "anchor": "after-close event-day adjusted close",
        "verified_calls": len(rows), "excluded_audit_rows": dict(excluded),
        "calls_missing_event_close": sum(not row["start_date"] for row in rows),
        "completed_by_horizon": {field: sum(bool(row[field]) for row in rows)
                                 for field in RETURN_FIELDS},
        "mapped_signals": len(mapped),
    }
    (args.output_dir / "market_data_provenance.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
