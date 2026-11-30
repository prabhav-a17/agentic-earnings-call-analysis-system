"""Descriptive market context: the stock's move from the last close before the call to the
first close after it, next to the benchmark over the same dates. This needs only the
verified call start time; it is context, never a prediction or a signal."""

import csv
from datetime import date
from pathlib import Path

from earnings_signal.review.schema import MarketContext
from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.returns import first_close_after


FIELDS = ["call_id", "ticker", "benchmark", "call_start", "anchor_close_date", "reaction_end_date",
          "reaction_return", "benchmark_return", "excess_return", "source"]


def _series(prices_csv: str | Path) -> dict[str, tuple[list[date], list[float]]]:
    rows: dict[str, list[tuple[date, float]]] = {}
    with open(prices_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(row["ticker"].upper(), []).append((date.fromisoformat(row["date"]),
                                                                float(row["adjusted_close"])))
    series = {}
    for ticker, values in rows.items():
        values.sort()
        series[ticker] = ([d for d, _ in values], [v for _, v in values])
    return series


def build_market_rows(prices_csv: str | Path, call_review_csv: str | Path, call_ids: list[str],
                      ticker: str = "NVDA", benchmark: str = "SPY", source: str = "") -> list[dict]:
    series = _series(prices_csv)
    reviewed = load_call_review(call_review_csv)
    stock = series.get(ticker.upper())
    bench = series.get(benchmark.upper())
    rows = []
    for call_id in call_ids:
        call = reviewed.get(call_id)
        row = {field: "" for field in FIELDS}
        row.update({"call_id": call_id, "ticker": ticker, "benchmark": benchmark, "source": source})
        if stock is None or call is None or not call.usable or call.event_at is None:
            rows.append(row)
            continue
        dates, values = stock
        end = first_close_after(dates, call.event_at)
        start = end - 1
        if start < 0 or end >= len(dates):
            rows.append(row)
            continue
        row["call_start"] = call.event_at.isoformat()
        row["anchor_close_date"] = dates[start].isoformat()
        row["reaction_end_date"] = dates[end].isoformat()
        reaction = values[end] / values[start] - 1.0
        row["reaction_return"] = f"{reaction:.6f}"
        if bench is not None:
            lookup = dict(zip(*bench))
            if dates[start] in lookup and dates[end] in lookup:
                bench_return = lookup[dates[end]] / lookup[dates[start]] - 1.0
                row["benchmark_return"] = f"{bench_return:.6f}"
                row["excess_return"] = f"{reaction - bench_return:.6f}"
        rows.append(row)
    return rows


def write_market_rows(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_market_context(path: str | Path | None) -> dict[str, MarketContext]:
    if not path or not Path(path).exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("reaction_return"):
                continue
            number = lambda key: float(row[key]) if row.get(key) else None  # noqa: E731
            out[row["call_id"]] = MarketContext(
                available=True, ticker=row.get("ticker") or None, benchmark=row.get("benchmark") or None,
                anchor_close_date=row.get("anchor_close_date") or None,
                reaction_end_date=row.get("reaction_end_date") or None,
                reaction_return=number("reaction_return"), benchmark_return=number("benchmark_return"),
                excess_return=number("excess_return"), source=row.get("source") or None)
    return out


def market_for(call_id: str, table: dict[str, MarketContext]) -> MarketContext:
    return table.get(call_id) or MarketContext(
        available=False, note="No market data for this call on this machine. Descriptive only when shown.")
