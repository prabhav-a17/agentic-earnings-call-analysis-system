"""Offline forward-return label construction from local adjusted-close data."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta
from math import isfinite


HORIZONS = (30, 60, 90)


def _as_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _ordered_prices(prices: list[tuple[date, float]]) -> tuple[list[date], list[float]]:
    ordered = sorted(((_as_date(day), float(value)) for day, value in prices), key=lambda pair: pair[0])
    if len({day for day, _ in ordered}) != len(ordered):
        raise ValueError("duplicate adjusted-close dates for a ticker")
    if any(not isfinite(value) or value <= 0 for _, value in ordered):
        raise ValueError("adjusted-close prices must be finite and positive")
    return [day for day, _ in ordered], [value for _, value in ordered]


def _window_return(dates: list[date], values: list[float], event_date: date,
                   horizon_days: int) -> tuple[float | None, date | None, date | None]:
    """Return from first close after the event to first close on/after horizon date."""
    start_index = bisect_right(dates, event_date)
    target_date = event_date + timedelta(days=horizon_days)
    end_index = bisect_left(dates, target_date)
    if start_index >= len(dates) or end_index >= len(dates) or end_index <= start_index:
        return None, dates[start_index] if start_index < len(dates) else None, None
    return values[end_index] / values[start_index] - 1.0, dates[start_index], dates[end_index]


def build_forward_return_labels(signals: list[dict],
                                prices: dict[str, list[tuple[date, float]]],
                                benchmark_ticker: str | None = None) -> list[dict]:
    """Build decimal forward returns without exposing outcomes to inference features.

    The entry close is the first trading close strictly after the call date, which
    avoids using a same-day close that could precede an after-hours earnings call.
    Horizon endpoints use the first available close on or after N calendar days.
    """
    normalized = {str(ticker).upper(): _ordered_prices(rows)
                  for ticker, rows in prices.items()}
    benchmark = str(benchmark_ticker).upper() if benchmark_ticker else None
    output = []
    for signal in signals:
        ticker = str(signal.get("ticker") or "").upper()
        event_date = _as_date(signal["call_date"])
        row = {"signal_id": signal["signal_id"], "call_id": signal.get("call_id"),
               "ticker": ticker, "signal_date": event_date.isoformat(),
               "return_window_start": None, "benchmark_ticker": benchmark,
               "warnings": []}
        company_prices = normalized.get(ticker)
        if company_prices is None:
            row["warnings"].append("missing_company_price_series")
        benchmark_prices = normalized.get(benchmark) if benchmark else None
        if benchmark and benchmark_prices is None:
            row["warnings"].append("missing_benchmark_price_series")
        for horizon in HORIZONS:
            target, start, end = ((None, None, None) if company_prices is None else
                                  _window_return(*company_prices, event_date, horizon))
            row[f"forward_return_{horizon}d"] = target
            row[f"return_window_end_{horizon}d"] = end.isoformat() if end else None
            if start:
                row["return_window_start"] = start.isoformat()
            if target is None:
                row["warnings"].append(f"insufficient_forward_price_history:{horizon}d")
            if benchmark:
                benchmark_return, _, _ = ((None, None, None) if benchmark_prices is None else
                                          _window_return(*benchmark_prices, event_date, horizon))
                row[f"benchmark_return_{horizon}d"] = benchmark_return
                row[f"forward_excess_return_{horizon}d"] = (
                    target - benchmark_return if target is not None and benchmark_return is not None else None)
                if benchmark_return is None:
                    row["warnings"].append(f"insufficient_benchmark_history:{horizon}d")
        output.append(row)
    return output
