"""Offline forward-return label construction from local adjusted-close data.

Windows (decimal returns of adjusted closes; outcomes only, never inference inputs):

* 30/60/90: from the entry close to the first close on or after N calendar days
  after the event date.
* 1 (announcement reaction): from the last close at or before the call starts to
  the next close. It contains the earnings release itself, so it describes how
  the market reacted; a signal produced after the call could not have earned it.
* 5 (post-call drift): from the entry close to the fifth trading close after it.

The entry close is the first close strictly after the stored call date, or, when
a verified event time is supplied, the first close after the replay of the call
could have been processed. Short windows are computed only with a verified event
time, because a date-only proxy cannot tell a pre-market call from an after-hours
one. Closes are taken to happen at 4 p.m. New York time.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from zoneinfo import ZoneInfo


HORIZONS = (30, 60, 90)
SHORT_HORIZONS = (1, 5)
ALL_HORIZONS = SHORT_HORIZONS + HORIZONS
NEW_YORK = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)
HORIZON_DEFINITIONS = {
    "1": "announcement reaction: last close at or before the call start to the next close",
    "5": "post-call drift: entry close to the fifth trading close after it",
    "30": "entry close to the first close on or after 30 calendar days after the event date",
    "60": "entry close to the first close on or after 60 calendar days after the event date",
    "90": "entry close to the first close on or after 90 calendar days after the event date",
}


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


def _as_new_york(value: str | datetime) -> datetime:
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)  # stored times are UTC
    return moment.astimezone(NEW_YORK)


def first_close_after(dates: list[date], moment: datetime) -> int:
    """Index of the first session whose 4 p.m. close is strictly after ``moment``."""
    local = _as_new_york(moment)
    index = bisect_left(dates, local.date())
    if index < len(dates) and dates[index] == local.date() and local.time() >= MARKET_CLOSE:
        index += 1
    return index


def _between(dates: list[date], values: list[float], start: int, end: int) -> float | None:
    if 0 <= start < end < len(dates):
        return values[end] / values[start] - 1.0
    return None


def _benchmark_between(series: tuple[list[date], list[float]] | None, start: date | None,
                       end: date | None) -> float | None:
    """Benchmark return over exactly the company's window dates."""
    if series is None or start is None or end is None:
        return None
    dates, values = series
    i, j = bisect_left(dates, start), bisect_left(dates, end)
    if i < len(dates) and j < len(dates) and dates[i] == start and dates[j] == end:
        return values[j] / values[i] - 1.0
    return None


def _verified_windows(dates: list[date], values: list[float], event_at: datetime,
                      available_at: datetime | None) -> dict:
    """Window indexes for a call with a verified start time."""
    event_index = first_close_after(dates, event_at)   # first close after the call starts
    reaction_start = event_index - 1                    # last close at or before the start
    entry = max(event_index, first_close_after(dates, available_at or event_at))
    windows = {1: (reaction_start, event_index), 5: (entry, entry + 5)}
    event_date = _as_new_york(event_at).date()
    for horizon in HORIZONS:
        end = bisect_left(dates, event_date + timedelta(days=horizon))
        windows[horizon] = (entry, end)
    return {"entry": entry, "windows": windows, "event_date": event_date}


def build_forward_return_labels(signals: list[dict],
                                prices: dict[str, list[tuple[date, float]]],
                                benchmark_ticker: str | None = None) -> list[dict]:
    """Build decimal forward returns without exposing outcomes to inference features.

    Without a verified time, the entry close is the first trading close strictly
    after the stored call date, which avoids using a same-day close that could
    precede an after-hours earnings call, and only the 30/60/90-day windows are
    built. A signal dict may add ``event_at`` (verified call start, with time zone)
    and ``available_at`` (when a replay could first be processed); then the entry
    is the first close after ``available_at`` and the 1- and 5-day windows are
    added. Horizon endpoints use the first available close on or after N calendar
    days.
    """
    normalized = {str(ticker).upper(): _ordered_prices(rows)
                  for ticker, rows in prices.items()}
    benchmark = str(benchmark_ticker).upper() if benchmark_ticker else None
    output = []
    for signal in signals:
        ticker = str(signal.get("ticker") or "").upper()
        verified = signal.get("event_at") is not None
        event_date = (_as_new_york(signal["event_at"]).date() if verified
                      else _as_date(signal["call_date"]))
        row = {"signal_id": signal["signal_id"], "call_id": signal.get("call_id"),
               "ticker": ticker, "signal_date": event_date.isoformat(),
               "event_time_source": signal.get("event_time_source") or (
                   "verified_event_time" if verified else "stored_call_date"),
               "event_at": _as_new_york(signal["event_at"]).isoformat() if verified else None,
               "available_at": (_as_new_york(signal["available_at"]).isoformat()
                                if verified and signal.get("available_at") else None),
               "reaction_window_start": None, "return_window_start": None,
               "benchmark_ticker": benchmark, "warnings": list(signal.get("warnings") or [])}
        company_prices = normalized.get(ticker)
        if company_prices is None:
            row["warnings"].append("missing_company_price_series")
        benchmark_prices = normalized.get(benchmark) if benchmark else None
        if benchmark and benchmark_prices is None:
            row["warnings"].append("missing_benchmark_price_series")
        if signal.get("exclude"):
            for horizon in ALL_HORIZONS:
                row[f"forward_return_{horizon}d"] = None
                row[f"return_window_end_{horizon}d"] = None
                if benchmark:
                    row[f"benchmark_return_{horizon}d"] = None
                    row[f"forward_excess_return_{horizon}d"] = None
            output.append(row)
            continue
        plan = (_verified_windows(*company_prices, signal["event_at"], signal.get("available_at"))
                if verified and company_prices is not None else None)
        for horizon in ALL_HORIZONS:
            target = start_day = end_day = None
            if company_prices is not None and plan is not None:
                dates, values = company_prices
                start, end = plan["windows"][horizon]
                target = _between(dates, values, start, end)
                if target is not None:
                    start_day, end_day = dates[start], dates[end]
                    if horizon == 1 and (end_day - start_day).days > 4:
                        row["warnings"].append("reaction_window_spans_missing_sessions")
            elif company_prices is not None and horizon in HORIZONS:
                target, start_day, end_day = _window_return(*company_prices, event_date, horizon)
            if horizon == 1 and start_day:
                row["reaction_window_start"] = start_day.isoformat()
            elif start_day and row["return_window_start"] is None:
                row["return_window_start"] = start_day.isoformat()
            if horizon in SHORT_HORIZONS and not verified:
                row["warnings"].append(f"event_time_unverified:{horizon}d")
            elif target is None:
                row["warnings"].append(f"insufficient_forward_price_history:{horizon}d")
            row[f"forward_return_{horizon}d"] = target
            row[f"return_window_end_{horizon}d"] = end_day.isoformat() if target is not None else None
            if benchmark:
                if plan is not None or horizon in SHORT_HORIZONS:
                    benchmark_return = (_benchmark_between(benchmark_prices, start_day, end_day)
                                        if target is not None else None)
                else:
                    benchmark_return, _, _ = ((None, None, None) if benchmark_prices is None else
                                              _window_return(*benchmark_prices, event_date, horizon))
                row[f"benchmark_return_{horizon}d"] = benchmark_return
                row[f"forward_excess_return_{horizon}d"] = (
                    target - benchmark_return if target is not None and benchmark_return is not None else None)
                if target is not None and benchmark_return is None:
                    row["warnings"].append(f"insufficient_benchmark_history:{horizon}d")
        output.append(row)
    return output
