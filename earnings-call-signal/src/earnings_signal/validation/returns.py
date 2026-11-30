"""Offline forward-return labels from local adjusted-close data.

Outcomes only; never inference inputs. Every outcome window starts at the entry
close: the first 4 p.m. New York close strictly after the signal could have existed
(see validation.timing). A signal that becomes available after a close never
receives that close.

* 1 / 5: entry close to the 1st / 5th trading close after it.
* 30 / 60 / 90: entry close to the first close on or after N calendar days after the
  official call date.
* Announcement reaction (not an outcome): last close at or before the call start to
  the first close after it. It prices the earnings news before any signal exists,
  so it is used only as a control.

Calls without an eligible timing assessment get no returns unless the caller asks
for the legacy date-proxy windows explicitly (``allow_unverified_timing``), and
those rows are labeled ``legacy_unverified``.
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
    "1": "entry close to the next trading close",
    "5": "entry close to the fifth trading close after it",
    "30": "entry close to the first close on or after 30 calendar days after the official call date",
    "60": "entry close to the first close on or after 60 calendar days after the official call date",
    "90": "entry close to the first close on or after 90 calendar days after the official call date",
    "announcement_reaction": "last close at or before the call start to the first close after it (control only)",
    "entry_close": "first 4 p.m. New York close strictly after the signal-available time",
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


TIMING_FIELDS = ["timing_status", "timing_reasons", "availability_rule", "official_call_start",
                 "official_call_start_source", "official_call_end", "official_call_end_source",
                 "publisher_published_at", "publisher_timestamp_precision", "publisher_source",
                 "publisher_timestamp_used", "project_imported_at", "project_import_source",
                 "ingestion_delay_hours", "signal_ready_at", "signal_ready_source", "public_availability_at",
                 "availability_basis", "processing_latency_hours", "signal_available_at"]


def label_fieldnames(benchmark: bool, leading: list[str]) -> list[str]:
    """Column order shared by the return builders."""
    fields = list(leading) + ["ticker", "signal_date", *TIMING_FIELDS, "anchor_close_date",
                              "announcement_reaction_end_date", "announcement_reaction_return"]
    if benchmark:
        fields += ["benchmark_ticker", "announcement_benchmark_return", "announcement_excess_reaction_return"]
    fields += ["entry_close_date", "return_window_start"]
    for horizon in ALL_HORIZONS:
        fields += [f"forward_return_{horizon}d", f"return_window_end_{horizon}d"]
        if benchmark:
            fields += [f"benchmark_return_{horizon}d", f"forward_excess_return_{horizon}d"]
    return fields + ["warnings"]


def _close_moment(day: date) -> datetime:
    return datetime.combine(day, MARKET_CLOSE, NEW_YORK)


def _blank_outcomes(row: dict, benchmark: str | None) -> None:
    for horizon in ALL_HORIZONS:
        row[f"forward_return_{horizon}d"] = None
        row[f"return_window_end_{horizon}d"] = None
        if benchmark:
            row[f"benchmark_return_{horizon}d"] = None
            row[f"forward_excess_return_{horizon}d"] = None


def build_forward_return_labels(signals: list[dict],
                                prices: dict[str, list[tuple[date, float]]],
                                benchmark_ticker: str | None = None,
                                allow_unverified_timing: bool = False) -> list[dict]:
    """Build decimal returns that start only after each signal could have existed.

    Each signal dict has ``signal_id``, ``call_id``, ``ticker`` and either ``timing``
    (a ``validation.timing.CallTiming``) or, for the explicit legacy mode only,
    ``call_date``.
    """
    normalized = {str(ticker).upper(): _ordered_prices(rows) for ticker, rows in prices.items()}
    benchmark = str(benchmark_ticker).upper() if benchmark_ticker else None
    output = []
    for signal in signals:
        ticker = str(signal.get("ticker") or "").upper()
        timing = signal.get("timing")
        row = {"signal_id": signal["signal_id"], "call_id": signal.get("call_id"), "ticker": ticker,
               "benchmark_ticker": benchmark, "warnings": list(signal.get("warnings") or [])}
        if timing is not None:
            row.update(timing.provenance())
            row["warnings"].extend(w for w in timing.warnings if w not in row["warnings"])
        else:
            row.update(timing_status="legacy_unverified" if allow_unverified_timing else "ineligible",
                       timing_reasons="" if allow_unverified_timing else "timing_not_assessed")
        row.update(signal_date=None, anchor_close_date=None, announcement_reaction_end_date=None,
                   announcement_reaction_return=None, entry_close_date=None, return_window_start=None)
        if benchmark:
            row.update(announcement_benchmark_return=None, announcement_excess_reaction_return=None)
        _blank_outcomes(row, benchmark)
        company = normalized.get(ticker)
        bench = normalized.get(benchmark) if benchmark else None
        if company is None:
            row["warnings"].append("missing_company_price_series")
        if benchmark and bench is None:
            row["warnings"].append("missing_benchmark_price_series")

        if timing is None and allow_unverified_timing:
            event_date = _as_date(signal["call_date"])
            row["signal_date"] = event_date.isoformat()
            row["warnings"].append("legacy_unverified_timing_date_proxy_anchor")
            for horizon in HORIZONS:
                target, start_day, end_day = (_window_return(*company, event_date, horizon)
                                              if company else (None, None, None))
                if start_day and row["return_window_start"] is None:
                    row["return_window_start"] = start_day.isoformat()
                if target is None:
                    row["warnings"].append(f"insufficient_forward_price_history:{horizon}d")
                row[f"forward_return_{horizon}d"] = target
                row[f"return_window_end_{horizon}d"] = end_day.isoformat() if target is not None else None
                if benchmark:
                    b, _, _ = _window_return(*bench, event_date, horizon) if bench else (None, None, None)
                    row[f"benchmark_return_{horizon}d"] = b
                    row[f"forward_excess_return_{horizon}d"] = (target - b if target is not None
                                                                and b is not None else None)
            output.append(row)
            continue
        if timing is None or not timing.eligible or company is None:
            output.append(row)
            continue

        dates, values = company
        start_moment = timing.official_start
        row["signal_date"] = _as_new_york(start_moment).date().isoformat()
        reaction_end = first_close_after(dates, start_moment)
        anchor = reaction_end - 1
        entry = first_close_after(dates, timing.signal_available_at)
        if entry < reaction_end:  # cannot happen when signal availability follows the start
            raise ValueError(f"{row['call_id']}: entry close precedes the call")
        if anchor >= 0:
            row["anchor_close_date"] = dates[anchor].isoformat()
        reaction = _between(dates, values, anchor, reaction_end)
        if reaction is not None:
            row["announcement_reaction_end_date"] = dates[reaction_end].isoformat()
            row["announcement_reaction_return"] = reaction
            if (dates[reaction_end] - dates[anchor]).days > 4:
                row["warnings"].append("reaction_window_spans_missing_sessions")
            if benchmark:
                b = _benchmark_between(bench, dates[anchor], dates[reaction_end])
                row["announcement_benchmark_return"] = b
                row["announcement_excess_reaction_return"] = reaction - b if b is not None else None
        if entry >= len(dates):
            row["warnings"].append("no_close_after_signal_availability_in_price_file")
            output.append(row)
            continue
        row["entry_close_date"] = row["return_window_start"] = dates[entry].isoformat()
        imported = timing.project_imported_at
        if imported is not None and imported.value is not None and imported.value > _close_moment(dates[entry]):
            row["warnings"].append("project_import_after_entry_close_live_system_would_have_missed_it")
        call_day = _as_new_york(start_moment).date()
        for horizon in ALL_HORIZONS:
            end = (entry + horizon if horizon in SHORT_HORIZONS
                   else bisect_left(dates, call_day + timedelta(days=horizon)))
            target = _between(dates, values, entry, end) if end > entry else None
            if target is None:
                row["warnings"].append(f"insufficient_forward_price_history:{horizon}d")
                continue
            row[f"forward_return_{horizon}d"] = target
            row[f"return_window_end_{horizon}d"] = dates[end].isoformat()
            if benchmark:
                b = _benchmark_between(bench, dates[entry], dates[end])
                row[f"benchmark_return_{horizon}d"] = b
                row[f"forward_excess_return_{horizon}d"] = target - b if b is not None else None
                if b is None:
                    row["warnings"].append(f"insufficient_benchmark_history:{horizon}d")
        output.append(row)
    return output
