"""Daily closing prices for any ticker, to show how the stock moved around a call (descriptive only).

Prices come from Yahoo Finance's public daily chart data, with Stooq's daily CSV as a fallback, and
are cached in ``data/processed/prices/<TICKER>.json`` for a day. The window starts at the last
close before the earnings news went out and ends at the first close after it. When the time the
company filed its earnings release with the SEC is known (8-K, Item 2.02), that time decides it: a
release after the 4 PM close is measured from that day's close to the next day's; one before the
open or during the session, from the day before's close to that day's. Without it, the window runs
from the last close before the call date to the first close after it, which contains the reaction
whenever the call was. The S&P 500 ETF (SPY) over the same window gives the market's move.
"""

from __future__ import annotations

import csv
from datetime import date, datetime, time as clock, timedelta, timezone
import io
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data/processed/prices"
BENCHMARK = "SPY"
MAX_AGE_SECONDS = 20 * 3600
RETRY_SECONDS = 15 * 60
USER_AGENT = "Mozilla/5.0 (earnings-call-signal research tool)"
WINDOW_NOTE = ("From the last close before the call date to the first close after it. The exact call time "
               "is not known, so this two-close window always contains the reaction. Descriptive only.")


def _get(url: str, timeout: float = 8.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https hosts
        return response.read()


def _yahoo(ticker: str) -> list[tuple[str, float]]:
    symbol = ticker.upper().replace(".", "-")
    end = int(time.time()) + 86400
    start = end - 6 * 365 * 86400
    raw = json.loads(_get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start}&period2={end}"
                          "&interval=1d&events=history"))
    result = (raw.get("chart") or {}).get("result") or []
    if not result:
        return []
    stamps = result[0].get("timestamp") or []
    closes = ((result[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
    offset = (result[0].get("meta") or {}).get("gmtoffset") or 0
    rows = []
    for stamp, close in zip(stamps, closes):
        if close is not None:
            day = datetime.fromtimestamp(stamp + offset, tz=timezone.utc).date().isoformat()
            rows.append((day, float(close)))
    return rows


def _stooq(ticker: str) -> list[tuple[str, float]]:
    symbol = ticker.lower().replace(".", "-") + ".us"
    text = _get(f"https://stooq.com/q/d/l/?s={symbol}&i=d").decode("utf-8", "replace")
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        try:
            rows.append((row["Date"], float(row["Close"])))
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def closes(ticker: str, fetchers=None, cache_dir: Path | None = None) -> tuple[list[tuple[str, float]], str | None]:
    """([(date, close)], source) from the cache or the first source that answers."""
    folder = cache_dir or CACHE_DIR
    path = folder / f"{ticker.upper()}.json"
    if path.exists() and time.time() - path.stat().st_mtime < MAX_AGE_SECONDS:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [tuple(r) for r in data["closes"]], data["source"]
        except (OSError, ValueError, KeyError):
            pass
    failed = folder / f"{ticker.upper()}.unreachable"
    if fetchers is None and failed.exists() and time.time() - failed.stat().st_mtime < RETRY_SECONDS:
        fetchers = ()  # tried recently and could not reach a price source: don't stall the page again
    for name, fetch in (("Yahoo Finance daily closes", _yahoo), ("Stooq daily closes", _stooq)) if fetchers is None else fetchers:
        try:
            rows = sorted(fetch(ticker))
        except Exception:  # noqa: BLE001 - try the next source
            rows = []
        if len(rows) >= 2:
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"source": name, "closes": rows}), encoding="utf-8")
            return rows, name
    if fetchers is None or fetchers:
        folder.mkdir(parents=True, exist_ok=True)
        failed.write_text("", encoding="utf-8")
    if path.exists():  # stale cache beats nothing
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return [tuple(r) for r in data["closes"]], data["source"]
        except (OSError, ValueError, KeyError):
            pass
    return [], None


def _window(rows: list[tuple[str, float]], call_date: str, released: datetime | None = None):
    if released is not None:
        day = released.date().isoformat()
        if released.time() >= clock(16, 0):  # after the close: that day's close, then the next
            before = [r for r in rows if r[0] <= day]
            after = [r for r in rows if r[0] > day]
        else:  # before the open or during the session: the day before's close, then that day's
            before = [r for r in rows if r[0] < day]
            after = [r for r in rows if r[0] >= day]
    else:
        before = [r for r in rows if r[0] < call_date]
        after = [r for r in rows if r[0] > call_date]
    if not before or not after:
        return None
    anchor, end = before[-1], after[0]
    if (date.fromisoformat(end[0]) - date.fromisoformat(anchor[0])) > timedelta(days=7):
        return None  # a gap in the data, not a normal trading window
    return anchor, end


def _release_note(released: datetime) -> str:
    stamp = f"{released.strftime('%b')} {released.day}, {released.year}, {released.strftime('%I:%M %p').lstrip('0')} ET"
    side = "after the close" if released.time() >= clock(16, 0) else ("before the open" if released.time() < clock(9, 30) else "during trading")
    return (f"From the last close before the earnings release to the first close after it. The release was filed with "
            f"the SEC on {stamp}, {side}. Descriptive only.")


def reaction(ticker: str, call_date: str | None, fetchers=None, cache_dir: Path | None = None,
             released: datetime | None = None) -> dict:
    """The stock's and the market's move across the earnings news (MarketContext fields)."""
    empty = {"available": False, "ticker": ticker.upper(), "benchmark": None, "anchor_close_date": None,
             "reaction_end_date": None, "reaction_return": None, "benchmark_return": None, "excess_return": None,
             "note": "No daily prices could be fetched for this call.", "source": None}
    if not call_date:
        return empty
    rows, source = closes(ticker, fetchers, cache_dir)
    window = _window(rows, call_date[:10], released)
    if not window:
        if rows and rows[-1][0] <= call_date[:10]:
            empty["note"] = "The first close after this call is not in the price data yet."
        return empty
    (start_day, start_close), (end_day, end_close) = window
    stock = end_close / start_close - 1.0
    bench_rows, _ = closes(BENCHMARK, fetchers, cache_dir)
    bench = None
    if bench_rows:
        lookup = dict(bench_rows)
        if start_day in lookup and end_day in lookup:
            bench = lookup[end_day] / lookup[start_day] - 1.0
    return {"available": True, "ticker": ticker.upper(), "benchmark": BENCHMARK if bench is not None else None,
            "anchor_close_date": start_day, "reaction_end_date": end_day, "reaction_return": stock,
            "benchmark_return": bench, "excess_return": stock - bench if bench is not None else None,
            "note": _release_note(released) if released else WINDOW_NOTE, "source": source,
            "released_at": released.isoformat() if released else None}
