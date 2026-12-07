"""The S&P 500 list and SEC-reported facts bundled with Prabhav's Callroom page, plus its curated reports.

The snapshot is read from ``data/reference/sp500_sec_snapshot.json`` when present, otherwise from
the JSON block inside ``callroom_sp500_validation.html`` at the repository root, so both pages use
the same dated SEC snapshot.
"""

from __future__ import annotations

import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
SNAPSHOT_JSON = PROJECT / "data/reference/sp500_sec_snapshot.json"
CALLROOM_HTML = PROJECT.parent / "callroom_sp500_validation.html"
_BLOCK = re.compile(r'<script type="application/json" id="snapshot">(.*?)</script>', re.S)
HEADLINE_METRICS = ("Revenue", "Operating income (loss)", "Net income (loss)", "Diluted EPS")


@lru_cache(maxsize=1)
def snapshot() -> dict:
    if SNAPSHOT_JSON.exists():
        return json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))
    if CALLROOM_HTML.exists():
        match = _BLOCK.search(CALLROOM_HTML.read_text(encoding="utf-8"))
        if match:
            return json.loads(match.group(1))
    return {"companies": [], "reports": [], "snapshot_at_utc": None}


def companies() -> list[dict]:
    return snapshot().get("companies") or []


def company(ticker: str) -> dict | None:
    ticker = ticker.upper()
    return next((c for c in companies() if c["ticker"].upper() == ticker), None)


def curated_report(call_id: str) -> dict | None:
    return next((r for r in snapshot().get("reports") or [] if (r.get("call") or {}).get("call_id") == call_id), None)


def _days(fact: dict) -> int | None:
    try:
        return (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    except (KeyError, TypeError, ValueError):
        return None


def comparable(fact: dict, facts: list[dict], gap_days: int = 0) -> dict | None:
    """The same figure for an earlier period of the same length.

    ``gap_days`` 0 = the quarter right before (it must end within 10 days of this one's start; a
    missing quarter gives no comparison rather than an older one). 365 = the same quarter a year
    earlier (ending 355 to 375 days before)."""
    length = _days(fact)
    if length is None:
        return None
    end = date.fromisoformat(fact["end"])
    start = date.fromisoformat(fact["start"])
    found = []
    for other in facts:
        if other["tag"] != fact["tag"] or other.get("unit") != fact.get("unit") or other is fact:
            continue
        other_length = _days(other)
        if other_length is None or abs(other_length - length) > 7:
            continue
        other_end = date.fromisoformat(other["end"])
        if gap_days == 0 and 0 <= (start - other_end).days <= 10:
            found.append(other)
        elif gap_days and abs((end - other_end).days - gap_days) <= 10:
            found.append(other)
    return max(found, key=lambda f: f["end"]) if found else None


def _change(fact: dict, prior: dict | None) -> float | None:
    if not prior or not prior.get("value"):
        return None
    return (fact["value"] - prior["value"]) / abs(prior["value"])


def _assemble(facts: list[dict], source: str | None, as_of: str | None) -> dict:
    rows = []
    for fact in facts:
        quarter_before, year_before = comparable(fact, facts), comparable(fact, facts, 365)
        rows.append({"metric": fact["metric"], "value": fact["value"], "unit": fact.get("unit"), "start": fact.get("start"),
                     "end": fact["end"], "frame": fact.get("frame"), "filing": fact.get("filing"),
                     "derived": bool(fact.get("derived")),
                     "prior_value": quarter_before["value"] if quarter_before else None,
                     "prior_end": quarter_before["end"] if quarter_before else None,
                     "change": _change(fact, quarter_before),
                     "year_ago_value": year_before["value"] if year_before else None,
                     "year_ago_end": year_before["end"] if year_before else None,
                     "change_yoy": _change(fact, year_before)})
    latest_end = max((row["end"] for row in rows), default=None)
    headline = []
    for name in HEADLINE_METRICS:
        row = next((r for r in rows if r["end"] == latest_end and r["metric"] == name), None)
        if row:
            headline.append(row)
    rows.sort(key=lambda r: (r["end"], r["metric"]), reverse=True)
    return {"available": bool(rows), "snapshot_at": as_of, "latest_period_end": latest_end,
            "headline": headline, "all": rows, "source": source if rows else None}


def financials(ticker: str, live: bool = True, before: str | None = None) -> dict:
    """Headline SEC figures for the latest quarter (or the latest that ended before ``before``, a call
    date, so a call's page shows the quarter that call reported).

    SEC EDGAR's live company facts are used when they can be read (they include fourth quarters,
    which companies report only in the 10-K); otherwise the bundled S&P 500 snapshot."""
    c = company(ticker)
    facts, source, stamp = (c or {}).get("facts") or [], "SEC XBRL frames (S&P 500 snapshot bundled with Callroom)", snapshot().get("snapshot_at_utc")
    if live:
        from datetime import datetime, timezone

        from earnings_signal.brief import sec

        fresh, _ = sec.facts(ticker)
        if fresh:
            facts, source, stamp = fresh, "SEC EDGAR XBRL company facts", datetime.now(timezone.utc).isoformat()
    if before:
        facts = [f for f in facts if f["end"] < before[:10]]
    result = _assemble(facts, source, stamp)
    if before and result["latest_period_end"]:
        # Calls come within about two months of a quarter's end; an older latest quarter means the one
        # this call reported isn't in the data yet.
        result["stale"] = (date.fromisoformat(before[:10]) - date.fromisoformat(result["latest_period_end"])).days > 75
    return result
