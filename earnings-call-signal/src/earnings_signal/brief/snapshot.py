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


def comparable(fact: dict, facts: list[dict]) -> dict | None:
    """The nearest earlier fact with the same concept, unit and period length (as the Callroom page does)."""
    length = _days(fact)
    prior = [f for f in facts if f["tag"] == fact["tag"] and f.get("unit") == fact.get("unit") and f["end"] < fact["end"]
             and length is not None and _days(f) is not None and abs(_days(f) - length) <= 7]
    return max(prior, key=lambda f: f["end"]) if prior else None


def financials(ticker: str) -> dict:
    c = company(ticker)
    facts = (c or {}).get("facts") or []
    rows = []
    for fact in facts:
        prior = comparable(fact, facts)
        change = None
        if prior and prior.get("value"):
            change = (fact["value"] - prior["value"]) / abs(prior["value"])
        rows.append({"metric": fact["metric"], "value": fact["value"], "unit": fact.get("unit"), "start": fact.get("start"),
                     "end": fact["end"], "frame": fact.get("frame"), "filing": fact.get("filing"),
                     "prior_value": prior["value"] if prior else None, "prior_end": prior["end"] if prior else None,
                     "change": change})
    latest_end = max((row["end"] for row in rows), default=None)
    headline = []
    for name in HEADLINE_METRICS:
        row = next((r for r in rows if r["end"] == latest_end and r["metric"] == name), None)
        if row:
            headline.append(row)
    rows.sort(key=lambda r: (r["end"], r["metric"]), reverse=True)
    return {"available": bool(rows), "snapshot_at": snapshot().get("snapshot_at_utc"), "latest_period_end": latest_end,
            "headline": headline, "all": rows,
            "source": "SEC XBRL frames (S&P 500 snapshot bundled with Callroom)" if rows else None}
