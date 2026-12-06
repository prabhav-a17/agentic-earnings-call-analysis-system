"""SEC-reported quarterly figures for any listed company, read live from SEC EDGAR's XBRL API.

Used for companies outside the bundled S&P 500 snapshot, and to pick up a newer quarter than the
snapshot has. Results are cached in ``data/processed/sec/`` for a day. The SEC asks automated
clients to identify themselves: set ``SEC_USER_AGENT`` to "Your Name your@email" before running.
"""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data/processed/sec"
MAX_AGE_SECONDS = 20 * 3600
RETRY_SECONDS = 15 * 60
CONCEPTS = (  # (metric shown, us-gaap tags tried in order, unit)
    ("Revenue", ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"), "USD"),
    ("Operating income (loss)", ("OperatingIncomeLoss",), "USD"),
    ("Net income (loss)", ("NetIncomeLoss",), "USD"),
    ("Diluted EPS", ("EarningsPerShareDiluted",), "USD/shares"),
)


def _agent() -> str:
    return os.environ.get("SEC_USER_AGENT") or "earnings-call-signal research tool (set SEC_USER_AGENT)"


def _get_json(url: str, timeout: float = 10.0) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": _agent(), "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed sec.gov hosts
        return json.loads(response.read())


def _cached(name: str, url: str, cache_dir: Path) -> dict | None:
    path = cache_dir / name
    if path.exists() and time.time() - path.stat().st_mtime < MAX_AGE_SECONDS:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    failed = cache_dir / (name + ".unreachable")
    if failed.exists() and time.time() - failed.stat().st_mtime < RETRY_SECONDS:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    try:
        data = _get_json(url)
    except Exception:  # noqa: BLE001 - offline or blocked: fall back to whatever is cached
        cache_dir.mkdir(parents=True, exist_ok=True)
        failed.write_text("", encoding="utf-8")
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def ticker_table(cache_dir: Path | None = None) -> dict | None:
    """The SEC's ticker list, or None when it cannot be reached and nothing is cached."""
    return _cached("company_tickers.json", "https://www.sec.gov/files/company_tickers.json", cache_dir or CACHE_DIR)


def lookup(ticker: str, cache_dir: Path | None = None) -> dict | None:
    """{"cik", "name", "ticker"} for a ticker listed with the SEC, or None."""
    folder = cache_dir or CACHE_DIR
    table = ticker_table(folder)
    wanted = ticker.upper().replace("-", ".")
    for row in (table or {}).values():
        if str(row.get("ticker", "")).upper().replace("-", ".") == wanted:
            return {"cik": int(row["cik_str"]), "name": row.get("title"), "ticker": ticker.upper()}
    return None


def _days(fact: dict) -> int | None:
    try:
        return (date.fromisoformat(fact["end"]) - date.fromisoformat(fact["start"])).days
    except (KeyError, TypeError, ValueError):
        return None


def quarterly_facts(companyfacts: dict) -> list[dict]:
    """Quarter-length facts (one per reported quarter) for the headline concepts."""
    gaap = ((companyfacts or {}).get("facts") or {}).get("us-gaap") or {}
    cik = companyfacts.get("cik")
    out = []
    for metric, tags, unit in CONCEPTS:
        for tag in tags:
            rows = ((gaap.get(tag) or {}).get("units") or {}).get(unit) or []
            quarters = {}
            for row in rows:
                if row.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in row:
                    continue
                length = _days(row)
                if length is None or not 80 <= length <= 100:
                    continue
                key = (row["start"], row["end"])
                if key not in quarters or row.get("filed", "") > quarters[key].get("filed", ""):
                    quarters[key] = row
            if quarters:
                for row in quarters.values():
                    accession = str(row.get("accn", ""))
                    filing = (f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm"
                              if cik and accession else None)
                    out.append({"tag": tag, "metric": metric, "value": row["val"], "unit": unit.replace("/", "-per-"),
                                "start": row["start"], "end": row["end"], "frame": row.get("frame"), "filing": filing})
                break
    return out


def facts(ticker: str, cache_dir: Path | None = None) -> tuple[list[dict], dict | None]:
    """(quarterly facts, company info) for a ticker, or ([], None) when SEC EDGAR is unreachable."""
    folder = cache_dir or CACHE_DIR
    info = lookup(ticker, folder)
    if not info:
        return [], None
    data = _cached(f"CIK{info['cik']:010d}.json", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{info['cik']:010d}.json", folder)
    return (quarterly_facts(data) if data else []), info
