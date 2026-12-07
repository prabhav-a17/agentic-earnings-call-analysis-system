"""SEC-reported facts for any listed company, read live from SEC EDGAR and cached for a day.

* quarterly figures (revenue, operating income, net income, diluted EPS) from the XBRL company
  facts, including the fourth quarter, which companies report only inside the annual 10-K
  (fourth quarter = the year minus the first nine months);
* which fiscal quarter each 10-Q / 10-K covers (``reported_periods``), so a call is labeled with
  the quarter it reported and the months that quarter spans;
* when the earnings release went out (the 8-K with Item 2.02), so the stock's move is measured
  from the last close before the news.

Results are cached in ``data/processed/sec/``. The SEC asks automated clients to identify
themselves: set ``SEC_USER_AGENT`` to "Your Name your@email" before running.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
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


def _filing_url(cik, accession: str) -> str | None:
    accession = str(accession or "")
    return (f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.htm"
            if cik and accession else None)


def quarterly_facts(companyfacts: dict) -> list[dict]:
    """One fact per reported quarter for each headline concept.

    Quarter-length facts come straight from 10-Qs and 10-Ks. A fourth quarter is usually only inside
    the annual 10-K, so for amounts (not per-share figures) it is the full year minus the nine
    months to the end of the third quarter, marked ``derived``."""
    gaap = ((companyfacts or {}).get("facts") or {}).get("us-gaap") or {}
    cik = companyfacts.get("cik")
    out = []
    for metric, tags, unit in CONCEPTS:
        # Companies switch tags over the years (Revenues -> RevenueFromContract...): pool them, and for
        # each period keep the most recently filed value.
        by_length: dict[tuple[str, str], dict] = {}
        for tag in tags:
            for row in ((gaap.get(tag) or {}).get("units") or {}).get(unit) or []:
                if row.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in row:
                    continue
                key = (row["start"], row["end"])
                if key not in by_length or row.get("filed", "") > by_length[key].get("filed", ""):
                    by_length[key] = {**row, "tag": tag}
        quarters = {k: r for k, r in by_length.items() if 80 <= (_days(r) or 0) <= 100}
        for row in quarters.values():
            out.append({"tag": metric, "metric": metric, "value": row["val"], "unit": unit.replace("/", "-per-"),
                        "start": row["start"], "end": row["end"], "frame": row.get("frame"),
                        "filing": _filing_url(cik, row.get("accn"))})
        if unit == "USD":
            years = [r for r in by_length.values() if 350 <= (_days(r) or 0) <= 380]
            nines = {r["start"]: r for r in by_length.values() if 260 <= (_days(r) or 0) <= 285}
            have = {r["end"] for r in quarters.values()}
            for year in years:
                nine = nines.get(year["start"])
                if not nine or year["end"] in have:
                    continue
                start = (date.fromisoformat(nine["end"]) + timedelta(days=1)).isoformat()
                out.append({"tag": metric, "metric": metric, "value": year["val"] - nine["val"], "unit": "USD",
                            "start": start, "end": year["end"], "frame": None, "derived": True,
                            "filing": _filing_url(cik, year.get("accn"))})
    return out


def reported_periods(companyfacts: dict) -> list[dict]:
    """The fiscal period each 10-Q / 10-K reports: {end, fy, fp, form, filed}, oldest first."""
    gaap = ((companyfacts or {}).get("facts") or {}).get("us-gaap") or {}
    filings: dict[str, dict] = {}
    for _, tags, unit in CONCEPTS:
        for tag in tags:
            for row in ((gaap.get(tag) or {}).get("units") or {}).get(unit) or []:
                if row.get("form") not in ("10-Q", "10-K") or not row.get("fy") or not row.get("fp"):
                    continue
                seen = filings.setdefault(row["accn"], {"end": row["end"], "fy": row["fy"], "fp": row["fp"],
                                                         "form": row["form"], "filed": row.get("filed")})
                if row["end"] > seen["end"]:
                    seen["end"] = row["end"]  # a filing's own period is the latest one it reports
    by_end: dict[str, dict] = {}
    for period in filings.values():
        if period["end"] not in by_end or (period.get("filed") or "") < (by_end[period["end"]].get("filed") or ""):
            by_end[period["end"]] = period
    return sorted(by_end.values(), key=lambda p: p["end"])


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def quarter_months(end: str) -> str:
    """The three calendar months a quarter ending on ``end`` spans ("Jul–Sep 2026", "Nov 2025–Jan 2026").

    Fiscal quarters of 52/53-week years end a few days into a month (Feb 1): those count as the
    month before."""
    day = date.fromisoformat(end)
    last = (day.year, day.month) if day.day > 7 else ((day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12))
    first = (last[0], last[1] - 2) if last[1] > 2 else (last[0] - 1, last[1] + 10)
    if first[0] == last[0]:
        return f"{_MONTHS[first[1] - 1]}\u2013{_MONTHS[last[1] - 1]} {last[0]}"
    return f"{_MONTHS[first[1] - 1]} {first[0]}\u2013{_MONTHS[last[1] - 1]} {last[0]}"


RECENT_DAYS = 100  # a call reports a quarter that ended at most about three months before it


def _next_quarter(period: dict) -> tuple[int, int]:
    quarter = 4 if period["fp"] == "FY" else int(str(period["fp"]).lstrip("Q") or 0)
    return (int(period["fy"]) + 1, 1) if quarter == 4 else (int(period["fy"]), quarter + 1)


def period_for_call(periods: list[dict], call_date: str | None) -> dict | None:
    """The quarter a call reported: the latest 10-Q / 10-K period that ended in the 100 days before it.

    A company often files the quarter's 10-Q days or weeks after the call, and SEC's data can lag
    further. When no filed period ended in those 100 days but one ended in the 100 days before that,
    the call reported the quarter after it (``inferred``): taking that earlier filing's quarter
    instead would label the call one quarter too early."""
    if not call_date or not periods:
        return None
    day = date.fromisoformat(call_date[:10])
    age = lambda p: (day - date.fromisoformat(p["end"])).days  # noqa: E731
    found = [p for p in periods if 0 < age(p) <= RECENT_DAYS]
    if found:
        period, inferred = found[-1], False
        quarter = 4 if period["fp"] == "FY" else int(str(period["fp"]).lstrip("Q") or 0)
        fy, end = int(period["fy"]), period["end"]
    else:
        before = [p for p in periods if RECENT_DAYS < age(p) <= 2 * RECENT_DAYS]
        if not before:
            return None
        period, inferred = before[-1], True
        fy, quarter = _next_quarter(period)
        end = (date.fromisoformat(period["end"]) + timedelta(days=91)).isoformat()  # about 13 weeks on
    if not 1 <= quarter <= 4:
        return None
    return {"fiscal_quarter": f"FY{fy}Q{quarter}", "label": f"Q{quarter} FY{fy}", "months": quarter_months(end),
            "end": end, "form": period["form"], "inferred": inferred}


def company_facts(ticker: str, cache_dir: Path | None = None) -> tuple[dict | None, dict | None]:
    """(raw XBRL company facts, company info), or (None, None) when SEC EDGAR is unreachable."""
    folder = cache_dir or CACHE_DIR
    info = lookup(ticker, folder)
    if not info:
        return None, None
    data = _cached(f"CIK{info['cik']:010d}.json", f"https://data.sec.gov/api/xbrl/companyfacts/CIK{info['cik']:010d}.json", folder)
    return data, info


def facts(ticker: str, cache_dir: Path | None = None) -> tuple[list[dict], dict | None]:
    """(quarterly facts, company info) for a ticker, or ([], None) when SEC EDGAR is unreachable."""
    data, info = company_facts(ticker, cache_dir)
    return (quarterly_facts(data) if data else []), info


def call_period(ticker: str, call_date: str | None, cache_dir: Path | None = None) -> dict | None:
    data, _ = company_facts(ticker, cache_dir)
    return period_for_call(reported_periods(data), call_date) if data else None


def to_eastern(utc: datetime) -> datetime:
    """A UTC time as US Eastern wall-clock time (naive)."""
    try:
        from zoneinfo import ZoneInfo

        return utc.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("America/New_York")).replace(tzinfo=None)
    except Exception:  # noqa: BLE001 - no time zone data on this computer: the US daylight-saving rule
        year = utc.year
        march = date(year, 3, 8 + (6 - date(year, 3, 8).weekday()) % 7)  # second Sunday of March
        november = date(year, 11, 1 + (6 - date(year, 11, 1).weekday()) % 7)  # first Sunday of November
        summer = datetime(year, march.month, march.day, 7) <= utc < datetime(year, november.month, november.day, 6)
        return utc - timedelta(hours=4 if summer else 5)


def release_time(ticker: str, call_date: str | None, cache_dir: Path | None = None) -> datetime | None:
    """When the earnings release was filed with the SEC (8-K, Item 2.02) on the call date or the day
    before, in US Eastern time.

    EDGAR's acceptance times are UTC: Microsoft's releases, sent just after the 4 PM close, are stamped
    20:04Z in July and 21:04Z in January."""
    if not call_date:
        return None
    folder = cache_dir or CACHE_DIR
    info = lookup(ticker, folder)
    if not info:
        return None
    data = _cached(f"submissions_CIK{info['cik']:010d}.json", f"https://data.sec.gov/submissions/CIK{info['cik']:010d}.json", folder)
    recent = ((data or {}).get("filings") or {}).get("recent") or {}
    day = date.fromisoformat(call_date[:10])
    found = []
    for form, items, accepted in zip(recent.get("form") or [], recent.get("items") or [], recent.get("acceptanceDateTime") or []):
        if form not in ("8-K", "8-K/A") or "2.02" not in str(items or ""):
            continue
        try:
            when = to_eastern(datetime.fromisoformat(str(accepted).replace("Z", "").split(".")[0]))
        except ValueError:
            continue
        if 0 <= (day - when.date()).days <= 1:
            found.append(when)
    return max(found) if found else None
