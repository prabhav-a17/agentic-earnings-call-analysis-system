"""Convert WRDS daily exports into the ``ticker,date,adjusted_close`` file the builders read.

Supported exports (column names are matched case-insensitively):

* CRSP Daily Stock File, current format (CIZ / "v2"): ``DlyCalDt``, ``DlyRet``,
  ``DlyPrc``, optional ``DlyCumFacPr``, plus ``Ticker`` and ``PERMNO``.
* CRSP Daily Stock File, legacy format: ``date``, ``RET``, ``PRC``, optional ``CFACPR``,
  plus ``TICKER`` and ``PERMNO``.
* Compustat North America Security Daily (``secd``): ``datadate``, ``prccd``,
  ``ajexdi``, ``trfd``, ``tic``.

For CRSP the output is a total-return index built from daily returns (dividends and
splits included), started at the first adjusted price. Ratios of the index equal
holding-period returns, which is all the return builders use. For Compustat it is
``prccd / ajexdi * trfd``. Nothing is interpolated: a missing return stops the
conversion instead of being guessed.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from math import isfinite
from pathlib import Path

FORMATS = {
    "crsp_ciz": {"date": "dlycaldt", "ret": "dlyret", "price": "dlyprc", "factor": "dlycumfacpr",
                 "ticker": "ticker", "id": "permno",
                 "dataset": "CRSP Daily Stock File (CIZ format) via WRDS"},
    "crsp_legacy": {"date": "date", "ret": "ret", "price": "prc", "factor": "cfacpr",
                    "ticker": "ticker", "id": "permno",
                    "dataset": "CRSP Daily Stock File (legacy format) via WRDS"},
    "compustat_secd": {"date": "datadate", "price": "prccd", "factor": "ajexdi", "trf": "trfd",
                       "ticker": "tic", "id": "iid",
                       "dataset": "Compustat North America Security Daily (secd) via WRDS"},
}


def _parse_date(value: str) -> date:
    text = value.strip()
    for pattern in ("%Y-%m-%d", "%Y%m%d", "%m/%d/%Y", "%d%b%Y"):
        try:
            return datetime.strptime(text, pattern).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognized date {value!r}; export dates as YYYY-MM-DD")


def _number(value: str | None) -> float | None:
    if value is None or not str(value).strip():
        return None
    try:
        number = float(value)
    except ValueError:
        return None  # CRSP uses letter codes such as 'C' or 'B' for missing returns
    return number if isfinite(number) else None


def detect_format(columns: list[str]) -> str:
    lower = {column.strip().lower() for column in columns}
    if {"dlycaldt", "dlyret"} <= lower:
        return "crsp_ciz"
    if {"date", "ret", "prc"} <= lower:
        return "crsp_legacy"
    if {"datadate", "prccd", "ajexdi"} <= lower:
        return "compustat_secd"
    raise ValueError("unrecognized WRDS export; expected CRSP daily (DlyCalDt, DlyRet, DlyPrc), "
                     "legacy CRSP (date, RET, PRC) or Compustat secd (datadate, prccd, ajexdi, trfd) columns. "
                     f"Found: {', '.join(columns)}")


def convert_wrds_export(path: str | Path, tickers: set[str] | None = None) -> dict:
    """Return {"format", "dataset", "rows": [(ticker, date, adjusted_close)], "report"}."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        kind = detect_format(columns)
        spec = FORMATS[kind]
        lookup = {column.strip().lower(): column for column in columns}
        if spec["ticker"] not in lookup:
            raise ValueError(f"the export needs a ticker column ({spec['ticker']}); add it to the WRDS query")
        series: dict[str, list[dict]] = {}
        identifiers: dict[str, set[str]] = {}
        for line, row in enumerate(reader, start=2):
            ticker = (row.get(lookup[spec["ticker"]]) or "").strip().upper()
            if not ticker or (tickers and ticker not in tickers):
                continue
            item = {"date": _parse_date(row[lookup[spec["date"]]]), "line": line}
            for field in ("ret", "price", "factor", "trf"):
                if field in spec and spec[field] in lookup:
                    item[field] = _number(row.get(lookup[spec[field]]))
            series.setdefault(ticker, []).append(item)
            if spec["id"] in lookup:
                identifiers.setdefault(ticker, set()).add((row.get(lookup[spec["id"]]) or "").strip())
    if not series:
        raise ValueError("no rows for the requested tickers")
    ambiguous = {t: sorted(ids) for t, ids in identifiers.items() if len(ids - {""}) > 1}
    if ambiguous and kind != "compustat_secd":
        raise ValueError(f"a ticker maps to more than one security in this export: {ambiguous}; "
                         "query by PERMNO instead of ticker")
    output, report = [], {"format": kind, "tickers": {}}
    for ticker, items in sorted(series.items()):
        items.sort(key=lambda item: item["date"])
        days = [item["date"] for item in items]
        if len(set(days)) != len(days):
            raise ValueError(f"duplicate dates for {ticker}")
        values = []
        if kind == "compustat_secd":
            for item in items:
                price, factor, trf = item.get("price"), item.get("factor"), item.get("trf")
                if price is None or price <= 0 or not factor or factor <= 0:
                    raise ValueError(f"{ticker} {item['date']}: missing or invalid prccd/ajexdi (line {item['line']})")
                values.append(price / factor * (trf if trf and trf > 0 else 1.0))
        else:
            first = items[0]
            start = (abs(first["price"]) / first["factor"]
                     if first.get("price") and first.get("factor") and first["factor"] > 0 else
                     abs(first["price"]) if first.get("price") else 100.0)
            values.append(start)
            for item in items[1:]:
                if item.get("ret") is None:
                    raise ValueError(f"{ticker} {item['date']}: missing daily return (line {item['line']}); "
                                     "the series cannot be compounded across a gap")
                values.append(values[-1] * (1.0 + item["ret"]))
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError(f"{ticker}: non-positive adjusted value after conversion")
        output.extend((ticker, day, value) for day, value in zip(days, values))
        report["tickers"][ticker] = {"first_date": days[0].isoformat(), "last_date": days[-1].isoformat(),
                                     "sessions": len(days),
                                     "security_ids": sorted(identifiers.get(ticker, set()) - {""})}
    by_ticker = {ticker: {day for t, day, _ in output if t == ticker} for ticker in series}
    if len(by_ticker) > 1:
        overlap_start = max(min(days) for days in by_ticker.values())
        overlap_end = min(max(days) for days in by_ticker.values())
        union = {day for days in by_ticker.values() for day in days if overlap_start <= day <= overlap_end}
        report["dates_missing_within_overlap"] = {
            ticker: sorted(day.isoformat() for day in union - days) for ticker, days in by_ticker.items()
            if union - days}
    return {"format": kind, "dataset": FORMATS[kind]["dataset"], "rows": output, "report": report}


def write_prices(rows: list[tuple[str, date, float]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ticker", "date", "adjusted_close"])
        for ticker, day, value in sorted(rows, key=lambda row: (row[0], row[1])):
            writer.writerow([ticker, day.isoformat(), f"{value:.10g}"])


def load_eps_surprises(path: str | Path) -> list[dict]:
    """Read earnings surprises: either a simple ``ticker,announcement_date,eps_surprise`` file
    or an I/B/E/S surprise-history export (``OFTIC``/``TICKER``, ``ANNDATS``, ``ACTUAL``,
    ``SURPMEAN``), where the surprise is (actual - mean estimate) / |mean estimate|."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        lookup = {column.strip().lower(): column for column in (reader.fieldnames or [])}
        rows = []
        for row in reader:
            if {"ticker", "announcement_date", "eps_surprise"} <= set(lookup):
                value = _number(row[lookup["eps_surprise"]])
                ticker, day = row[lookup["ticker"]], row[lookup["announcement_date"]]
            elif {"anndats", "actual", "surpmean"} <= set(lookup):
                if "measure" in lookup and row[lookup["measure"]].strip().upper() not in {"", "EPS"}:
                    continue
                if "fiscalp" in lookup and row[lookup["fiscalp"]].strip().upper() not in {"", "QTR"}:
                    continue
                actual, mean = _number(row[lookup["actual"]]), _number(row[lookup["surpmean"]])
                value = (actual - mean) / abs(mean) if actual is not None and mean else None
                ticker = row[lookup["oftic"]] if "oftic" in lookup else row[lookup["ticker"]]
                day = row[lookup["anndats"]]
            else:
                raise ValueError("surprise file needs ticker,announcement_date,eps_surprise or "
                                 "I/B/E/S columns OFTIC/TICKER, ANNDATS, ACTUAL, SURPMEAN")
            if value is not None:
                rows.append({"ticker": ticker.strip().upper(), "announcement_date": _parse_date(day),
                             "eps_surprise": value})
    return rows


def match_surprise(surprises: list[dict], ticker: str, event_date: date, window_days: int = 3) -> float | None:
    """The surprise announced closest to the call, within a few calendar days."""
    candidates = [(abs((row["announcement_date"] - event_date).days), row["eps_surprise"])
                  for row in surprises if row["ticker"] == ticker.upper()]
    candidates = [item for item in candidates if item[0] <= window_days]
    return min(candidates)[1] if candidates else None
