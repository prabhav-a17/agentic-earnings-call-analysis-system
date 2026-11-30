# Market data from WRDS: export, convert, build returns

Returns are offline outcomes for evaluation only. Raw WRDS exports and the files built from them stay out of Git
(`data/raw/` and `data/processed/` are ignored); share them only inside the team.

## 1. Export prices from WRDS

1. Log in at https://wrds-www.wharton.upenn.edu.
2. **Get Data → CRSP →** the most recent update your account offers (Monthly, else Quarterly, else Annual)
   **→ Stock / Security Files → Daily Stock File** (the newer "v2"/CIZ version if two are listed).
   The page's date range shows the last date covered.
3. Date range: `2020-01-01` to the latest allowed.
4. Company codes: **Ticker**, `NVDA` and `SPY` on separate lines (SPY = SPDR S&P 500 ETF Trust, State Street).
5. Variables: PERMNO, Ticker, DlyCalDt, DlyPrc, DlyRet, DlyCumFacPr (older form: date, TICKER, PRC, RET, CFACPR).
6. Output: comma-delimited CSV, dates as YYYY-MM-DD. Submit, download, and note when you downloaded it.

If CRSP stops too early, Compustat → North America – Daily → Security Daily works too (tic, datadate, prccd,
ajexdi, trfd). Use one source for the whole file. Optional, for the 1-day window's surprise control:
IBES → Surprise History, ticker NVDA, variables OFTIC, ANNDATS, MEASURE, FISCALP, ACTUAL, SURPMEAN.

## 2. Convert

```bash
python scripts/prepare_wrds_prices.py --wrds-csv /path/to/export.csv \
  --exported-at "2026-11-29T21:20:00-05:00" --license-note "<team's authorization statement>" \
  [--ibes-csv /path/to/ibes.csv]
```

Writes `data/raw/prices/wrds_adjusted_prices.csv` (`ticker,date,adjusted_close`; for CRSP a total-return index
compounded from daily returns, so splits and dividends are included) and `market_data_source.json` (provider,
dataset, link, license note, collection time, file hashes). It stops on duplicate dates or missing returns, and
reports which reviewed NVIDIA calls each return window covers.

## 3. Build per-call returns (no database needed)

```bash
python scripts/build_call_returns.py --prices-csv data/raw/prices/wrds_adjusted_prices.csv \
  --source data/raw/prices/market_data_source.json
```

Writes `data/processed/call_returns.csv` and its manifest. Call times come from
`data/reference/call_metadata_review.csv` (official NVIDIA start times; independently re-checked in
`call_metadata_second_check.csv`); the wrong recording is excluded.

| Window | From | To |
|---|---|---|
| 1 day (reaction) | last close at or before the call start | next close |
| 5 days (drift) | entry close | fifth trading close after it |
| 30/60/90 days | entry close | first close on or after N calendar days after the call date |

Entry close = first 4 p.m. close after the later of call start + 90 minutes and the replay's feed publication.
Every window also has SPY's return over the same dates and the excess return.

## 4. Evaluate (on the machine with the project database)

```bash
python scripts/validate_signals.py --returns-csv data/processed/call_returns.csv
```

Call IDs are matched to each call's current signal. The evaluator uses whichever windows are present and controls
windows that start after day one for the day-one reaction (and the 1-day window for `eps_surprise` when supplied).
`build_returns_dataset.py` remains available when the database is at hand; it applies the same review and windows.
