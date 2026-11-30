# NVIDIA call dates and market outcomes

Extract this package at the Git repository root. The files go inside the existing `earnings-call-signal/` directory.

## Review the call inventory

The audit covers all 30 feed entries representing 29 fiscal quarters. Each row has an official NVIDIA source and the scheduled call time in Eastern time. Twenty event dates match the imported date proxy, seven have a next-day UTC date proxy, two entries represent the same FY2024 Q2 event, and the FY2020 Q2 entry is excluded because its audio is a different event.

The audit records the UTC collection time of the public RSS snapshot separately from RSS publication time and the team's audio import time. The FY2027 Q3 audio import time is recorded in `configs/nvda_local_manifest.json`. For the other rows, query your own SQLite database and match on both call ID and audio source URL. In the previously shared repo schema:

```sql
SELECT call_id, source_url, collected_at, provider_name, content_hash
FROM data_sources
WHERE file_type LIKE 'audio/%'
ORDER BY call_id, collected_at;
```

Copy the timestamp only for the specific file used by the pipeline. Confirm the database's stored timezone before normalizing it to UTC. Where the database export has no matching record, leave the original collection time unknown. Compare the recording's audible quarter or opening with the official record, ensure the stored call date agrees in Eastern time, and keep one canonical recording for a duplicate event. Reconcile any call ID changes with the annotation and signal tables before enabling historical evaluation for corrected rows.

The timestamp of the call and the availability of a usable prediction are separate. Keep the repo's as-of checks in the evaluation path.

## Prepare the prices

Export one NVDA row per trading session from a source authorized for your team's use. Use one continuous series of split- and dividend-adjusted closes if the provider supports it. Rename the columns to:

```csv
date,ticker,adjusted_close
```

Use ISO dates (YYYY-MM-DD), and check coverage against the trading calendar. Export from at least February 13, 2020 for all currently eligible dates, or November 19, 2025 for the five-call pilot, and extend through the longest available forward window. Keep the raw and normalized exports and completed source notes in approved storage. The reference CSV and blank source template can go in Git.

Copy `data/reference/market_data_source.template.json` to `market_data_source.json` in your approved working location. Fill in the vendor, dataset, source link, adjustment definition, authorization and sharing notes, license reference, and actual export timestamp in UTC. Completing this record documents your authorization decision.

## Generate the outcomes

From `earnings-call-signal/`:

```bash
python scripts/prepare_nvda_research_returns.py \
  --prices /path/to/nvda_daily_adjusted.csv \
  --source /path/to/market_data_source.json \
  --horizon-unit calendar
```

Use the horizon convention agreed by your team or implemented in the current branch. The calendar convention uses the last close on or before the target date, and requires the export to extend through the target date before treating it as mature. The trading convention counts the next observed session as day one, so the export must have complete session coverage. Both use the event-day close as the anchor for these after-close calls and calculate decimal returns as end adjusted close divided by start adjusted close minus one. Missing event closes and immature windows yield blank outcomes. The outcome captures the stock move after the earnings event, which includes both the earnings release and the call.

The script writes `data/outputs/nvda_market/nvda_forward_returns_by_call.csv` and `market_data_provenance.json`. The former has one row per verified call and the start and end dates used. The latter records file hashes, price coverage, and counts by horizon and review status. Spot-check at least one price pair and its resulting return before evaluation.

If your branch uses the older `validate_signals.py --returns-csv` interface, add `--signal-map /path/to/eligible_signals.csv` with `call_id,signal_id` from the current evaluation database. This additionally writes `nvda_returns_for_validation.csv` in the older interface's format. That evaluator obtains the composite scores from SQLite. Current branches may have a different return-label builder or schema, so compare its CLI and date conventions before connecting the outputs. These outcomes are for offline market evaluation. Human ratings supply the vocal-uncertainty labels.

## Verify installation and optionally check SQLite

From `earnings-call-signal/`:

```bash
python scripts/check_nvda_call_audit.py
python scripts/check_nvda_call_audit.py --db data/processed/earnings_signal.db
```

The database command opens your populated database read-only. It compares the five database event timestamps with the official event times and reports each matched audio import timestamp. The target audio is matched by the project manifest's hash. Other pilot audio is matched by source URL and the database's stored hash is printed for reconciliation. Source URL matching does not independently authenticate the recorded speech. The checker interprets naive SQLite timestamps as UTC, consistent with the supplied repo's import path. An import after the event is reported separately from input integrity and should be handled by the historical as-of policy.
