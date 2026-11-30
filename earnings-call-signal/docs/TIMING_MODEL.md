# Timing model: when could a signal first have existed?

Code: `src/earnings_signal/validation/timing.py` (rule), `timing_db.py` (database evidence), `returns.py` (windows).

## Four timestamps, kept separate

| # | Timestamp | Where it comes from | Used for |
|---|---|---|---|
| 1 | Official call start / end | start: company announcement (`call_metadata_review.csv`); end: start + measured recording duration | availability |
| 2 | Publisher-reported publication | podcast feed pubDate (review file, `audio_files.quality_metrics.rss_published_at`), with source and precision | availability evidence, not proof of first publication |
| 3 | Project download/import | `data_sources.collected_at` | ingestion delay only; never availability |
| 4 | Signal-ready | `signals.created_at` | recorded; historical backfills ran long after the calls, so it is not used to decide eligibility |

Each publisher timestamp is classified as `timestamp`, `date_only` (midnight), `naive_timezone`, `missing` or
`unparseable`. Only `timestamp` values after the official start count.

## Availability rule (`public_after_call_end_plus_latency_v1`)

1. The content must be shown public after the call ended, by either
   - a publisher timestamp with time-of-day precision after the call start (a published replay implies the call
     ended; if it is within an hour of the start, a measured end is also required), or
   - a measured call end for a call the company announced as a public live webcast
     (`public_webcast_source_url` in the review).
   When both exist, the later time is used. Conflicting publisher timestamps (more than an hour apart): the latest
   is used, with a warning.
2. Signal available = that time + processing latency (default 6 hours; `--processing-latency-hours`).
3. Entry close = first 4 p.m. New York close strictly after signal availability. A signal available after a close
   never receives that close. All outcome windows start at the entry close.
4. Otherwise the call is `ineligible` and gets no returns, with reasons (`call_end_unknown`,
   `public_webcast_not_documented`, `public_availability_unestablished`, `official_call_time_unverified`).
   Calls the review marks as the wrong recording are `excluded`. Nothing falls back to the scheduled call time or an
   assumed call length.

Warnings in outputs: date-only, naive-timezone and pre-start publisher stamps; conflicting stamps; call end estimated
from recording duration; duplicate recordings; project import after the entry close; recorded signal-ready time
before public availability.

## Limitations

- Daily closes cannot resolve intraday timing; closes are taken as 4 p.m. New York time (early closes ignored).
- Publisher timestamps are what the publisher reports. They can be later than true first availability (conservative)
  but are not proof of it.
- A recording's duration can include hold music or be trimmed; the measured end is an estimate.
- Processing latency is a fixed assumption for historical calls; for live use, the recorded signal-ready time is the
  right input.

## Status of the NVIDIA calls (29 reviewed)

7 eligible (feed timestamps a few hours after the call), 1 excluded (wrong recording), 21 ineligible until the
team supplies recording durations (`export_call_timing_evidence.py`) and documents the public webcast for those
calls in the review file.
