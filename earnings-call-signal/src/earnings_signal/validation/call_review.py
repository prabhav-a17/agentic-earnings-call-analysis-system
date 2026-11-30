"""Verified earnings-call times from the reviewed call inventory.

`data/reference/call_metadata_review.csv` records, for each imported call, the
start time NVIDIA itself announced, the podcast feed's publication time, and a
review status. Return labels use these instead of the stored call date, which
for podcast imports is often the feed's publication date (a proxy that can be a
day late).

Statuses:
* ``verified``: stored date agrees with the official event date.
* ``date_mismatch``: the stored date is a later publication-date proxy; the
  official time in the review replaces it.
* ``duplicate_candidate``: two recordings of the same event; the event time is
  verified, but the team still has to keep one canonical recording.
* ``wrong_recording``: the audio is a different event and must not be used.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

USABLE_STATUSES = {"verified", "date_mismatch", "duplicate_candidate"}
EXCLUDED_STATUSES = {"wrong_recording"}
# A replay cannot exist before the call ends. Earnings calls run about an hour.
CALL_DURATION_ALLOWANCE = timedelta(minutes=90)


def _aware(value: str, field_name: str, call_id: str) -> datetime | None:
    if not value or not value.strip():
        return None
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{field_name} for {call_id} needs a time zone")
    return parsed


@dataclass(frozen=True)
class ReviewedCall:
    call_id: str
    ticker: str
    fiscal_quarter: str
    status: str
    event_at: datetime | None
    published_at: tuple[datetime, ...] = field(default_factory=tuple)
    official_source_url: str = ""

    @property
    def usable(self) -> bool:
        return self.status in USABLE_STATUSES and self.event_at is not None

    @property
    def available_at(self) -> datetime | None:
        """Earliest time a replay of the call could have been processed.

        The later of the call's end (start + allowance) and the feed's publication
        time. Several feeds publish date-only stamps such as midnight UTC on the
        call date, which fall before the call itself; those never move the time
        earlier than the end of the call.
        """
        if self.event_at is None:
            return None
        candidates = [self.event_at + CALL_DURATION_ALLOWANCE, *self.published_at]
        return max(moment.astimezone(timezone.utc) for moment in candidates)

    @property
    def warnings(self) -> list[str]:
        if self.status == "date_mismatch":
            return ["stored_call_date_was_a_publication_proxy_replaced_by_official_time"]
        if self.status == "duplicate_candidate":
            return ["duplicate_recordings_keep_one_canonical_audio"]
        if self.status in EXCLUDED_STATUSES:
            return [f"excluded_by_call_review:{self.status}"]
        return []


def load_call_review(path: str | Path) -> dict[str, ReviewedCall]:
    """One reviewed record per call ID; duplicate rows must describe the same event."""
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"call_id", "ticker", "fiscal_quarter", "status", "verified_call_at_et"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
        grouped: dict[str, list[dict]] = {}
        for row in reader:
            call_id = (row.get("call_id") or "").strip()
            if not call_id:
                raise ValueError(f"{path.name} has a row without call_id")
            grouped.setdefault(call_id, []).append(row)
    reviewed = {}
    for call_id, rows in grouped.items():
        statuses = {row["status"].strip() for row in rows}
        unknown = statuses - USABLE_STATUSES - EXCLUDED_STATUSES
        if unknown:
            raise ValueError(f"{call_id} has unknown review status {sorted(unknown)}")
        if len(rows) > 1 and statuses != {"duplicate_candidate"}:
            raise ValueError(f"{call_id} appears {len(rows)} times but is not marked duplicate_candidate")
        events = {_aware(row["verified_call_at_et"], "verified_call_at_et", call_id) for row in rows}
        if len(events) != 1:
            raise ValueError(f"duplicate rows for {call_id} disagree on the event time")
        status = statuses.pop() if len(statuses) == 1 else "duplicate_candidate"
        published = tuple(sorted(moment for row in rows
                                 if (moment := _aware(row.get("podcast_published_at_utc", ""),
                                                      "podcast_published_at_utc", call_id))))
        reviewed[call_id] = ReviewedCall(
            call_id=call_id, ticker=rows[0]["ticker"].strip().upper(),
            fiscal_quarter=rows[0]["fiscal_quarter"].strip(), status=status,
            event_at=events.pop(), published_at=published,
            official_source_url=(rows[0].get("official_source_url") or "").strip())
    return reviewed
