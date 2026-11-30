"""When could a signal for a call first have existed?

Four timestamps are kept separate, each with its source and precision:

1. Official call start (and end, when measured).
2. Publisher-reported publication time of the recording or transcript (for example
   a podcast feed's pubDate). This is what the publisher reports, not proof of the
   first moment the content was public.
3. The project's own download/import time (``DataSource.collected_at``). This
   measures our ingestion delay. It is never used as public availability.
4. Signal-ready time, if the pipeline recorded when processing finished.

Availability rule (``AVAILABILITY_RULE``), conservative by construction:

* The call must have ended, and the content must be shown public by evidence:
  - a publisher timestamp with time-of-day precision that falls after the official
    start (a published replay implies the call had ended), or
  - a measured call end (official start + recording duration) for a call that the
    company announced as a public live webcast (source URL in the review).
  When both exist the later one is used.
* Signal available = public availability + processing latency (default 6 hours,
  configurable, reported in every output).
* Return windows start at the first 4 p.m. New York close strictly after the
  signal-available time. A signal that becomes available after a close never
  receives that close.

If public availability cannot be established the call is ineligible for strict
as-of evaluation and the reasons are reported. Nothing falls back to the scheduled
call date or an assumed call length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from earnings_signal.validation.call_review import ReviewedCall

AVAILABILITY_RULE = "public_after_call_end_plus_latency_v1"
DEFAULT_PROCESSING_LATENCY = timedelta(hours=6)
CONFLICT_TOLERANCE = timedelta(hours=1)


@dataclass(frozen=True)
class Stamp:
    """A timestamp as received, with its source and how precise it is."""
    raw: str
    source: str
    value: datetime | None
    precision: str  # timestamp | date_only | naive_timezone | missing | unparseable


def parse_stamp(raw: str | datetime | None, source: str) -> Stamp:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return Stamp("", source, None, "missing")
    if isinstance(raw, datetime):
        value, text = raw, raw.isoformat()
    else:
        text = raw.strip()
        try:
            value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return Stamp(text, source, None, "unparseable")
    if value.tzinfo is None:
        return Stamp(text, source, None, "naive_timezone")
    if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0):
        return Stamp(text, source, value, "date_only")
    return Stamp(text, source, value, "timestamp")


@dataclass
class CallTiming:
    call_id: str
    status: str                      # eligible | ineligible | excluded
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    official_start: datetime | None = None
    official_start_source: str = ""
    official_end: datetime | None = None
    official_end_source: str = ""
    publisher: list[Stamp] = field(default_factory=list)
    project_imported_at: Stamp | None = None
    signal_ready_at: Stamp | None = None
    public_availability_at: datetime | None = None
    availability_basis: str = ""
    processing_latency: timedelta = DEFAULT_PROCESSING_LATENCY
    signal_available_at: datetime | None = None

    @property
    def eligible(self) -> bool:
        return self.status == "eligible"

    @property
    def ingestion_delay_hours(self) -> float | None:
        if self.project_imported_at and self.project_imported_at.value and self.public_availability_at:
            return (self.project_imported_at.value - self.public_availability_at).total_seconds() / 3600
        return None

    def provenance(self) -> dict:
        """Flat fields for CSV outputs."""
        def iso(value):
            return value.astimezone(timezone.utc).isoformat() if value else None
        best = next((s for s in self.publisher if s.precision == "timestamp"), None)
        return {
            "timing_status": self.status,
            "timing_reasons": ";".join(self.reasons),
            "availability_rule": AVAILABILITY_RULE,
            "official_call_start": iso(self.official_start),
            "official_call_start_source": self.official_start_source,
            "official_call_end": iso(self.official_end),
            "official_call_end_source": self.official_end_source,
            "publisher_published_at": ";".join(s.raw for s in self.publisher),
            "publisher_timestamp_precision": ";".join(s.precision for s in self.publisher),
            "publisher_source": ";".join(sorted({s.source for s in self.publisher})),
            "publisher_timestamp_used": best.raw if best and self.availability_basis.startswith("publisher") else None,
            "project_imported_at": self.project_imported_at.raw if self.project_imported_at else None,
            "project_import_source": self.project_imported_at.source if self.project_imported_at else None,
            "ingestion_delay_hours": (round(self.ingestion_delay_hours, 2)
                                      if self.ingestion_delay_hours is not None else None),
            "signal_ready_at": self.signal_ready_at.raw if self.signal_ready_at else None,
            "signal_ready_source": self.signal_ready_at.source if self.signal_ready_at else None,
            "public_availability_at": iso(self.public_availability_at),
            "availability_basis": self.availability_basis,
            "processing_latency_hours": self.processing_latency.total_seconds() / 3600,
            "signal_available_at": iso(self.signal_available_at),
        }


def assess_call_timing(call_id: str, review: ReviewedCall | None, *,
                       publisher: list[Stamp] | None = None,
                       call_end: Stamp | None = None,
                       recording_duration_seconds: float | None = None,
                       recording_duration_source: str = "",
                       project_imported_at: Stamp | None = None,
                       signal_ready_at: Stamp | None = None,
                       processing_latency: timedelta = DEFAULT_PROCESSING_LATENCY) -> CallTiming:
    """Apply the availability rule to the evidence for one call."""
    timing = CallTiming(call_id=call_id, status="ineligible", processing_latency=processing_latency,
                        project_imported_at=project_imported_at, signal_ready_at=signal_ready_at)
    stamps = list(publisher or [])
    if review is not None:
        stamps = [parse_stamp(raw, "call_review:podcast_published_at_utc") for raw in review.publisher_stamps] + stamps
    timing.publisher = stamps
    for stamp in [*stamps, call_end, project_imported_at, signal_ready_at]:
        if stamp is not None and stamp.precision in ("naive_timezone", "unparseable"):
            timing.warnings.append(f"{stamp.precision}_timestamp_ignored:{stamp.source}")
    if review is None:
        timing.reasons.append("official_call_time_unverified")
        return timing
    timing.warnings.extend(review.warnings)
    if not review.usable:
        timing.status = "excluded"
        timing.reasons.append(f"excluded_by_call_review:{review.status}")
        return timing
    start = review.event_at
    timing.official_start = start
    timing.official_start_source = review.official_source_url or "call_review"

    usable_publisher = []
    for stamp in stamps:
        if stamp.precision == "date_only":
            timing.warnings.append(f"date_only_publisher_timestamp:{stamp.raw}")
        elif stamp.precision == "timestamp" and stamp.value <= start:
            timing.warnings.append(f"publisher_timestamp_not_after_call_start:{stamp.raw}")
        elif stamp.precision == "timestamp":
            usable_publisher.append(stamp.value)
    if not stamps:
        timing.warnings.append("missing_publisher_timestamp")
    if len(usable_publisher) > 1 and max(usable_publisher) - min(usable_publisher) > CONFLICT_TOLERANCE:
        timing.warnings.append("conflicting_publisher_timestamps_latest_used")

    if call_end is None and recording_duration_seconds:
        if recording_duration_seconds > 0:
            call_end = Stamp(f"official_start+{recording_duration_seconds:.0f}s",
                             f"official_start+recording_duration:{recording_duration_source or 'unknown'}",
                             start + timedelta(seconds=recording_duration_seconds), "timestamp")
            timing.warnings.append("call_end_estimated_from_recording_duration")
    if call_end is not None and call_end.value is not None:
        if call_end.value <= start:
            timing.warnings.append(f"call_end_not_after_start_ignored:{call_end.raw}")
        else:
            timing.official_end, timing.official_end_source = call_end.value, call_end.source

    if usable_publisher and timing.official_end is None and max(usable_publisher) - start < timedelta(hours=1):
        # A complete replay cannot exist that soon unless the call was very short; without a
        # measured end there is no evidence the call had ended.
        timing.warnings.append("publisher_timestamp_within_an_hour_of_start_without_measured_end")
        usable_publisher = []
    candidates, basis = [], []
    if usable_publisher:
        candidates.append(max(usable_publisher))
        basis.append("publisher_reported_replay")
    if timing.official_end is not None:
        if usable_publisher:
            candidates.append(timing.official_end)
            basis.append("measured_call_end")
        elif review.public_webcast_source_url:
            candidates.append(timing.official_end)
            basis.append("public_live_webcast_ended")
    if not candidates:
        if timing.official_end is None:
            timing.reasons.append("call_end_unknown")
        elif not review.public_webcast_source_url:
            timing.reasons.append("public_webcast_not_documented")
        timing.reasons.append("public_availability_unestablished")
        return timing
    timing.public_availability_at = max(candidates)
    timing.availability_basis = "+".join(basis)
    timing.signal_available_at = timing.public_availability_at + processing_latency
    timing.status = "eligible"
    if (signal_ready_at is not None and signal_ready_at.value is not None
            and signal_ready_at.value < timing.public_availability_at):
        timing.warnings.append("recorded_signal_ready_before_public_availability_check_data")
    return timing


EVIDENCE_COLUMNS = ["call_id", "recording_duration_seconds", "recording_duration_source", "call_end_at",
                    "call_end_source", "publisher_published_at", "publisher_source", "project_imported_at",
                    "project_import_source", "signal_ready_at", "signal_ready_source"]


def load_timing_evidence(path) -> dict[str, dict]:
    """Per-call evidence exported from a project database (see export_call_timing_evidence.py)."""
    import csv
    from pathlib import Path

    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "call_id" not in (reader.fieldnames or []):
            raise ValueError("timing evidence needs a call_id column")
        return {row["call_id"].strip(): row for row in reader if (row.get("call_id") or "").strip()}


def assess_with_evidence(call_id: str, review: ReviewedCall | None, evidence: dict | None,
                         processing_latency: timedelta = DEFAULT_PROCESSING_LATENCY) -> CallTiming:
    """Assess a call from the review plus one evidence row (CSV strings)."""
    evidence = evidence or {}

    def text(key):
        return (evidence.get(key) or "").strip()

    duration = float(text("recording_duration_seconds")) if text("recording_duration_seconds") else None
    publisher = ([parse_stamp(text("publisher_published_at"), text("publisher_source") or "evidence")]
                 if text("publisher_published_at") else [])
    return assess_call_timing(
        call_id, review, publisher=publisher,
        call_end=parse_stamp(text("call_end_at"), text("call_end_source") or "evidence") if text("call_end_at") else None,
        recording_duration_seconds=duration, recording_duration_source=text("recording_duration_source"),
        project_imported_at=(parse_stamp(text("project_imported_at"), text("project_import_source") or "evidence")
                             if text("project_imported_at") else None),
        signal_ready_at=(parse_stamp(text("signal_ready_at"), text("signal_ready_source") or "evidence")
                         if text("signal_ready_at") else None),
        processing_latency=processing_latency)
