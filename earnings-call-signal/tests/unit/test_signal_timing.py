from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from earnings_signal.validation.call_review import ReviewedCall, load_call_review
from earnings_signal.validation.returns import build_forward_return_labels, first_close_after
from earnings_signal.validation.timing import (assess_call_timing, assess_with_evidence, parse_stamp)

ROOT = Path(__file__).resolve().parents[2]
NY = ZoneInfo("America/New_York")
START = datetime(2025, 3, 19, 17, 0, tzinfo=NY)   # Wednesday, after the close


def _review(stamps=(), status="verified", webcast=""):
    return ReviewedCall(call_id="c", ticker="ABC", fiscal_quarter="Q1", status=status, event_at=START,
                        publisher_stamps=tuple(stamps), official_source_url="https://example.test/release",
                        public_webcast_source_url=webcast)


def _sessions(start=date(2025, 3, 3), count=90):
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def _labels(timing, days):
    prices = {"ABC": [(d, 100.0 + i) for i, d in enumerate(days)],
              "SPY": [(d, 300.0 + 2 * i) for i, d in enumerate(days)]}
    return build_forward_return_labels([{"signal_id": "s", "call_id": "c", "ticker": "ABC", "timing": timing}],
                                       prices, "SPY")[0]


def test_signal_ready_before_a_close_gets_that_close_and_after_it_does_not():
    days = [date(2025, 3, 19), date(2025, 3, 20), date(2025, 3, 21)]
    assert days[first_close_after(days, datetime(2025, 3, 20, 15, 59, tzinfo=NY))] == date(2025, 3, 20)
    assert days[first_close_after(days, datetime(2025, 3, 20, 16, 0, tzinfo=NY))] == date(2025, 3, 21)
    assert days[first_close_after(days, datetime(2025, 3, 20, 16, 1, tzinfo=NY))] == date(2025, 3, 21)


@pytest.mark.parametrize("raw, precision", [
    ("", "missing"), ("2025-03-20", "naive_timezone"), ("2025-03-20T00:00:00+00:00", "date_only"),
    ("2025-03-20T03:10:00", "naive_timezone"), ("not a time", "unparseable"),
    ("2025-03-20T03:10:00Z", "timestamp")])
def test_timestamp_precision_is_classified(raw, precision):
    assert parse_stamp(raw, "feed").precision == precision


def test_missing_date_only_and_naive_stamps_never_establish_availability():
    for stamps in ([], ["2025-03-20T00:00:00+00:00"], ["2025-03-20T03:10:00"], ["2025-03-19T21:00:00+00:00"]):
        timing = assess_call_timing("c", _review(stamps))
        assert timing.status == "ineligible" and "public_availability_unestablished" in timing.reasons
        assert timing.signal_available_at is None
    assert any(w.startswith("date_only_publisher_timestamp")
               for w in assess_call_timing("c", _review(["2025-03-20T00:00:00+00:00"])).warnings)
    assert "missing_publisher_timestamp" in assess_call_timing("c", _review([])).warnings
    assert any(w.startswith("naive_timezone_timestamp_ignored")
               for w in assess_call_timing("c", _review(["2025-03-20T03:10:00"])).warnings)


def test_conflicting_publisher_stamps_use_the_latest_and_warn():
    timing = assess_call_timing("c", _review(["2025-03-20T01:00:00+00:00", "2025-03-20T05:30:00+00:00"]))
    assert timing.eligible and "conflicting_publisher_timestamps_latest_used" in timing.warnings
    assert timing.public_availability_at == datetime(2025, 3, 20, 5, 30, tzinfo=timezone.utc)


def test_stamp_soon_after_start_needs_a_measured_end():
    early = ["2025-03-19T21:30:00+00:00"]   # 30 minutes after a 5 p.m. EDT start
    assert assess_call_timing("c", _review(early)).status == "ineligible"
    measured = assess_call_timing("c", _review(early), recording_duration_seconds=3600,
                                  recording_duration_source="audio_files")
    assert measured.eligible and measured.public_availability_at == START + timedelta(hours=1)


def test_measured_end_counts_only_for_a_documented_public_webcast():
    without = assess_call_timing("c", _review(), recording_duration_seconds=3900)
    assert not without.eligible and "public_webcast_not_documented" in without.reasons
    webcast = assess_call_timing("c", _review(webcast="https://example.test/webcast"), recording_duration_seconds=3900)
    assert webcast.eligible and webcast.availability_basis == "public_live_webcast_ended"
    assert webcast.signal_available_at == START + timedelta(seconds=3900) + timedelta(hours=6)


def test_windows_start_only_after_signal_availability_and_record_dates():
    days = _sessions()
    timing = assess_call_timing("c", _review(["2025-03-20T03:10:00+00:00"]))   # 11:10 p.m. EDT
    row = _labels(timing, days)
    entry = datetime.combine(date.fromisoformat(row["entry_close_date"]), datetime.min.time(), NY).replace(hour=16)
    assert entry > timing.signal_available_at
    assert row["anchor_close_date"] == "2025-03-19" and row["announcement_reaction_end_date"] == "2025-03-20"
    assert row["entry_close_date"] == "2025-03-20"
    i = days.index(date(2025, 3, 20))
    assert row["forward_return_1d"] == pytest.approx((101 + i) / (100 + i) - 1)
    assert row["return_window_end_5d"] == days[i + 5].isoformat()
    assert row["benchmark_return_5d"] == pytest.approx((300 + 2 * (i + 5)) / (300 + 2 * i) - 1)
    # A later replay pushes the entry past the next close.
    late = assess_call_timing("c", _review(["2025-03-20T19:00:00+00:00"]))       # 3 p.m. EDT + 6 h latency
    assert _labels(late, days)["entry_close_date"] == "2025-03-21"
    for field in ("timing_status", "availability_rule", "official_call_start", "publisher_timestamp_precision",
                  "public_availability_at", "signal_available_at", "processing_latency_hours"):
        assert row[field] not in (None, "")


def test_late_project_download_is_recorded_not_used_as_availability():
    days = _sessions()
    imported = parse_stamp("2025-06-01T12:00:00+00:00", "data_sources.collected_at:podscan")
    timing = assess_call_timing("c", _review(["2025-03-20T03:10:00+00:00"]), project_imported_at=imported)
    row = _labels(timing, days)
    assert row["entry_close_date"] == "2025-03-20"
    assert row["ingestion_delay_hours"] > 1000
    assert "project_import_after_entry_close_live_system_would_have_missed_it" in row["warnings"]


def test_excluded_duplicate_and_unassessed_calls():
    excluded = assess_call_timing("c", _review(["2025-03-20T03:10:00+00:00"], status="wrong_recording"))
    assert excluded.status == "excluded" and _labels(excluded, _sessions())["forward_return_5d"] is None
    duplicate = assess_call_timing("c", _review(["2025-03-20T03:10:00+00:00"], status="duplicate_candidate"))
    assert duplicate.eligible and "duplicate_recordings_keep_one_canonical_audio" in duplicate.warnings
    unreviewed = assess_call_timing("c", None)
    assert unreviewed.reasons == ["official_call_time_unverified"]
    prices = {"ABC": [(d, 100.0 + i) for i, d in enumerate(_sessions())]}
    strict = build_forward_return_labels([{"signal_id": "s", "call_id": "c", "ticker": "ABC",
                                           "call_date": "2025-03-19"}], prices)[0]
    assert strict["timing_status"] == "ineligible" and strict["forward_return_30d"] is None


def test_real_review_inventory_under_the_strict_rule():
    review = load_call_review(ROOT / "data/reference/call_metadata_review.csv")
    timings = {cid: assess_with_evidence(cid, call, None) for cid, call in review.items()}
    statuses = [t.status for t in timings.values()]
    assert statuses.count("excluded") == 1 and statuses.count("eligible") == 7 and statuses.count("ineligible") == 21
    late = timings["nvda-fy2022q3-20211118"]
    assert late.public_availability_at == datetime(2021, 11, 18, 5, 2, 4, tzinfo=timezone.utc)
    recent = timings["nvda-fy2027q3-20261117"]
    assert recent.reasons == ["call_end_unknown", "public_availability_unestablished"]
    with_duration = assess_with_evidence("nvda-fy2022q3-20211118", review["nvda-fy2022q3-20211118"],
                                         {"recording_duration_seconds": "3700",
                                          "project_imported_at": "2026-11-20T10:00:00+00:00"})
    assert with_duration.availability_basis == "publisher_reported_replay+measured_call_end"
