from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.returns import build_forward_return_labels, first_close_after

ROOT = Path(__file__).resolve().parents[2]
NY = ZoneInfo("America/New_York")


def _sessions(start: date, count: int) -> list[date]:
    days, day = [], start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


def test_reviewed_inventory_loads_and_fixes_the_one_day_late_dates():
    review = load_call_review(ROOT / "data/reference/call_metadata_review.csv")
    assert len(review) == 29
    assert review["nvda-fy2020q2-20200616"].status == "wrong_recording"
    assert not review["nvda-fy2020q2-20200616"].usable
    duplicate = review["nvda-fy2024q2-20230823"]
    assert duplicate.status == "duplicate_candidate" and len(duplicate.published_at) == 2
    late = review["nvda-fy2022q3-20211118"]
    assert late.status == "date_mismatch"
    assert late.event_at == datetime(2021, 11, 17, 17, tzinfo=NY)
    # The replay was published shortly after midnight, so it could be used by the next close.
    sessions = [date(2021, 11, 17), date(2021, 11, 18), date(2021, 11, 19)]
    assert sessions[first_close_after(sessions, late.available_at)] == date(2021, 11, 18)
    # The stored proxy date (Nov 18) would have started the window a day later.
    proxy = datetime(2021, 11, 18, 5, 2, 4, tzinfo=timezone.utc)
    assert sessions[first_close_after(sessions, proxy.replace(hour=23))] == date(2021, 11, 19)


def test_date_only_feed_stamps_never_make_a_replay_available_before_the_call():
    review = load_call_review(ROOT / "data/reference/call_metadata_review.csv")
    call = review["nvda-fy2027q3-20261117"]   # feed stamp is midnight UTC on the call date
    assert call.published_at[0] < call.event_at
    assert call.available_at == call.event_at + timedelta(minutes=90)


def test_verified_windows_after_close_and_before_open():
    days = _sessions(date(2025, 3, 3), 80)
    prices = {"ABC": [(d, 100.0 + i) for i, d in enumerate(days)],
              "SPY": [(d, 200.0 + 2 * i) for i, d in enumerate(days)]}
    event_day = days[10]
    after_close = {"signal_id": "s1", "call_id": "c1", "ticker": "ABC", "call_date": event_day,
                   "event_at": datetime.combine(event_day, datetime.min.time(), NY).replace(hour=17),
                   "available_at": datetime.combine(event_day, datetime.min.time(), NY).replace(hour=23)}
    row = build_forward_return_labels([after_close], prices, "SPY")[0]
    assert row["reaction_window_start"] == days[10].isoformat()
    assert row["forward_return_1d"] == pytest.approx(111 / 110 - 1)
    assert row["return_window_start"] == days[11].isoformat()
    assert row["forward_return_5d"] == pytest.approx(116 / 111 - 1)
    assert row["benchmark_return_5d"] == pytest.approx(232 / 222 - 1)   # same dates as the company
    end_30 = next(d for d in days if d >= event_day + timedelta(days=30))
    assert row["return_window_end_30d"] == end_30.isoformat()
    assert row["forward_return_30d"] == pytest.approx((100 + days.index(end_30)) / 111 - 1)

    before_open = {**after_close, "signal_id": "s2",
                   "event_at": after_close["event_at"].replace(hour=8, minute=30),
                   "available_at": after_close["event_at"].replace(hour=10)}
    row = build_forward_return_labels([before_open], prices, "SPY")[0]
    assert row["reaction_window_start"] == days[9].isoformat()       # previous close
    assert row["forward_return_1d"] == pytest.approx(110 / 109 - 1)
    assert row["return_window_start"] == days[10].isoformat()        # same-day close


def test_unverified_calls_keep_old_windows_and_skip_short_ones():
    days = _sessions(date(2025, 3, 3), 80)
    prices = {"ABC": [(d, 100.0 + i) for i, d in enumerate(days)]}
    row = build_forward_return_labels([{"signal_id": "s", "call_id": "c", "ticker": "ABC",
                                        "call_date": days[10].isoformat()}], prices)[0]
    assert row["forward_return_1d"] is None and row["forward_return_5d"] is None
    assert "event_time_unverified:1d" in row["warnings"]
    assert row["return_window_start"] == days[11].isoformat()
    assert row["forward_return_30d"] is not None


def test_excluded_calls_get_no_returns():
    days = _sessions(date(2025, 3, 3), 80)
    prices = {"ABC": [(d, 100.0 + i) for i, d in enumerate(days)]}
    row = build_forward_return_labels([{"signal_id": "s", "call_id": "c", "ticker": "ABC",
                                        "call_date": days[10].isoformat(), "exclude": True,
                                        "warnings": ["excluded_by_call_review:wrong_recording"]}], prices)[0]
    assert all(row[f"forward_return_{h}d"] is None for h in (1, 5, 30, 60, 90))
    assert row["warnings"] == ["excluded_by_call_review:wrong_recording"]
