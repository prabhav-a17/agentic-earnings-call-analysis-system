from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from earnings_signal.validation.volatility import (build_realized_volatility_labels,
                                                   realized_volatility,
                                                   summarize_feature_associations)


def _prices(start: date, values: list[float]):
    return [(start + timedelta(days=i), value) for i, value in enumerate(values)]


def test_realized_volatility_uses_daily_log_returns_and_requires_two_returns():
    rows = _prices(date(2026, 1, 1), [100, 101, 99, 103])
    assert realized_volatility(rows, 0, 1) is None
    assert realized_volatility(rows, 0, 3) == pytest.approx(
        __import__("numpy").std(__import__("numpy").diff(__import__("numpy").log([100, 101, 99, 103])), ddof=1)
    )


def test_volatility_window_starts_after_signal_ready_close_and_excludes_ineligible_calls():
    start = date(2026, 1, 1)
    values = [100.0]
    for i in range(1, 55):
        values.append(values[-1] * (1.01 if i % 2 else 0.99))
    prices = {"ABC": _prices(start, values), "SPY": _prices(start, [100 + i for i in range(55)])}
    timing = SimpleNamespace(status="eligible", eligible=True,
                             signal_available_at=datetime(2026, 1, 22, 22, tzinfo=timezone.utc))
    calls = [{"call_id": "eligible", "ticker": "ABC", "timing": timing},
             {"call_id": "no_timing", "ticker": "ABC", "timing": None}]
    result = build_realized_volatility_labels(calls, prices, window_sessions=10)
    assert result[0]["entry_date"] == "2026-01-23"
    assert result[0]["post_volatility"] is not None
    assert "ineligible_call_timing" in result[1]["warnings"]
    assert result[1]["post_volatility"] is None


def test_missing_benchmark_is_reported_without_fabricating_residual_volatility():
    prices = {"ABC": _prices(date(2026, 1, 1), [100 + i for i in range(50)])}
    timing = SimpleNamespace(status="eligible", eligible=True,
                             signal_available_at=datetime(2026, 1, 10, 12, tzinfo=timezone.utc))
    row = build_realized_volatility_labels([{"call_id": "c", "ticker": "ABC", "timing": timing}],
                                           prices, window_sessions=5)[0]
    assert row["post_volatility"] is not None
    assert row["post_residual_volatility"] is None
    assert "insufficient_aligned_benchmark_history" in row["warnings"]


def test_association_refuses_small_samples_and_reports_rank_correlation_when_large_enough():
    small = summarize_feature_associations([{"x": 1, "y": 1}], ["x"], outcome="y")
    assert small["features"]["x"]["status"] == "insufficient_observations"
    rows = [{"x": i, "y": i} for i in range(8)]
    result = summarize_feature_associations(rows, ["x"], outcome="y")
    assert result["features"]["x"]["spearman_r"] == pytest.approx(1.0)
    assert result["features"]["x"]["status"] == "descriptive_only"
