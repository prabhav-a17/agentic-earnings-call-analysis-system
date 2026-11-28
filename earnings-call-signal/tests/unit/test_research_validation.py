from datetime import date, datetime

import pytest

from earnings_signal.validation.research import (assert_asof_eligible, chronological_split,
                                                  evaluate_horizon)


def test_asof_check_rejects_late_sources():
    assert_asof_eligible(date(2025, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="future-data leakage"):
        assert_asof_eligible(date(2025, 1, 1), date(2025, 1, 2))
    with pytest.raises(ValueError, match="future-data leakage"):
        assert_asof_eligible(datetime(2025, 1, 1, 15), datetime(2025, 1, 1, 16))


def test_chronological_split_does_not_shuffle():
    rows = [{"call_date": f"2025-0{month}-01"} for month in (3, 1, 2, 4)]
    train, test = chronological_split(rows, 0.5)
    assert [r["call_date"] for r in train] == ["2025-01-01", "2025-02-01"]
    assert [r["call_date"] for r in test] == ["2025-03-01", "2025-04-01"]


def test_small_holdout_reports_limit_instead_of_claiming_performance():
    rows = [{"call_date": f"2025-0{month}-01", "composite_score": float(month),
             "forward_return_30d": float(month - 3)} for month in (1, 2, 3, 4)]
    result = evaluate_horizon(rows, 30, train_fraction=0.5)
    assert result["out_of_sample_size"] == 2
    assert result["pearson_correlation"] is None
    assert result["limitations"]
