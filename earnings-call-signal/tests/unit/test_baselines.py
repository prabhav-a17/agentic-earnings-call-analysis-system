from earnings_signal.baselines.calculation import calculate_baseline


def test_z_score_uses_previous_call_values():
    result = calculate_baseline(4.0, [("old-1", 1.0), ("old-2", 2.0), ("old-3", 3.0)], 3)
    assert result.observation_count == 3
    assert result.mean == 2.0
    assert result.standard_deviation == 1.0
    assert result.z_score == 2.0
    assert result.source_call_ids == ["old-1", "old-2", "old-3"]
    assert result.quality_flags == []


def test_missing_history_and_zero_variance_are_explicit():
    sparse = calculate_baseline(4.0, [("old-1", 1.0)], 3)
    assert sparse.z_score is None
    assert "insufficient_history" in sparse.quality_flags
    flat = calculate_baseline(4.0, [("a", 2.0), ("b", 2.0), ("c", 2.0)], 3)
    assert flat.standard_deviation == 0.0
    assert flat.z_score is None
    assert "zero_variance" in flat.quality_flags
    missing = calculate_baseline(None, [("a", 1.0), ("b", 2.0), ("c", 3.0)], 3)
    assert missing.z_score is None
    assert "missing_current_feature" in missing.quality_flags


def test_nonfinite_values_are_rejected():
    result = calculate_baseline(float("nan"), [("a", 1.0), ("b", float("inf")),
                                                      ("c", 3.0)], 3)
    assert result.observation_count == 2
    assert "missing_current_feature" in result.quality_flags
    assert "insufficient_history" in result.quality_flags
