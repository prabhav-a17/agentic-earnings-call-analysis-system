import pytest

from earnings_signal.validation.annotation_agreement import (
    quadratic_weighted_kappa, summarize_rating_distribution,
)


def test_quadratic_weighted_kappa_is_one_for_identical_ordinal_ratings():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)


def test_quadratic_weighted_kappa_penalizes_large_disagreement_more():
    adjacent = quadratic_weighted_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 4])
    distant = quadratic_weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert adjacent > distant


def test_quadratic_weighted_kappa_validates_pairs_and_range():
    with pytest.raises(ValueError, match="equal length"):
        quadratic_weighted_kappa([1], [1, 2])
    with pytest.raises(ValueError, match="ordinal scale"):
        quadratic_weighted_kappa([0], [1])
    assert quadratic_weighted_kappa([], []) is None


def test_rating_distribution_reports_quality_and_missing_counts():
    summary = summarize_rating_distribution([
        {"rating": 2, "audio_quality": "good"},
        {"rating": None, "audio_quality": "poor"},
        {"rating": None, "audio_quality": "unratable"},
    ])
    assert summary["rating_counts_1_to_5"]["2"] == 1
    assert summary["usable_rating_count"] == 1
    assert summary["poor_or_unratable_count"] == 2
