"""Reliability summaries for ordinal human vocal-uncertainty ratings."""

from collections import Counter


def quadratic_weighted_kappa(rater_a: list[int], rater_b: list[int],
                             minimum: int = 1, maximum: int = 5) -> float | None:
    """Return quadratic-weighted Cohen kappa for paired ordinal ratings."""
    if len(rater_a) != len(rater_b):
        raise ValueError("paired rating arrays must have equal length")
    if not rater_a:
        return None
    if minimum >= maximum:
        raise ValueError("maximum rating must be greater than minimum")
    if any(isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum
           for value in [*rater_a, *rater_b]):
        raise ValueError("ratings must be within the configured ordinal scale")
    categories = list(range(minimum, maximum + 1))
    count = len(rater_a)
    observed = Counter(zip(rater_a, rater_b))
    marginal_a, marginal_b = Counter(rater_a), Counter(rater_b)

    def agreement_weight(left: int, right: int) -> float:
        return 1.0 - ((left - right) / (maximum - minimum)) ** 2

    observed_agreement = sum(
        observed[(left, right)] / count * agreement_weight(left, right)
        for left in categories for right in categories
    )
    expected_agreement = sum(
        marginal_a[left] / count * marginal_b[right] / count * agreement_weight(left, right)
        for left in categories for right in categories
    )
    if expected_agreement >= 1.0:
        return None
    return (observed_agreement - expected_agreement) / (1.0 - expected_agreement)


def summarize_rating_distribution(rows: list[dict]) -> dict:
    """Summarize submitted, usable, missing, and ordinal rating counts."""
    counts = Counter()
    quality_counts = Counter()
    for row in rows:
        quality_counts[row["audio_quality"]] += 1
        if row["audio_quality"] == "good" and row.get("rating") is not None:
            counts[int(row["rating"])] += 1
    return {"rating_counts_1_to_5": {str(value): counts[value] for value in range(1, 6)},
            "submitted_count": len(rows),
            "usable_rating_count": sum(counts.values()),
            "poor_or_unratable_count": quality_counts["poor"] + quality_counts["unratable"],
            "quality_counts": {key: quality_counts[key] for key in ("good", "poor", "unratable")}}
