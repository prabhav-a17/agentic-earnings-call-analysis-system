"""Per-call executive baselines; no future observations enter these calculations."""

from math import isfinite, sqrt

from pydantic import BaseModel


class BaselineCalculation(BaseModel):
    current_value: float | None
    mean: float | None
    standard_deviation: float | None
    z_score: float | None
    observation_count: int
    source_call_ids: list[str]
    quality_flags: list[str]


def calculate_baseline(
    current_value: float | None, previous_call_values: list[tuple[str, float]],
    minimum_observations: int,
) -> BaselineCalculation:
    """Use one finite value per earlier call and sample standard deviation."""
    if minimum_observations < 2:
        raise ValueError("minimum_observations must be at least two")
    if len({call_id for call_id, _ in previous_call_values}) != len(previous_call_values):
        raise ValueError("each previous call may contribute only one observation")
    pairs = [(call_id, float(value)) for call_id, value in previous_call_values
             if value is not None and isfinite(value)]
    values = [value for _, value in pairs]
    current = float(current_value) if current_value is not None and isfinite(current_value) else None
    count = len(values)
    mean = sum(values) / count if count else None
    std = sqrt(sum((value - mean) ** 2 for value in values) / (count - 1)) if count >= 2 else None
    flags = []
    if current is None:
        flags.append("missing_current_feature")
    if count < minimum_observations:
        flags.append("insufficient_history")
    elif std == 0:
        flags.append("zero_variance")
    z_score = (current - mean) / std if current is not None and count >= minimum_observations and std else None
    return BaselineCalculation(
        current_value=current, mean=mean, standard_deviation=std, z_score=z_score,
        observation_count=count, source_call_ids=[call_id for call_id, _ in pairs],
        quality_flags=flags,
    )
