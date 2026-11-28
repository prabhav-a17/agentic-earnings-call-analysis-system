"""Offline chronological evaluation helpers; never called by live inference."""

from __future__ import annotations

from datetime import date, datetime, timezone
from math import atanh, sqrt, tanh
from typing import Iterable

import numpy as np
from scipy.stats import pearsonr, spearmanr


HORIZONS = (30, 60, 90)


def assert_asof_eligible(call_date: date | datetime, available_at: date | datetime) -> None:
    """Reject a feature/source that became available after its call's timestamp."""
    if isinstance(call_date, datetime) and isinstance(available_at, datetime):
        call_time = call_date.replace(tzinfo=timezone.utc) if call_date.tzinfo is None else call_date.astimezone(timezone.utc)
        available_time = available_at.replace(tzinfo=timezone.utc) if available_at.tzinfo is None else available_at.astimezone(timezone.utc)
        is_late = available_time > call_time
    else:
        is_late = available_at > call_date
    if is_late:
        raise ValueError(f"future-data leakage: available {available_at} after call {call_date}")


def chronological_split(rows: Iterable[dict], train_fraction: float = 0.7) -> tuple[list[dict], list[dict]]:
    """Sort by call date and split without shuffling; dates are ISO-8601 strings."""
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1)")
    ordered = sorted(rows, key=lambda row: row["call_date"])
    cut = int(len(ordered) * train_fraction)
    return ordered[:cut], ordered[cut:]


def evaluate_horizon(rows: list[dict], horizon: int, train_fraction: float = 0.7) -> dict:
    """Evaluate signal score association on the later chronological holdout."""
    key = f"forward_return_{horizon}d"
    eligible = []
    for row in rows:
        try:
            score, forward_return = float(row["composite_score"]), float(row[key])
        except (TypeError, ValueError, KeyError):
            continue
        if np.isfinite(score) and np.isfinite(forward_return):
            eligible.append({**row, "composite_score": score, key: forward_return})
    train, test = chronological_split(eligible, train_fraction)
    scores = np.asarray([float(row["composite_score"]) for row in test], dtype=float)
    returns = np.asarray([float(row[key]) for row in test], dtype=float)
    result = {"horizon_days": horizon, "sample_size": len(eligible),
              "train_size": len(train), "out_of_sample_size": len(test),
              "missing_observations": len(rows) - len(eligible),
              "out_of_sample_start": test[0]["call_date"] if test else None,
              "pearson_correlation": None, "pearson_p_value": None,
              "spearman_correlation": None, "spearman_p_value": None,
              "confidence_interval_95": None,
              "classification_accuracy": None, "limitations": []}
    if len(test) < 3 or np.std(scores) == 0 or np.std(returns) == 0:
        result["limitations"].append("at least 3 varying out-of-sample observations are required")
        return result
    pr = pearsonr(scores, returns)
    sr = spearmanr(scores, returns)
    result["pearson_correlation"] = float(pr.statistic)
    result["pearson_p_value"] = float(pr.pvalue)
    result["spearman_correlation"] = float(sr.statistic)
    result["spearman_p_value"] = float(sr.pvalue)
    if len(test) >= 4 and abs(float(pr.statistic)) < 1:
        z = atanh(float(pr.statistic))
        margin = 1.96 / sqrt(len(test) - 3)
        result["confidence_interval_95"] = [tanh(z - margin), tanh(z + margin)]
    # Research-only directional check: higher concern score predicts lower return.
    predicted_down = scores > 0
    actual_down = returns < 0
    result["classification_accuracy"] = float(np.mean(predicted_down == actual_down))
    if len(test) < 30:
        result["limitations"].append("small out-of-sample sample; estimates are highly uncertain")
    result["limitations"].append("association is not causal or an investment recommendation")
    return result


def evaluate_dataset(rows: list[dict], train_fraction: float = 0.7) -> dict:
    """Return a versioned report for 30/60/90-day forward return columns."""
    ordered = sorted(rows, key=lambda row: row["call_date"])
    return {"method": "chronological_holdout_v1", "train_fraction": train_fraction,
            "observation_count": len(ordered),
            "date_range": ([ordered[0]["call_date"], ordered[-1]["call_date"]] if ordered else None),
            "horizons": [evaluate_horizon(ordered, h, train_fraction) for h in HORIZONS],
            "future_returns_used_only_for_offline_evaluation": True}
