"""Offline chronological evaluation helpers; never called by live inference."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
from typing import Iterable

import numpy as np
from scipy.stats import pearsonr, spearmanr


HORIZONS = (30, 60, 90)
SHORT_HORIZONS = (1, 5)  # 1-day announcement reaction and 5-trading-day drift (see validation.returns)
ALL_HORIZONS = SHORT_HORIZONS + HORIZONS
# Trading-day windows expressed in calendar days (weekends included) for embargoes and bootstrap blocks.
_WINDOW_CALENDAR_DAYS = {1: 3, 5: 9}
PODCAST_PROVIDERS = {"podscan_rss_castify_media", "itunes_search_public_rss"}


def window_calendar_days(horizon: int) -> int:
    """Calendar-day length of a return window, used for embargoes and bootstrap blocks."""
    return _WINDOW_CALENDAR_DAYS.get(horizon, horizon)


def horizons_present(rows: list[dict], prefix: str = "forward_return") -> tuple[int, ...]:
    """Horizons with an outcome column in the data; the 30/60/90 defaults otherwise."""
    found = tuple(h for h in ALL_HORIZONS if any(f"{prefix}_{h}d" in row for row in rows))
    return found or HORIZONS


def default_controls(rows: list[dict], prefix: str = "forward_return") -> dict[int, str]:
    """Earnings-shock control per horizon, decided before any results are seen.

    Windows that start after the first post-call close control for that first-day
    reaction, which already prices the earnings news. The 1-day reaction itself can
    only be controlled with an outside surprise measure (``eps_surprise``), when the
    returns file supplies one.
    """
    controls = {}
    if any(f"{prefix}_1d" in row for row in rows):
        for horizon in (5,) + HORIZONS:
            controls[horizon] = f"{prefix}_1d"
    if any("eps_surprise" in row for row in rows):
        controls[1] = "eps_surprise"
    return controls


def _varies(values: np.ndarray) -> bool:
    """Treat floating-point noise around a constant vector as constant."""
    return len(values) > 1 and not np.allclose(values, values[0], rtol=1e-9, atol=1e-12)


def source_available_at(provider_name: str, collected_at: datetime,
                        metadata: dict | None = None,
                        call_date_publication_proxy: datetime | None = None) -> datetime:
    """Return provider publication time when recorded, otherwise local collection time.

    RSS replay media is assumed available at its recorded RSS publication timestamp,
    not at the date a researcher later downloaded the immutable file. The timestamp
    remains a proxy for when the actual earnings call ended and is reported as such.
    """
    if provider_name in PODCAST_PROVIDERS and metadata:
        published = metadata.get("rss_published_at")
        if published:
            try:
                parsed = datetime.fromisoformat(str(published).replace("Z", "+00:00"))
                return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
            except ValueError:
                pass
    if provider_name in PODCAST_PROVIDERS and call_date_publication_proxy is not None:
        return call_date_publication_proxy
    return collected_at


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


def _as_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()


def chronological_split(rows: Iterable[dict], train_fraction: float = 0.7,
                        embargo_days: int = 0) -> tuple[list[dict], list[dict]]:
    """Split whole event dates chronologically without shuffling or overlapping labels.

    Calls on the same calendar date share the same market context and must stay
    on one side of a holdout boundary. Fractions therefore apply to unique dates,
    not row counts.
    """
    if not 0.5 <= train_fraction < 1.0:
        raise ValueError("train_fraction must be in [0.5, 1)")
    if embargo_days < 0:
        raise ValueError("embargo_days must be nonnegative")
    ordered = sorted(rows, key=lambda row: _as_date(row["call_date"]))
    event_dates = sorted({_as_date(row["call_date"]) for row in ordered})
    cut = int(len(event_dates) * train_fraction)
    training_dates, test_dates = set(event_dates[:cut]), set(event_dates[cut:])
    test = [row for row in ordered if _as_date(row["call_date"]) in test_dates]
    proposed_train = [row for row in ordered if _as_date(row["call_date"]) in training_dates]
    if not test or not embargo_days:
        return proposed_train, test
    test_start = min(test_dates)
    train = [row for row in proposed_train
             if _as_date(row["call_date"]) + timedelta(days=embargo_days) < test_start]
    return train, test


def _event_date_groups(dates: Iterable[str | date | datetime]) -> tuple[list[np.ndarray], float]:
    """Group row indices by date and estimate the number of event dates per horizon."""
    ordinals = np.asarray([_as_date(value).toordinal() for value in dates], dtype=int)
    unique_dates = np.unique(ordinals)
    groups = [np.flatnonzero(ordinals == event_date) for event_date in unique_dates]
    if len(unique_dates) < 2:
        return groups, 1
    median_gap = max(1.0, float(np.median(np.diff(unique_dates))))
    return groups, median_gap


def benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Return BH false-discovery-rate adjusted q-values, preserving missing entries."""
    valid = [(index, float(value)) for index, value in enumerate(p_values)
             if value is not None and np.isfinite(value) and 0 <= float(value) <= 1]
    if not valid:
        return [None] * len(p_values)
    valid.sort(key=lambda item: item[1])
    count = len(valid)
    adjusted = [None] * len(p_values)
    running_minimum = 1.0
    for rank in range(count, 0, -1):
        index, p_value = valid[rank - 1]
        running_minimum = min(running_minimum, p_value * count / rank)
        adjusted[index] = float(min(1.0, running_minimum))
    return adjusted


def _attach_fdr_q_values(reports: list[dict], p_field: str, q_field: str) -> None:
    adjusted = benjamini_hochberg([report.get(p_field) for report in reports])
    for report, q_value in zip(reports, adjusted):
        report[q_field] = q_value


def _moving_block_bootstrap_interval(values: np.ndarray, dates: Iterable[str | date | datetime],
                                     horizon_days: int, paired_values: np.ndarray | None = None,
                                     seed: int = 42, repetitions: int = 2000) -> tuple[list[float] | None, int]:
    """Bootstrap a row statistic while keeping each date cluster and local time block intact."""
    groups, median_gap = _event_date_groups(dates)
    date_count = len(groups)
    if date_count < 3 or repetitions < 100:
        return None, 1
    block_length = min(date_count, max(1, int(np.ceil(horizon_days / median_gap))))
    if date_count - block_length + 1 < 3:
        return None, block_length
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repetitions):
        selected_dates: list[int] = []
        while len(selected_dates) < date_count:
            start = int(rng.integers(0, date_count - block_length + 1))
            selected_dates.extend(range(start, start + block_length))
        row_indices = np.concatenate([groups[index] for index in selected_dates[:date_count]])
        sample = values[row_indices]
        if paired_values is None:
            estimates.append(float(np.mean(sample)))
        else:
            paired = paired_values[row_indices]
            if _varies(sample) and _varies(paired):
                estimates.append(float(pearsonr(sample, paired).statistic))
    if len(estimates) < 100:
        return None, block_length
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return [float(lower), float(upper)], block_length


def _moving_block_bootstrap_correlations(first: np.ndarray, second: np.ndarray,
                                        dates: Iterable[str | date | datetime],
                                        horizon_days: int, seed: int = 42,
                                        repetitions: int = 2000) -> dict:
    """Estimate correlation intervals and centered-bootstrap p-values.

    Sampling keeps same-date rows together and resamples contiguous event-date
    blocks sized to the return horizon. P-values use a centered bootstrap null
    approximation; they are exploratory, not exact randomization tests.
    """
    groups, median_gap = _event_date_groups(dates)
    date_count = len(groups)
    block_length = min(date_count, max(1, int(np.ceil(horizon_days / median_gap))))
    output = {"pearson_ci": None, "pearson_p": None,
              "spearman_ci": None, "spearman_p": None,
              "block_length": block_length, "replications": 0}
    if date_count < 3 or repetitions < 100 or len(first) != len(second):
        return output
    if date_count - block_length + 1 < 3:
        return output
    observed_pearson = float(pearsonr(first, second).statistic)
    observed_spearman = float(spearmanr(first, second).statistic)
    rng = np.random.default_rng(seed)
    pearson_samples, spearman_samples = [], []
    for _ in range(repetitions):
        selected_dates: list[int] = []
        while len(selected_dates) < date_count:
            start = int(rng.integers(0, date_count - block_length + 1))
            selected_dates.extend(range(start, start + block_length))
        indices = np.concatenate([groups[index] for index in selected_dates[:date_count]])
        x, y = first[indices], second[indices]
        if not _varies(x) or not _varies(y):
            continue
        pearson_samples.append(float(pearsonr(x, y).statistic))
        spearman_samples.append(float(spearmanr(x, y).statistic))
    if len(pearson_samples) < 100:
        return output

    def summarize(samples: list[float], observed: float) -> tuple[list[float], float]:
        values = np.asarray(samples, dtype=float)
        lower, upper = np.quantile(values, [0.025, 0.975])
        centered_null = values - observed
        p_value = (np.count_nonzero(np.abs(centered_null) >= abs(observed)) + 1) / (len(values) + 1)
        return [float(lower), float(upper)], float(p_value)

    output["pearson_ci"], output["pearson_p"] = summarize(pearson_samples, observed_pearson)
    output["spearman_ci"], output["spearman_p"] = summarize(spearman_samples, observed_spearman)
    output["replications"] = len(pearson_samples)
    return output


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
    train, test = chronological_split(eligible, train_fraction, embargo_days=window_calendar_days(horizon))
    scores = np.asarray([float(row["composite_score"]) for row in test], dtype=float)
    returns = np.asarray([float(row[key]) for row in test], dtype=float)
    result = {"horizon_days": horizon, "sample_size": len(eligible),
              "train_size": len(train), "out_of_sample_size": len(test),
              "out_of_sample_date_count": len({_as_date(row["call_date"]) for row in test}),
              "purged_train_rows": len(eligible) - len(train) - len(test),
              "missing_observations": len(rows) - len(eligible),
              "out_of_sample_start": test[0]["call_date"] if test else None,
              "pearson_correlation": None, "pearson_p_value": None,
              "spearman_correlation": None, "spearman_p_value": None,
              "confidence_interval_95": None,
              "confidence_interval_method": "moving_block_bootstrap_by_event_date",
              "correlation_inference_method": "centered_moving_block_bootstrap_by_event_date",
              "correlation_bootstrap_replications": 0,
              "confidence_interval_block_event_dates": None,
              "classification_accuracy": None, "limitations": []}
    if len(test) < 3 or not _varies(scores) or not _varies(returns):
        result["limitations"].append("at least 3 varying out-of-sample observations are required")
        return result
    pr = pearsonr(scores, returns)
    sr = spearmanr(scores, returns)
    result["pearson_correlation"] = float(pr.statistic)
    result["pearson_p_value"] = None
    result["spearman_correlation"] = float(sr.statistic)
    result["spearman_p_value"] = None
    correlation_bootstrap = _moving_block_bootstrap_correlations(
        scores, returns, [row["call_date"] for row in test], window_calendar_days(horizon))
    result["confidence_interval_95"] = correlation_bootstrap["pearson_ci"]
    result["confidence_interval_block_event_dates"] = correlation_bootstrap["block_length"]
    result["pearson_p_value"] = correlation_bootstrap["pearson_p"]
    result["spearman_p_value"] = correlation_bootstrap["spearman_p"]
    result["spearman_confidence_interval_95"] = correlation_bootstrap["spearman_ci"]
    result["correlation_bootstrap_replications"] = correlation_bootstrap["replications"]
    if result["confidence_interval_95"] is None:
        result["limitations"].append(
            "block-bootstrap correlation inference unavailable with fewer than 3 distinct contiguous event-date blocks")
    # Infer the score/return orientation from the training period only.
    train_scores = np.asarray([float(row["composite_score"]) for row in train], dtype=float)
    train_returns = np.asarray([float(row[key]) for row in train], dtype=float)
    orientation = (float(np.corrcoef(train_scores, train_returns)[0, 1])
                   if len(train) >= 3 and _varies(train_scores) and _varies(train_returns) else None)
    if orientation is not None and abs(orientation) > 1e-12:
        center = float(np.mean(train_scores))
        predicted_positive = (scores - center) * orientation > 0
        actual_positive = returns > 0
        result["classification_accuracy"] = float(np.mean(predicted_positive == actual_positive))
        result["direction_orientation_learned_from_train"] = (
            "positive_score_positive_return" if orientation > 0 else "positive_score_negative_return")
    else:
        result["classification_accuracy"] = None
        result["direction_orientation_learned_from_train"] = "undetermined"
        result["limitations"].append(
            "directional classification unavailable because training rows do not identify an orientation")
    if len(train_returns):
        majority_positive = bool(np.mean(train_returns > 0) >= 0.5)
        result["majority_class_baseline_accuracy"] = float(np.mean((returns > 0) == majority_positive))
    else:
        result["majority_class_baseline_accuracy"] = None
        result["limitations"].append(
            "majority-class baseline unavailable because no training rows remain after embargo")
    if len(test) < 30:
        result["limitations"].append("small out-of-sample sample; estimates are highly uncertain")
    result["limitations"].append("association is not causal or an investment recommendation")
    result["limitations"].append("moving-block bootstrap approximates serial dependence; results remain exploratory")
    return result


def evaluate_dataset(rows: list[dict], train_fraction: float = 0.7) -> dict:
    """Return a versioned report for 30/60/90-day forward return columns."""
    ordered = sorted(rows, key=lambda row: row["call_date"])
    horizons = [evaluate_horizon(ordered, h, train_fraction) for h in horizons_present(ordered)]
    _attach_fdr_q_values(horizons, "pearson_p_value", "pearson_fdr_q_value")
    _attach_fdr_q_values(horizons, "spearman_p_value", "spearman_fdr_q_value")
    return {"method": "chronological_holdout_v5_event_date_block_bootstrap_fdr", "train_fraction": train_fraction,
            "split_unit": "unique_call_date",
            "observation_count": len(ordered),
            "date_range": ([ordered[0]["call_date"], ordered[-1]["call_date"]] if ordered else None),
            "horizons": horizons,
            "future_returns_used_only_for_offline_evaluation": True}


def evaluate_experimental_composite_scores(rows: list[dict], train_fraction: float = 0.7) -> dict:
    """Evaluate stored experimental scores separately by score version and horizon."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        version = str(row.get("research_score_version") or "unknown")
        config_hash = str(row.get("research_score_config_hash") or "unknown")
        grouped.setdefault((version, config_hash), []).append(
            {**row, "composite_score": row.get("research_score")})
    evaluations = {}
    for (version, config_hash), version_rows in sorted(grouped.items()):
        horizons = [evaluate_horizon(version_rows, horizon, train_fraction)
                    for horizon in horizons_present(version_rows)]
        evaluation_key = version if config_hash == "unknown" else f"{version}@{config_hash[:12]}"
        weight_counts: dict[str, int] = {}
        for row in version_rows:
            weight_key = json.dumps(row.get("research_score_weights") or {}, sort_keys=True,
                                    separators=(",", ":"))
            weight_counts[weight_key] = weight_counts.get(weight_key, 0) + 1
        weight_variants = [{"weights": json.loads(key), "call_count": count}
                           for key, count in sorted(weight_counts.items())]
        evaluations[evaluation_key] = {
            "score_version": version,
            "config_sha256": None if config_hash == "unknown" else config_hash,
            "effective_feature_weight_variants": weight_variants,
            "candidate_score_count": int(sum(
                row.get("composite_score") is not None and np.isfinite(float(row["composite_score"]))
                for row in version_rows
            )),
            "observation_count": len(version_rows),
            "horizons": horizons,
        }
    all_horizons = [horizon for evaluation in evaluations.values() for horizon in evaluation["horizons"]]
    _attach_fdr_q_values(all_horizons, "pearson_p_value", "pearson_fdr_q_value")
    _attach_fdr_q_values(all_horizons, "spearman_p_value", "spearman_fdr_q_value")
    return {"method": "chronological_composite_score_association_v2_fdr",
            "score_versions": evaluations,
            "scores_are_experimental_not_released_signals": True,
            "future_returns_used_only_for_offline_evaluation": True,
            "limitations": ["experimental score association is not validation of a released signal",
                            "score direction and thresholds must be selected before final holdout use"]}


def evaluate_feature_model(rows: list[dict], horizon: int, train_fraction: float = 0.7,
                           ridge_alpha: float = 1.0, neutral_band: float = 0.0,
                           outcome_prefix: str = "forward_return",
                           control_key: str | None = None) -> dict:
    """Fit a small ridge model on past feature/return rows and score a later holdout.

    Imputation, centering, and scaling are learned on training rows only. The
    horizon-length embargo prevents training return windows from overlapping
    the start of the test period.
    """
    if ridge_alpha <= 0 or neutral_band < 0:
        raise ValueError("ridge_alpha must be positive and neutral_band nonnegative")
    target = f"{outcome_prefix}_{horizon}d"
    eligible = []
    missing_control = 0
    for row in rows:
        try:
            value = float(row[target])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        if control_key is not None:
            try:
                control_value = float(row[control_key])
            except (KeyError, TypeError, ValueError):
                control_value = np.nan
            if not np.isfinite(control_value):
                missing_control += 1
                continue
        eligible.append({**row, target: value, "features": row.get("features") or {}})
    missing_outcome_observations = len(rows) - len(eligible) - missing_control
    train, test = chronological_split(eligible, train_fraction, embargo_days=window_calendar_days(horizon))
    result = {"horizon_days": horizon, "sample_size": len(eligible),
              "missing_outcome_observations": missing_outcome_observations,
              "train_size_after_embargo": len(train), "out_of_sample_size": len(test),
              "out_of_sample_date_count": len({_as_date(row["call_date"]) for row in test}),
              "purged_train_rows": len(eligible) - len(train) - len(test),
              "out_of_sample_start": test[0]["call_date"] if test else None,
              "feature_names": [], "model": "ridge_linear_v1",
              "ridge_alpha": ridge_alpha, "model_mae": None, "mean_baseline_mae": None,
              "mae_improvement_vs_mean": None, "mae_improvement_95_ci": None,
              "mae_improvement_ci_method": "moving_block_bootstrap_by_event_date",
              "mae_improvement_ci_block_event_dates": None,
              "pearson_correlation": None, "pearson_p_value": None,
              "spearman_correlation": None, "spearman_p_value": None,
              "correlation_inference_method": "centered_moving_block_bootstrap_by_event_date",
              "correlation_bootstrap_replications": 0,
              "direction_accuracy": None,
              "majority_class_accuracy": None, "missing_feature_values": {},
              "rows_with_missing_features": {"train": 0, "out_of_sample": 0},
              "control": control_key, "missing_control_observations": missing_control,
              "control_only_mae": None, "mae_improvement_vs_control": None,
              "mae_improvement_vs_control_95_ci": None,
              "limitations": []}
    if len(train) < 5 or len(test) < 3:
        result["limitations"].append("need at least 5 training and 3 out-of-sample rows after horizon embargo")
        return result

    names = sorted({str(name) for row in train for name in row["features"]})
    columns = []
    for name in names:
        values = []
        for row in train:
            try:
                value = float(row["features"].get(name))
            except (TypeError, ValueError):
                value = np.nan
            values.append(value if np.isfinite(value) else np.nan)
        if np.isfinite(values).any():
            columns.append((name, np.asarray(values, dtype=float)))
    names = [name for name, _ in columns]
    if not names:
        result["limitations"].append("no numeric training features")
        return result

    train_x = np.column_stack([values for _, values in columns])
    test_x = np.empty((len(test), len(names)), dtype=float)
    train_missing_mask = ~np.isfinite(train_x)
    test_missing_mask = np.zeros((len(test), len(names)), dtype=bool)
    missing_counts = {"train": {}, "out_of_sample": {}}
    for column, name in enumerate(names):
        finite = train_x[np.isfinite(train_x[:, column]), column]
        median = float(np.median(finite))
        missing_counts["train"][name] = int(np.sum(~np.isfinite(train_x[:, column])))
        train_x[~np.isfinite(train_x[:, column]), column] = median
        for row_index, row in enumerate(test):
            try:
                value = float(row["features"].get(name))
            except (TypeError, ValueError):
                value = np.nan
            test_missing_mask[row_index, column] = not np.isfinite(value)
            test_x[row_index, column] = value if np.isfinite(value) else median
        missing_counts["out_of_sample"][name] = int(np.sum(test_missing_mask[:, column]))
    train_missing_rows = int(np.sum(np.any(train_missing_mask, axis=1)))
    test_missing_rows = int(np.sum(np.any(test_missing_mask, axis=1)))

    if control_key is not None:
        # The control is known at the entry close, so it is a legitimate input; it is
        # added to every model and also fitted alone as the comparison baseline.
        control_name = f"__control__:{control_key}"
        names = names + [control_name]
        train_x = np.column_stack([train_x, [float(row[control_key]) for row in train]])
        test_x = np.column_stack([test_x, [float(row[control_key]) for row in test]])
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale == 0] = 1.0
    train_x = (train_x - center) / scale
    test_x = (test_x - center) / scale
    key = target
    train_y = np.asarray([row[key] for row in train], dtype=float)
    test_y = np.asarray([row[key] for row in test], dtype=float)
    y_center = float(train_y.mean())
    gram = train_x.T @ train_x + ridge_alpha * np.eye(train_x.shape[1])
    coefficients = np.linalg.solve(gram, train_x.T @ (train_y - y_center))
    predictions = y_center + test_x @ coefficients
    if control_key is not None:
        control_train, control_test = train_x[:, -1:], test_x[:, -1:]
        control_coefficient = np.linalg.solve(control_train.T @ control_train + ridge_alpha * np.eye(1),
                                              control_train.T @ (train_y - y_center))
        control_predictions = y_center + control_test @ control_coefficient
        control_mae = float(np.mean(np.abs(test_y - control_predictions)))
        model_mae_value = float(np.mean(np.abs(test_y - predictions)))
        result["control_only_mae"] = control_mae
        result["mae_improvement_vs_control"] = ((control_mae - model_mae_value) / control_mae
                                                if control_mae else None)
        paired_vs_control = np.abs(test_y - control_predictions) - np.abs(test_y - predictions)
        result["mae_improvement_vs_control_95_ci"], _ = _moving_block_bootstrap_interval(
            paired_vs_control, [row["call_date"] for row in test], window_calendar_days(horizon))
    mean_predictions = np.full(len(test), y_center, dtype=float)
    model_mae = float(np.mean(np.abs(test_y - predictions)))
    mean_mae = float(np.mean(np.abs(test_y - mean_predictions)))
    result.update(feature_names=names, standardized_coefficients={name: float(value)
                  for name, value in zip(names, coefficients)}, model_mae=model_mae,
                  mean_baseline_mae=mean_mae,
                  mae_improvement_vs_mean=(mean_mae - model_mae) / mean_mae if mean_mae else None,
                  missing_feature_values=missing_counts,
                  rows_with_missing_features={"train": train_missing_rows,
                                              "out_of_sample": test_missing_rows})
    if _varies(predictions) and _varies(test_y):
        pearson = pearsonr(predictions, test_y)
        spearman = spearmanr(predictions, test_y)
        result["pearson_correlation"] = float(pearson.statistic)
        result["pearson_p_value"] = None
        result["spearman_correlation"] = float(spearman.statistic)
        result["spearman_p_value"] = None
        correlation_bootstrap = _moving_block_bootstrap_correlations(
            predictions, test_y, [row["call_date"] for row in test], window_calendar_days(horizon))
        result["pearson_p_value"] = correlation_bootstrap["pearson_p"]
        result["spearman_p_value"] = correlation_bootstrap["spearman_p"]
        result["pearson_confidence_interval_95"] = correlation_bootstrap["pearson_ci"]
        result["spearman_confidence_interval_95"] = correlation_bootstrap["spearman_ci"]
        result["correlation_bootstrap_replications"] = correlation_bootstrap["replications"]
    if result["correlation_bootstrap_replications"] == 0:
        result["limitations"].append(
            "block-bootstrap correlation inference unavailable with too few distinct contiguous event-date blocks")
    paired_improvement = np.abs(test_y - mean_predictions) - np.abs(test_y - predictions)
    (result["mae_improvement_95_ci"], result["mae_improvement_ci_block_event_dates"]) = (
        _moving_block_bootstrap_interval(paired_improvement,
                                         [row["call_date"] for row in test], window_calendar_days(horizon))
    )
    if result["mae_improvement_95_ci"] is None:
        result["limitations"].append("block-bootstrap MAE interval unavailable with fewer than 3 event dates")
    predicted_class = np.where(predictions > neutral_band, 1,
                               np.where(predictions < -neutral_band, -1, 0))
    actual_class = np.where(test_y > neutral_band, 1,
                            np.where(test_y < -neutral_band, -1, 0))
    result["direction_accuracy"] = float(np.mean(predicted_class == actual_class))
    train_class = np.where(train_y > neutral_band, 1, np.where(train_y < -neutral_band, -1, 0))
    counts = np.bincount(train_class + 1, minlength=3)
    majority_class = int(np.argmax(counts) - 1)
    result["majority_class_accuracy"] = float(np.mean(actual_class == majority_class))
    result["neutral_band"] = neutral_band
    if len(test) < 30:
        result["limitations"].append("small out-of-sample sample; performance estimates are highly uncertain")
    result["limitations"].append("chronological prediction within the observed company universe; not causal")
    return result


def evaluate_feature_dataset(rows: list[dict], train_fraction: float = 0.7,
                             ridge_alpha: float = 1.0, neutral_band: float = 0.0,
                             use_controls: bool = True) -> dict:
    """Evaluate feature families for raw returns and optional benchmark excess returns.

    Horizons follow the outcome columns present (1/5/30/60/90). With ``use_controls``
    each window after the first post-call close also controls for the first-day
    reaction, and ``mae_improvement_vs_control`` answers whether the features add
    anything beyond the earnings news the market priced on day one.
    """
    linguistic_names = {"linguistic_evasiveness", "hedging", "unanswered_questions",
                        "contradiction", "directness", "topic_avoidance"}
    acoustic_names = {name for row in rows for name in (row.get("features") or {})
                      if "acoustic" in str(name) or "voice" in str(name) or
                      name in {"speaking_rate", "pause_deviation", "pitch_variation", "vocal_energy"}}
    groups = {"linguistic_only": linguistic_names, "acoustic_only": acoustic_names,
              "combined": None}
    outcomes = {"raw_return": "forward_return"}
    if any(f"forward_excess_return_{horizon}d" in row for row in rows for horizon in ALL_HORIZONS):
        outcomes["benchmark_excess_return"] = "forward_excess_return"
    output = {}
    controls_used = {}
    for outcome, prefix in outcomes.items():
        family_reports = {}
        controls = default_controls(rows, prefix) if use_controls else {}
        controls_used[outcome] = {str(h): key for h, key in controls.items()}
        for group, names in groups.items():
            selected = rows
            if names is not None:
                selected = [{**row, "features": {name: value for name, value in (row.get("features") or {}).items()
                                                   if name in names}} for row in rows]
            family_reports[group] = [evaluate_feature_model(
                selected, horizon, train_fraction, ridge_alpha, neutral_band, prefix,
                control_key=controls.get(horizon))
                for horizon in horizons_present(rows, prefix)]
        all_horizons = [item for reports in family_reports.values() for item in reports]
        _attach_fdr_q_values(all_horizons, "pearson_p_value", "pearson_fdr_q_value")
        _attach_fdr_q_values(all_horizons, "spearman_p_value", "spearman_fdr_q_value")
        output[outcome] = family_reports
    return {"method": "chronological_ridge_with_horizon_embargo_v6_earnings_shock_control",
            "split_unit": "unique_call_date",
            "train_fraction": train_fraction, "observation_count": len(rows),
            "controls": controls_used,
            "outcomes": output, "future_returns_used_only_for_offline_evaluation": True}


def fit_ridge_feature_model(rows: list[dict], horizon: int, ridge_alpha: float = 1.0,
                            minimum_observations: int = 30, neutral_band: float = 0.0) -> dict:
    """Fit a deployment artifact on eligible historical rows after evaluation."""
    if ridge_alpha <= 0 or minimum_observations < 5 or neutral_band < 0:
        raise ValueError("ridge_alpha must be positive, minimum_observations at least 5, and neutral_band nonnegative")
    target = f"forward_return_{horizon}d"
    eligible = []
    for row in rows:
        try:
            value = float(row[target])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(value):
            eligible.append({**row, target: value, "features": row.get("features") or {}})
    if len(eligible) < minimum_observations:
        raise ValueError(f"need {minimum_observations} eligible observations; found {len(eligible)}")

    names = sorted({str(name) for row in eligible for name in row["features"]})
    columns, medians = [], {}
    for name in names:
        values = []
        for row in eligible:
            try:
                value = float(row["features"].get(name))
            except (TypeError, ValueError):
                value = np.nan
            values.append(value if np.isfinite(value) else np.nan)
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            medians[name] = float(np.median(finite))
            values[~np.isfinite(values)] = medians[name]
            columns.append((name, values))
    if not columns:
        raise ValueError("no numeric feature columns are available")

    names = [name for name, _ in columns]
    matrix = np.column_stack([values for _, values in columns])
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales == 0] = 1.0
    standardized = (matrix - means) / scales
    target_values = np.asarray([row[target] for row in eligible], dtype=float)
    intercept = float(target_values.mean())
    coefficients = np.linalg.solve(
        standardized.T @ standardized + ridge_alpha * np.eye(standardized.shape[1]),
        standardized.T @ (target_values - intercept),
    )
    return {
        "model_version": "ridge_forward_return_v1", "horizon_days": horizon,
        "target": target, "feature_names": names,
        "imputation_medians": medians,
        "feature_means": {name: float(value) for name, value in zip(names, means)},
        "feature_scales": {name: float(value) for name, value in zip(names, scales)},
        "standardized_coefficients": {name: float(value) for name, value in zip(names, coefficients)},
        "intercept": intercept, "ridge_alpha": ridge_alpha,
        "neutral_band": neutral_band,
        "training_observations": len(eligible),
        "training_call_ids": [row.get("call_id") for row in eligible],
        "training_through": max(row["call_date"] for row in eligible),
        "future_returns_used_only_for_offline_training": True,
        "limitations": ["research-only model; predictive performance must be reviewed from the prior chronological holdout",
                        "does not establish causality or guarantee future returns"],
    }


def predict_ridge_feature_model(model: dict, features: dict) -> float:
    """Apply a fitted model with training-only preprocessing parameters."""
    prediction = float(model["intercept"])
    for name in model["feature_names"]:
        try:
            value = float(features.get(name))
        except (TypeError, ValueError):
            value = float(model["imputation_medians"][name])
        if not np.isfinite(value):
            value = float(model["imputation_medians"][name])
        centered = (value - float(model["feature_means"][name])) / float(model["feature_scales"][name])
        prediction += centered * float(model["standardized_coefficients"][name])
    return prediction
