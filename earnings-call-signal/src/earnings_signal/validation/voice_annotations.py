"""Build and evaluate an audio-only dataset from blinded call annotations."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from earnings_signal.features.acoustic import extract_annotation_clip_features


class BoundedRegressor:
    """Clip continuous regression output to the human-rating scale."""

    def __init__(self, estimator, lower: float = 1.0, upper: float = 5.0):
        if lower >= upper:
            raise ValueError("lower prediction bound must be below upper bound")
        self.estimator = estimator
        self.lower = lower
        self.upper = upper

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator.predict(X), self.lower, self.upper)


def load_annotated_clip_rows(batch_roots: list[Path], minimum_raters: int = 3) -> tuple[list[dict], dict]:
    """Join merged human ratings to organizer-only call groups and clip audio.

    The private mapping is read locally for grouping but its speaker codes and
    timestamps are not returned in the training rows or model features.
    """
    if minimum_raters < 2:
        raise ValueError("minimum_raters must be at least two")
    rows, excluded = [], defaultdict(int)
    protocol_versions = set()
    for root in batch_roots:
        try:
            manifest = json.loads((root / "batch.json").read_text(encoding="utf-8"))
            private = json.loads((root / "private_key.json").read_text(encoding="utf-8"))
            merged = json.loads((root / "merged_ratings.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"batch {root.name} needs batch.json, private_key.json, and merged_ratings.json") from exc
        if manifest.get("batch_id") != root.name or private.get("batch_id") != root.name:
            raise ValueError(f"batch ID mismatch in {root}")
        protocol_versions.add(manifest.get("annotation_protocol_version", "legacy_unknown"))
        key = private.get("clip_key", {})
        ratings_by_clip = defaultdict(list)
        seen = set()
        for rating in merged.get("individual_ratings", []):
            clip_id = rating.get("clip_id")
            annotator = rating.get("annotator_code")
            identity = (annotator, clip_id)
            if not clip_id or not annotator or identity in seen:
                raise ValueError(f"missing or duplicate annotator/clip rating in {root.name}")
            seen.add(identity)
            quality = rating.get("audio_quality")
            if quality not in {"good", "poor", "unratable"}:
                raise ValueError(f"invalid audio quality in {root.name} for {clip_id}")
            value = rating.get("rating")
            if quality == "good":
                if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 5:
                    raise ValueError(f"invalid usable rating in {root.name} for {clip_id}")
                ratings_by_clip[clip_id].append(value)
            else:
                excluded[f"{quality}_rating"] += 1

        for clip in manifest.get("clips", []):
            clip_id = clip.get("clip_id")
            mapping = key.get(clip_id)
            ratings = ratings_by_clip.get(clip_id, [])
            if mapping is None:
                excluded["missing_private_mapping"] += 1
                continue
            if len(ratings) < minimum_raters:
                excluded["insufficient_raters"] += 1
                continue
            filename = clip.get("audio_file")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError(f"unsafe clip filename in {root.name}")
            clip_path = (root / "clips" / filename).resolve()
            if root.resolve() not in clip_path.parents or not clip_path.is_file():
                raise ValueError(f"clip audio missing or outside batch directory: {clip_id}")
            call_id = mapping.get("call_id")
            speaker_code = mapping.get("speaker_code")
            if not call_id or not speaker_code:
                excluded["missing_group_metadata"] += 1
                continue
            features = extract_annotation_clip_features(clip_path)
            rows.append({"batch_id": root.name, "clip_id": clip_id, "call_id": str(call_id),
                         "target_mean_uncertainty": float(np.mean(ratings)),
                         "target_rating_std": float(np.std(ratings, ddof=1)) if len(ratings) > 1 else 0.0,
                         "rater_count": len(ratings), "features": features})
    if len(protocol_versions) > 1:
        raise ValueError("cannot combine batches with different annotation protocol versions: "
                         + ", ".join(sorted(protocol_versions)))
    summary = {"included_clip_count": len(rows),
               "included_call_count": len({row["call_id"] for row in rows}),
               "included_batch_count": len({row["batch_id"] for row in rows}),
               "annotation_protocol_version": next(iter(protocol_versions), "legacy_unknown"),
               "minimum_raters": minimum_raters, "exclusions": dict(excluded),
               "feature_policy": "audio-only; no transcript, words, ticker, return, speaker identity, or speaker code features"}
    return rows, summary


def evaluate_call_heldout(rows: list[dict], maximum_folds: int = 5,
                          ridge_alpha: float = 10.0) -> dict:
    """Cross-validate clip ratings with complete calls held out per fold."""
    if ridge_alpha <= 0 or maximum_folds < 2:
        raise ValueError("ridge_alpha must be positive and maximum_folds at least two")
    calls = sorted({row["call_id"] for row in rows})
    if len(calls) < 3:
        return {"status": "insufficient_calls", "call_count": len(calls),
                "limitations": ["at least three separately annotated calls are required for call-held-out evaluation"]}
    feature_names = sorted({name for row in rows for name in row["features"]})
    if not rows or not feature_names:
        raise ValueError("no annotated clip features are available")
    X = np.asarray([[row["features"].get(name, np.nan) for name in feature_names]
                    for row in rows], dtype=float)
    y = np.asarray([row["target_mean_uncertainty"] for row in rows], dtype=float)
    groups = np.asarray([row["call_id"] for row in rows])
    folds = min(maximum_folds, len(calls))
    splitter = GroupKFold(n_splits=folds)
    oof = np.full(len(rows), np.nan)
    baseline_oof = np.full(len(rows), np.nan)
    fold_details = []
    for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=ridge_alpha))
        train_call_counts = {call: int(np.sum(groups[train] == call)) for call in set(groups[train])}
        train_weights = np.asarray([
            len(train) / (len(train_call_counts) * train_call_counts[groups[index]])
            for index in train
        ], dtype=float)
        model.fit(X[train], y[train], ridge__sample_weight=train_weights)
        oof[test] = np.clip(model.predict(X[test]), 1.0, 5.0)
        train_mean = float(np.average(y[train], weights=train_weights))
        baseline_oof[test] = train_mean
        train_calls, test_calls = set(groups[train]), set(groups[test])
        if train_calls & test_calls:
            raise RuntimeError("call leakage across grouped validation fold")
        fold_details.append({"fold": fold, "train_call_count": len(train_calls),
                             "test_call_count": len(test_calls),
                             "train_clips": len(train), "test_clips": len(test),
                             "test_call_ids": sorted(test_calls)})
    per_call = []
    for call_id in calls:
        mask = groups == call_id
        per_call.append({"call_id": call_id,
                         "model_mae": float(mean_absolute_error(y[mask], oof[mask])),
                         "training_mean_baseline_mae": float(mean_absolute_error(y[mask], baseline_oof[mask])),
                         "clip_count": int(np.sum(mask))})
    call_improvements = np.asarray([row["training_mean_baseline_mae"] - row["model_mae"]
                                    for row in per_call])
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(call_improvements, size=(5000, len(call_improvements)), replace=True).mean(axis=1)
    ci = [float(value) for value in np.quantile(bootstrap, [0.025, 0.975])]
    correlation = (float(spearmanr(y, oof).statistic)
                   if np.ptp(y) > 1e-12 and np.ptp(oof) > 1e-12 else None)
    calibration = {"mean_prediction": float(np.mean(oof)),
                   "mean_observed_rating": float(np.mean(y)),
                   "mean_prediction_minus_observed": float(np.mean(oof - y)),
                   "slope_observed_on_prediction": None,
                   "intercept_observed_on_prediction": None}
    if np.ptp(oof) > 1e-12:
        slope, intercept = np.polyfit(oof, y, deg=1)
        calibration["slope_observed_on_prediction"] = float(slope)
        calibration["intercept_observed_on_prediction"] = float(intercept)
    call_weighted_model_mae = float(np.mean([row["model_mae"] for row in per_call]))
    call_weighted_baseline_mae = float(np.mean([row["training_mean_baseline_mae"] for row in per_call]))
    return {"status": "evaluated", "method": "group_kfold_by_call_v2_equal_call_weight",
            "target": "mean human rating, 1=very certain to 5=very uncertain",
            "feature_names": feature_names, "call_count": len(calls), "clip_count": len(rows),
            "fold_count": folds, "out_of_fold_mae": call_weighted_model_mae,
            "clip_weighted_out_of_fold_mae": float(mean_absolute_error(y, oof)),
            "out_of_fold_calibration": calibration,
            "training_mean_baseline_mae": call_weighted_baseline_mae,
            "clip_weighted_training_mean_baseline_mae": float(mean_absolute_error(y, baseline_oof)),
            "mean_call_mae_improvement_vs_baseline": float(np.mean(call_improvements)),
            "mean_call_mae_improvement_95_ci": ci, "spearman_r": correlation,
            "folds": fold_details, "per_call": per_call,
            "limitations": ["ratings measure perceived vocal uncertainty, not a speaker's true mental state",
                            "call-held-out evaluation does not verify speaker identity or establish transfer to future companies",
                            "research-only acoustic submodel; not a company direction signal"]}
