"""Speaker-held-out training for listener-perceived vocal uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr


RATER_COLUMNS = ["ratingHPB", "ratingWW", "ratingSB", "ratingKS", "ratingLK", "ratingTO"]


def prepare_training_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Build a voice-only table; exclude identity, words, and self-rated labels."""
    required = {"subj_id", "avgRating", "percentsilence", "stdevf0", "meanf0", "rangef0",
                "relposminf0", "relposmaxf0", "absslope1", "absslope2", "minRMS", "maxRMS",
                "meanRMS", "stdevRMS", "relposminRMS", "relposmaxRMS", "spkRate",
                "voicedFrames", "totalFrames", *RATER_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")
    rows = frame.loc[frame["avgRating"].notna() & frame["subj_id"].notna()].copy()
    if rows.empty:
        raise ValueError("no rows have listener-confidence ratings and speaker IDs")
    # Voice-relative prosodic measures reduce dependence on sex, microphone gain,
    # and utterance length. No transcript, prompt ID, or speaker ID enters X.
    X = pd.DataFrame(index=rows.index)
    X["percent_silence"] = pd.to_numeric(rows["percentsilence"], errors="coerce")
    X["speech_rate"] = pd.to_numeric(rows["spkRate"], errors="coerce")
    X["voiced_fraction"] = pd.to_numeric(rows["voicedFrames"], errors="coerce") / pd.to_numeric(
        rows["totalFrames"], errors="coerce").replace(0, np.nan)
    mean_f0 = pd.to_numeric(rows["meanf0"], errors="coerce").replace(0, np.nan)
    X["pitch_variability_ratio"] = pd.to_numeric(rows["stdevf0"], errors="coerce") / mean_f0
    X["pitch_range_ratio"] = pd.to_numeric(rows["rangef0"], errors="coerce") / mean_f0
    X["pitch_min_position"] = pd.to_numeric(rows["relposminf0"], errors="coerce")
    X["pitch_max_position"] = pd.to_numeric(rows["relposmaxf0"], errors="coerce")
    X["pitch_slope_early"] = pd.to_numeric(rows["absslope1"], errors="coerce")
    X["pitch_slope_late"] = pd.to_numeric(rows["absslope2"], errors="coerce")
    mean_rms = pd.to_numeric(rows["meanRMS"], errors="coerce").replace(0, np.nan)
    X["energy_variability_ratio"] = pd.to_numeric(rows["stdevRMS"], errors="coerce") / mean_rms
    X["energy_min_ratio"] = pd.to_numeric(rows["minRMS"], errors="coerce") / mean_rms
    X["energy_max_ratio"] = pd.to_numeric(rows["maxRMS"], errors="coerce") / mean_rms
    X["energy_min_position"] = pd.to_numeric(rows["relposminRMS"], errors="coerce")
    X["energy_max_position"] = pd.to_numeric(rows["relposmaxRMS"], errors="coerce")
    # avgRating is the mean of listener ratings (1=low perceived confidence,
    # 5=high); invert so larger targets consistently mean more uncertainty.
    y = 6.0 - pd.to_numeric(rows["avgRating"], errors="coerce").to_numpy(dtype=float)
    groups = pd.to_numeric(rows["subj_id"], errors="coerce").to_numpy()
    rating_matrix = rows[RATER_COLUMNS].apply(pd.to_numeric, errors="coerce")
    agreement = rating_matrix.corr(method="spearman").to_numpy()
    upper = agreement[np.triu_indices_from(agreement, k=1)]
    metadata = {"row_count": int(len(rows)), "speaker_count": int(rows["subj_id"].nunique()),
                "listener_count": len(RATER_COLUMNS),
                "missing_per_rater": rating_matrix.isna().sum().astype(int).to_dict(),
                "median_pairwise_rater_spearman": float(np.nanmedian(upper)),
                "target_mean_uncertainty": float(np.mean(y)),
                "target_std_uncertainty": float(np.std(y)),
                "experiments": rows["expt"].value_counts(dropna=False).astype(int).to_dict()
                if "expt" in rows else {}}
    return X.reset_index(drop=True), y, groups, metadata


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    if len(actual) < 2:
        return {"mae": None, "rmse": None, "r2": None, "pearson_r": None,
                "spearman_r": None}
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)),
            "pearson_r": float(pearsonr(actual, predicted).statistic),
            "spearman_r": float(spearmanr(actual, predicted).statistic)}


def cross_validate_speakers(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                            folds: int = 5) -> tuple[dict, dict[str, np.ndarray]]:
    """Generate out-of-fold predictions with entire speakers held out per fold."""
    group_count = len(np.unique(groups))
    if folds < 2 or folds > group_count:
        raise ValueError("folds must be between 2 and the number of unique speakers")
    splitter = GroupKFold(n_splits=folds)
    models = {
        "speaker_train_mean": DummyRegressor(strategy="mean"),
        "ridge_acoustic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                         Ridge(alpha=10.0)),
        "extra_trees_acoustic": make_pipeline(SimpleImputer(strategy="median"),
                                              ExtraTreesRegressor(n_estimators=400,
                                                                  min_samples_leaf=4,
                                                                  max_features=0.8,
                                                                  random_state=42,
                                                                  n_jobs=-1)),
    }
    predictions = {}
    fold_details = {}
    for name, model in models.items():
        out = np.full(len(y), np.nan)
        folds_info = []
        for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
            model.fit(X.iloc[train], y[train])
            out[test] = model.predict(X.iloc[test])
            folds_info.append({"fold": fold,
                               "train_speakers": int(len(np.unique(groups[train]))),
                               "test_speakers": int(len(np.unique(groups[test]))),
                               "test_rows": int(len(test))})
        predictions[name] = out
        fold_details[name] = {"metrics": _metrics(y, out), "folds": folds_info}
    return fold_details, predictions


def fit_final_model(X: pd.DataFrame, y: np.ndarray, model_name: str):
    """Fit the best speaker-held-out candidate on all labeled rows after CV."""
    if model_name == "ridge_acoustic":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
    elif model_name == "extra_trees_acoustic":
        model = make_pipeline(SimpleImputer(strategy="median"),
                              ExtraTreesRegressor(n_estimators=400, min_samples_leaf=4,
                                                  max_features=0.8, random_state=42, n_jobs=-1))
    else:
        raise ValueError(f"unsupported acoustic model: {model_name}")
    model.fit(X, y)
    return model
