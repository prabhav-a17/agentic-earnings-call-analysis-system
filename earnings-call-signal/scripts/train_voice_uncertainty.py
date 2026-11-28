"""Train and evaluate a voice-only uncertainty baseline from the supplied SAV."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.validation.voice_training import (cross_validate_speakers,
                                                       fit_final_model,
                                                       prepare_training_data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT.parent / "data-all.sav")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"SAV dataset not found: {args.input}")
    import pyreadstat

    frame, _ = pyreadstat.read_sav(str(args.input))
    X, y, groups, dataset_summary = prepare_training_data(frame)
    cv_results, predictions = cross_validate_speakers(X, y, groups, folds=args.folds)
    selected_model = min(("ridge_acoustic", "extra_trees_acoustic"),
                         key=lambda name: cv_results[name]["metrics"]["mae"])
    final_model = fit_final_model(X, y, selected_model)

    # Cluster bootstrap at speaker level; utterances from one speaker are not
    # treated as independent samples when reporting uncertainty intervals.
    rng = np.random.default_rng(42)
    unique_groups = np.unique(groups)
    bootstrap = {name: [] for name in predictions if name != "speaker_train_mean"}
    for _ in range(1000):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        for name in bootstrap:
            error = np.abs(y[indices] - predictions[name][indices])
            bootstrap[name].append(float(np.mean(error)))
    for name, samples in bootstrap.items():
        cv_results[name]["metrics"]["mae_cluster_bootstrap_95ci"] = [
            float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]

    report = {"dataset": dataset_summary,
              "source_file": args.input.name,
              "source_sha256": sha256(args.input.read_bytes()).hexdigest(),
              "target": "listener_perceived_uncertainty = 6 - mean_listener_confidence_rating",
              "feature_names": list(X.columns),
              "feature_policy": "acoustic-only; excludes transcript, question, speaker identity, gender, and self-rating",
              "validation": {"method": "grouped_cross_validation_by_speaker",
                             "fold_count": args.folds,
                             "speaker_ids_never_split_across_folds": True,
                             "selected_model_by_lowest_grouped_oof_mae": selected_model,
                             "future_market_returns_used": False,
                             "models": cv_results},
              "limitations": ["600 utterance feature rows, not raw audio; this is not an end-to-end audio model",
                              "only 20 speakers; held-out-speaker estimates have wide uncertainty",
                              "lab Q&A speech may not transfer to prepared earnings-call speech",
                              "listener-rated vocal impression is not the speaker's actual mental state",
                              "confirm dataset training and commercial-use terms before reuse"]}
    output_dir = ROOT / "data/outputs"
    model_dir = ROOT / "data/models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "voice_uncertainty_husc_training.json"
    model_path = model_dir / f"voice_uncertainty_husc_{selected_model}.joblib"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    joblib.dump({"model": final_model, "feature_names": list(X.columns),
                 "target": report["target"], "source_sha256": report["source_sha256"],
                 "model_version": f"husc_{selected_model}_v1"}, model_path)
    print(json.dumps({"rows": dataset_summary["row_count"],
                      "speakers": dataset_summary["speaker_count"],
                      "label_spearman": dataset_summary["median_pairwise_rater_spearman"],
                      "models": {name: result["metrics"] for name, result in cv_results.items()},
                      "report": str(report_path), "model": str(model_path)}, indent=2))


if __name__ == "__main__":
    main()
