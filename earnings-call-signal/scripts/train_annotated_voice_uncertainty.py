"""Evaluate human-rated earnings-call voice clips with calls held out."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from earnings_signal.validation.voice_annotations import (
    BoundedRegressor,
    evaluate_call_heldout,
    load_annotated_clip_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", action="append",
                        help="batch to include; repeat for a multi-call dataset (default: all merged batches)")
    parser.add_argument("--minimum-raters", type=int, default=3)
    parser.add_argument("--fit-final", action="store_true",
                        help="fit research-only artifact after call-held-out evaluation; requires 5 calls")
    args = parser.parse_args()
    annotation_root = ROOT / "data/processed/voice_annotation_batches"
    if args.batch_id:
        roots = []
        for batch_id in args.batch_id:
            if not batch_id.startswith("batch_") or Path(batch_id).name != batch_id:
                parser.error(f"invalid batch ID: {batch_id}")
            roots.append(annotation_root / batch_id)
    else:
        roots = sorted(path for path in annotation_root.glob("batch_*")
                       if (path / "merged_ratings.json").is_file()) if annotation_root.exists() else []
    if not roots:
        parser.error("no merged annotation batches found; merge reviewer JSON exports first")

    source_hashes = {}
    for root in roots:
        for name in ("batch.json", "private_key.json", "merged_ratings.json"):
            path = root / name
            if not path.is_file():
                parser.error(f"{path} is missing; complete and merge the batch before training")
            source_hashes[f"{root.name}/{name}"] = sha256(path.read_bytes()).hexdigest()
        for clip in root.glob("clips/*.wav"):
            source_hashes[f"{root.name}/clips/{clip.name}"] = sha256(clip.read_bytes()).hexdigest()
    rows, dataset_summary = load_annotated_clip_rows(roots, args.minimum_raters)
    if not rows:
        parser.error(f"no clips meet the minimum-rater rule; exclusions: {dataset_summary['exclusions']}")
    evaluation = evaluate_call_heldout(rows)
    if evaluation["status"] != "evaluated":
        parser.error(f"call-held-out evaluation unavailable: {evaluation['limitations']}")
    if args.fit_final and evaluation["call_count"] < 5:
        parser.error("final research model fitting requires at least 5 distinct calls")

    run_input = {"source_hashes": source_hashes, "minimum_raters": args.minimum_raters,
                 "evaluation_method": evaluation["method"]}
    run_id = sha256(json.dumps(run_input, sort_keys=True).encode()).hexdigest()[:12]
    output_dir = ROOT / "data/outputs" / f"annotated_voice_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
              "dataset": dataset_summary, "evaluation": evaluation,
              "source_sha256": source_hashes,
              "limitations": ["human ratings are the target, not truth labels about an executive",
                              "do not combine with future returns during voice-model training",
                              "do not use this clip model as a company-level signal without separate validation"]}
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    feature_names = evaluation["feature_names"]
    csv_path = output_dir / "annotated_clips.csv"
    columns = ["batch_id", "clip_id", "call_id", "target_mean_uncertainty",
               "target_rating_std", "rater_count", *feature_names]
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row[key] for key in columns if key in row},
                             **row["features"]})

    model_path = None
    if args.fit_final:
        X = np.asarray([[row["features"].get(name, np.nan) for name in feature_names]
                        for row in rows], dtype=float)
        y = np.asarray([row["target_mean_uncertainty"] for row in rows], dtype=float)
        model = BoundedRegressor(make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(), Ridge(alpha=10.0),
        ))
        model.fit(X, y)
        model_path = output_dir / "research_only_model.joblib"
        joblib.dump({"model": model, "feature_names": feature_names,
                     "target": evaluation["target"], "training_call_count": evaluation["call_count"],
                     "training_clip_count": len(rows), "source_sha256": source_hashes,
                     "model_version": "earnings_call_voice_uncertainty_ridge_v1",
                     "prediction_bounds": [1.0, 5.0], "research_only": True}, model_path)
    print(json.dumps({"run_id": run_id, "evaluation_status": evaluation["status"],
                      "call_count": evaluation["call_count"], "clip_count": len(rows),
                      "output_dir": str(output_dir),
                      "model_path": str(model_path) if model_path else None}, indent=2))


if __name__ == "__main__":
    main()
