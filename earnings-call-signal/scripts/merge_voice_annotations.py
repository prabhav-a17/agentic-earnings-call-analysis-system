"""Merge reviewer JSON exports and calculate basic inter-rater agreement."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from earnings_signal.validation.annotation_agreement import (
    quadratic_weighted_kappa, summarize_rating_distribution,
)

ROOT = Path(__file__).resolve().parents[1]


def read_rows(path: Path, expected_batch: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") not in {None, 1}:
        raise ValueError(f"{path.name} uses unsupported ratings schema {data.get('schema_version')}")
    if data.get("batch_id") != expected_batch:
        raise ValueError(f"{path.name} is for batch {data.get('batch_id')}, expected {expected_batch}")
    annotator = data.get("annotator_code")
    rows = []
    for item in data.get("ratings", []):
        rows.append({"annotator_code": item.get("annotator_code", annotator),
                     "clip_id": item["clip_id"],
                     "rating": item.get("rating", item.get("perceived_uncertainty_rating")),
                     "audio_quality": item.get("audio_quality", "good")})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--ratings-file", type=Path, action="append", required=True,
                        help="repeat once per reviewer JSON file")
    args = parser.parse_args()
    if not args.batch_id.startswith("batch_") or Path(args.batch_id).name != args.batch_id:
        parser.error("invalid batch id")
    batch_root = ROOT / "data/processed/voice_annotation_batches" / args.batch_id
    if not batch_root.is_dir():
        raise FileNotFoundError(f"annotation batch not found: {args.batch_id}")
    manifest = json.loads((batch_root / "batch.json").read_text(encoding="utf-8"))
    valid_clips = {clip["clip_id"] for clip in manifest["clips"]}
    rows = [row for path in args.ratings_file for row in read_rows(path, args.batch_id)]
    if not rows:
        raise ValueError("no ratings found in supplied files")
    seen = set()
    for row in rows:
        annotator = row["annotator_code"]
        if not annotator:
            raise ValueError("every rating needs an anonymous annotator_code")
        if row["clip_id"] not in valid_clips:
            raise ValueError(f"unknown clip ID: {row['clip_id']}")
        if row["audio_quality"] not in {"good", "poor", "unratable"}:
            raise ValueError(f"invalid audio quality for {row['clip_id']}")
        key = (annotator, row["clip_id"])
        if key in seen:
            raise ValueError(f"duplicate rating for clip {row['clip_id']} from {annotator}; keep one export")
        seen.add(key)
        rating = row["rating"]
        if row["audio_quality"] == "good":
            if rating is None or isinstance(rating, bool) or int(rating) != rating or not 1 <= int(rating) <= 5:
                raise ValueError(f"good-quality clip {row['clip_id']} needs an integer rating from 1 to 5")
            row["rating"] = int(rating)
        elif rating is not None:
            raise ValueError(f"poor/unratable clip {row['clip_id']} must not include a numeric rating")

    raters = sorted({row["annotator_code"] for row in rows})
    matrix = {rater: {row["clip_id"]: row["rating"] for row in rows
                      if row["annotator_code"] == rater and row["audio_quality"] == "good"}
              for rater in raters}
    summary_rows = []
    for clip in manifest["clips"]:
        clip_rows = [row for row in rows if row["clip_id"] == clip["clip_id"]]
        values = [matrix[rater][clip["clip_id"]] for rater in raters
                  if clip["clip_id"] in matrix[rater]]
        distribution = summarize_rating_distribution(clip_rows)
        summary_rows.append({"clip_id": clip["clip_id"], "rater_count": len(values),
                             "missing_submission_count": len(raters) - len(clip_rows),
                             "mean_perceived_uncertainty": float(np.mean(values)) if values else None,
                             "std_perceived_uncertainty": float(np.std(values, ddof=1))
                             if len(values) > 1 else None,
                             **distribution})
    pairs = []
    for i, first in enumerate(raters):
        for second in raters[i + 1:]:
            common = sorted(set(matrix[first]) & set(matrix[second]))
            a = [matrix[first][clip] for clip in common]
            b = [matrix[second][clip] for clip in common]
            weighted_kappa = quadratic_weighted_kappa(a, b)
            if len(common) < 3:
                pairs.append({"rater_a": first, "rater_b": second, "common_clips": len(common),
                              "spearman_r": None, "quadratic_weighted_kappa": weighted_kappa,
                              "exact_agreement": float(np.mean(np.asarray(a) == np.asarray(b))) if common else None,
                              "within_one_point": float(np.mean(np.abs(np.asarray(a) - np.asarray(b)) <= 1))
                              if common else None})
                continue
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            spearman = (float(spearmanr(a, b).statistic)
                        if np.std(a) > 0 and np.std(b) > 0 else None)
            pairs.append({"rater_a": first, "rater_b": second, "common_clips": len(common),
                          "spearman_r": spearman,
                          "quadratic_weighted_kappa": weighted_kappa,
                          "exact_agreement": float(np.mean(a == b)),
                          "within_one_point": float(np.mean(np.abs(a - b) <= 1))})
    valid_pairs = [pair["spearman_r"] for pair in pairs if pair["spearman_r"] is not None]
    valid_kappas = [pair["quadratic_weighted_kappa"] for pair in pairs
                    if pair["quadratic_weighted_kappa"] is not None]
    minimum_raters_per_clip = 3
    clips_below_minimum = [row["clip_id"] for row in summary_rows
                           if row["rater_count"] < minimum_raters_per_clip]
    coverage_warnings = []
    if len(raters) < minimum_raters_per_clip:
        coverage_warnings.append(
            f"only {len(raters)} reviewer(s) submitted; at least {minimum_raters_per_clip} "
            "independent reviewers are required for the planned pilot"
        )
    if clips_below_minimum:
        coverage_warnings.append(
            f"{len(clips_below_minimum)} of {len(summary_rows)} clips have fewer than "
            f"{minimum_raters_per_clip} usable ratings"
        )
    report = {"batch_id": args.batch_id,
              "annotation_protocol_version": manifest.get("annotation_protocol_version", "legacy_unknown"),
              "clip_count": len(manifest["clips"]),
              "rater_count": len(raters), "rating_count": len(rows),
              "usable_rating_count": sum(row["audio_quality"] == "good" for row in rows),
              "coverage": {"minimum_raters_per_clip": minimum_raters_per_clip,
                           "clips_meeting_minimum": len(summary_rows) - len(clips_below_minimum),
                           "clips_below_minimum": clips_below_minimum,
                           "meets_planned_pilot_coverage": not coverage_warnings},
              "coverage_warnings": coverage_warnings,
              "raters": raters, "pairwise_agreement": pairs,
              "mean_pairwise_spearman": float(np.mean(valid_pairs)) if valid_pairs else None,
              "mean_pairwise_quadratic_weighted_kappa": (
                  float(np.mean(valid_kappas)) if valid_kappas else None),
              "rating_distribution": summarize_rating_distribution(rows),
              "limitations": ["pilot clips are from one call and three transcript-labeled voices",
                              "speaker identities in the source audio have not been voice-verified",
                              "agreement on perceived vocal uncertainty is not evidence about actual mental state"]}
    output_json = batch_root / "merged_ratings.json"
    output_csv = batch_root / "merged_ratings.csv"
    output_report = batch_root / "interrater_report.json"
    output_json.write_text(json.dumps({"report": report, "clip_summaries": summary_rows,
                                       "individual_ratings": rows}, indent=2), encoding="utf-8")
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"raters": len(raters), "ratings": len(rows),
                      "clips_with_multiple_ratings": sum(row["rater_count"] > 1 for row in summary_rows),
                      "clips_meeting_three_rater_minimum": len(summary_rows) - len(clips_below_minimum),
                      "meets_planned_pilot_coverage": not coverage_warnings,
                      "coverage_warnings": coverage_warnings,
                      "mean_pairwise_spearman": report["mean_pairwise_spearman"],
                      "mean_pairwise_quadratic_weighted_kappa": report[
                          "mean_pairwise_quadratic_weighted_kappa"],
                      "outputs": [str(output_json), str(output_csv), str(output_report)]}, indent=2))


if __name__ == "__main__":
    main()
