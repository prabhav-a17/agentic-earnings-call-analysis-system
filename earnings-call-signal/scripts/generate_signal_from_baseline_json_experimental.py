"""Generate a research signal from an explicit Phase 5 baseline JSON file."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
IMPLEMENTED_FEATURES = ("linguistic_evasiveness", "hedging")
MINIMUM_COVERAGE = 0.60


def score_baselines(baseline, settings, text_only=False, allow_retrospective=False):
    weights = settings.weights
    if text_only:
        weights = {name: weights.get(name, 0.0) for name in IMPLEMENTED_FEATURES}
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("Text-only mode requires a positive linguistic feature weight.")
        weights = {name: weight / total for name, weight in weights.items()}

    minimum = baseline["minimum_observations"]
    components = {}
    missing = {}
    for name, weight in weights.items():
        if weight <= 0:
            continue
        if name not in IMPLEMENTED_FEATURES:
            missing[name] = "scoring_not_implemented"
            continue

        rows = []
        for row in baseline["features"]:
            if row["feature_name"] != f"linguistic:{name}":
                continue
            z_score = row["z_score"]
            flags = set(row["quality_flags"])
            if z_score is None or not math.isfinite(z_score):
                continue
            if row["observation_count"] < minimum or "role_changed" in flags:
                continue
            if "retrospective_source" in flags and not allow_retrospective:
                continue
            rows.append(row)
        if not rows:
            missing[name] = "no_eligible_executive_baseline"
            continue

        # Give each eligible executive equal weight within each feature.
        z_score = mean(row["z_score"] for row in rows)
        quality = []
        for row in rows:
            flags = set(row["quality_flags"])
            depth = min(row["observation_count"] / (2 * minimum), 1.0)
            if "speaker_identity_unverified" in flags:
                depth *= 0.8
            if "retrospective_source" in flags:
                depth *= 0.5
            quality.append(depth)
        components[name] = {
            "weight": weight,
            "z_score": z_score,
            "weighted_contribution": weight * z_score,
            "baseline_quality": mean(quality),
            "executive_baselines": rows,
        }

    coverage = sum(feature["weight"] for feature in components.values())
    confidence = sum(feature["weight"] * feature["baseline_quality"]
                     for feature in components.values())
    score = (sum(feature["weighted_contribution"] for feature in components.values()) / coverage
             if coverage else None)
    retrospective_used = any(
        "retrospective_source" in row["quality_flags"]
        for feature in components.values() for row in feature["executive_baselines"]
    )
    label = None
    # The prototype requires both text features even if weights are changed.
    enough_text = all(name in components for name in IMPLEMENTED_FEATURES)
    if score is not None and coverage >= MINIMUM_COVERAGE and (not text_only or enough_text):
        if score < settings.thresholds.positive:
            label = "bullish"
        elif score > settings.thresholds.negative:
            label = "bearish"
        else:
            label = "neutral"

    return {
        "call_id": baseline["call_id"],
        "ticker": baseline["ticker"],
        "model_version": "text-only-v1" if text_only else "planned-weights-v1",
        "status": ("insufficient_evidence" if label is None else
                   "retrospective_research" if retrospective_used else "research_signal"),
        "label": label,
        "score": score,
        "confidence": min(confidence, 1.0),
        "confidence_method": "weighted_baseline_quality_v1",
        "coverage": min(coverage, 1.0),
        "minimum_coverage": MINIMUM_COVERAGE,
        "thresholds": {"bullish_below": settings.thresholds.positive,
                       "bearish_above": settings.thresholds.negative},
        "retrospective_sources_used": retrospective_used,
        "components": components,
        "missing_components": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_json", type=Path, help="The artifact_path printed by calculate_baselines.py")
    parser.add_argument("--text-only", action="store_true", help="Use the two-feature linguistic prototype.")
    parser.add_argument("--allow-retrospective", action="store_true",
                        help="Admit late-collected historical sources for research.")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    from earnings_signal.config import load_config

    try:
        baseline = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        if baseline.get("phase") != "historical_baselines":
            raise ValueError("Expected the full Phase 5 baseline artifact.")
        settings = load_config(ROOT / "configs/signal_config.yaml").signal
        output = score_baselines(baseline, settings, args.text_only, args.allow_retrospective)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(2, f"Could not generate signal: {exc}\n")

    payload = json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    digest = sha256(payload.encode("utf-8")).hexdigest()[:12]
    output_dir = ROOT / "data" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"signal_{digest}.json"
    path.write_text(payload, encoding="utf-8")
    print(json.dumps({**output, "artifact_path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
