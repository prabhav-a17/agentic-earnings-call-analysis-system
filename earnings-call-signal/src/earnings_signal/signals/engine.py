"""Transparent Phase 6 company-level aggregation. Research output only."""

from hashlib import sha256
import json
from statistics import mean

from earnings_signal.models import ContradictionFlag, EvidenceSpan, HistoricalBaseline


BLOCKED_BASELINE_FLAGS = {"role_changed", "speaker_identity_unverified",
                          "audio_quality_changed", "retrospective_source"}


def baseline_quality_allows_zscore(quality_flag: str | None) -> bool:
    """Only compare an executive with prior behavior when provenance is sound."""
    return quality_flag not in BLOCKED_BASELINE_FLAGS


def build_signal(baseline_rows: list[dict], contradiction_scores: list[float],
                 evidence_rows: list[dict], weights: dict[str, float],
                 positive_threshold: float, negative_threshold: float,
                 retrospective: bool = False) -> dict:
    """Aggregate comparable feature z-scores, renormalizing over available components."""
    by_name: dict[str, list[float]] = {}
    for row in baseline_rows:
        z = row.get("z_score")
        name = row.get("feature_name", "")
        if z is None:
            continue
        if name.startswith("linguistic:"):
            by_name.setdefault(name.split(":", 1)[1], []).append(float(z))
        elif name.startswith("acoustic:"):
            by_name.setdefault("acoustic_deviation", []).append(abs(float(z)))
    raw = {
        "linguistic_evasiveness": mean(by_name["linguistic_evasiveness"]) if by_name.get("linguistic_evasiveness") else None,
        "hedging": mean(by_name["hedging"]) if by_name.get("hedging") else None,
        "unanswered_questions": mean(by_name["unanswered_questions"]) if by_name.get("unanswered_questions") else None,
        "contradiction": mean(contradiction_scores) if contradiction_scores else None,
        "acoustic_deviation": mean(by_name["acoustic_deviation"]) if by_name.get("acoustic_deviation") else None,
    }
    warnings = []
    used = {}
    for key, value in raw.items():
        if value is None:
            warnings.append(f"missing_feature:{key}")
        else:
            used[key] = weights[key]
    total_weight = sum(used.values())
    if not total_weight:
        return {"status": "unavailable", "composite_score": None,
                "direction": "neutral", "confidence": 0.0, "raw_features": raw,
                "standardized_features": {}, "feature_weights": {}, "warnings": warnings + ["no_usable_features"],
                "top_contributors": [], "evidence": evidence_rows}
    normalized_weights = {key: value / total_weight for key, value in used.items()}
    # Keep score bounded and comparable across calls; ±2 z is treated as saturation.
    standardized = {key: max(-1.0, min(1.0, value / 2.0)) if key != "contradiction"
                    else max(0.0, min(1.0, value)) for key, value in raw.items() if value is not None}
    score = sum(standardized[key] * weight for key, weight in normalized_weights.items())
    if score < positive_threshold:
        direction = "positive"
    elif score > negative_threshold:
        direction = "negative"
    else:
        direction = "neutral"
    available = len(used) / max(1, len(weights))
    evidence_quality = min(1.0, len(evidence_rows) / 6.0)
    confidence = 0.50 * available + 0.30 * evidence_quality + 0.20 * (0.5 if retrospective else 1.0)
    if retrospective:
        warnings.append("retrospective_source_data")
    if raw.get("contradiction") is None:
        warnings.append("no_contradiction_observations")
    contributors = sorted(
        ({"feature": key, "weighted_contribution": standardized[key] * normalized_weights[key],
          "weight": normalized_weights[key], "value": raw[key]}
         for key in normalized_weights),
        key=lambda row: abs(row["weighted_contribution"]), reverse=True,
    )
    return {"status": "research_only", "composite_score": score, "direction": direction,
            "confidence": min(1.0, confidence), "raw_features": raw,
            "standardized_features": standardized, "feature_weights": normalized_weights,
            "configured_weights": weights, "warnings": warnings,
            "top_contributors": contributors[:3], "evidence": evidence_rows,
            "sign_convention": "higher score means more concerning communication pattern"}


def config_digest(config: dict) -> str:
    return sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract_evidence_rows(spans: list[EvidenceSpan], segment_names: dict[str, str]) -> list[dict]:
    return [{"segment_id": span.segment_id, "speaker": segment_names.get(span.segment_id),
             "quote": span.exact_text, "start_time": span.start_time, "end_time": span.end_time,
             "quality_flag": span.quality_flag}
            for span in spans]
