"""Generate an evidence-linked, review-only company research signal."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import and_, or_, select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (ContradictionFlag, EarningsCall, EvidenceSpan,
                                    HistoricalBaseline, Signal, Speaker, TranscriptSegment)
from earnings_signal.models.ids import stable_id
from earnings_signal.signals.engine import (baseline_quality_allows_zscore, build_signal,
                                            config_digest, extract_evidence_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--retrospective", action="store_true",
                        help="Permit backfilled data collected after the target call; flagged in result")
    parser.add_argument("--research-model", type=Path,
                        help="optional research-only future-return model artifact from validate_signals.py")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions() as db:
        call = db.get(EarningsCall, args.call_id)
        if call is None:
            raise ValueError(f"call not found: {args.call_id}")
        baseline_candidates = db.scalars(select(HistoricalBaseline).where(
            HistoricalBaseline.speaker_id.in_(select(TranscriptSegment.speaker_id).where(
                TranscriptSegment.call_id == args.call_id, TranscriptSegment.speaker_id.is_not(None))),
            HistoricalBaseline.as_of == call.call_date,
        ).order_by(HistoricalBaseline.created_at.desc(), HistoricalBaseline.id.desc())).all()
        baseline_rows = []
        seen_baselines = set()
        for baseline in baseline_candidates:
            key = (baseline.speaker_id, baseline.feature_name)
            if key not in seen_baselines:
                baseline_rows.append(baseline)
                seen_baselines.add(key)
        baseline_dicts = [{"baseline_id": row.id, "feature_name": row.feature_name,
                           "quality_flag": row.quality_flag,
                           "z_score": _zscore_for_row(db, args.call_id, row)} for row in baseline_rows]
        contradictions = db.scalars(select(ContradictionFlag).where(
            ContradictionFlag.call_id == args.call_id)).all()
        spans = db.scalars(select(EvidenceSpan).where(EvidenceSpan.call_id == args.call_id)).all()
        segment_names = {row.id: row.speaker_name for row in db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.call_id == args.call_id)).all()}
        speaker_identity_state = [{"speaker_id": row.id, "name": row.name, "role": row.role,
                                   "identity_confidence": row.identity_confidence}
                                  for row in db.scalars(select(Speaker).where(
                                      Speaker.call_id == args.call_id).order_by(Speaker.id)).all()]
        company = db.get(__import__("earnings_signal.models", fromlist=["Company"]).Company, call.company_id)
    baseline_snapshot_sha256 = sha256(json.dumps([
        {"baseline_id": row.id, "speaker_id": row.speaker_id,
         "feature_name": row.feature_name, "mean": row.mean,
         "standard_deviation": row.standard_deviation,
         "observation_count": row.observation_count, "quality_flag": row.quality_flag,
         "source_call_ids": row.source_call_ids}
        for row in baseline_rows
    ], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    speaker_identity_sha256 = sha256(json.dumps(
        speaker_identity_state, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()
    weights = config.signal.weights
    thresholds = config.signal.thresholds
    exploratory = build_signal(baseline_dicts, [flag.score for flag in contradictions],
                          extract_evidence_rows(spans, segment_names), weights,
                          thresholds.positive, thresholds.negative, args.retrospective)
    # Current acoustic inputs are descriptive deviations, not a calibrated measure
    # of vocal uncertainty. Do not publish the legacy composite as a directional signal.
    result = {**exploratory,
              "exploratory_legacy_score": exploratory.get("composite_score"),
              "research_score": exploratory.get("composite_score"),
              "research_score_version": "unvalidated_composite_v1",
              "research_score_weights": exploratory.get("feature_weights", {}),
              "exploratory_legacy_weights": exploratory.get("feature_weights", {}),
              "composite_score": None,
              "direction": "unavailable",
              "confidence": None,
              "status": "insufficient_data",
              "feature_weights": {},
              "standardized_features": {},
              "top_contributors": [],
              "warnings": list(exploratory.get("warnings", [])) + [
                  "voice_uncertainty_not_calibrated",
                  "acoustic_deviation_is_directionless_and_includes_non_uncertainty_features",
                  "research_score_is_experimental_and_not_a_released_company_signal",
                  "transcript_content_features_excluded_from_voice_only_signal"]}
    quality_gate_flags = sorted({row["quality_flag"] for row in baseline_dicts
                                 if not baseline_quality_allows_zscore(row["quality_flag"])})
    result["warnings"] = list(dict.fromkeys(result["warnings"] + [
        f"baseline_quality_gate:{flag}" for flag in quality_gate_flags]))
    research_prediction = None
    if args.research_model:
        model = json.loads(args.research_model.read_text(encoding="utf-8"))
        if model.get("model_version") != "ridge_forward_return_v1":
            raise ValueError("unsupported research model artifact")
        from earnings_signal.validation.research import predict_ridge_feature_model
        predicted_return = predict_ridge_feature_model(model, exploratory["raw_features"])
        neutral_band = float(model.get("neutral_band", 0.0))
        direction = ("positive" if predicted_return > neutral_band else
                     "negative" if predicted_return < -neutral_band else "neutral")
        research_prediction = {
            "status": "research_only_unvalidated_for_live_use",
            "target": model["target"],
            "horizon_days": model["horizon_days"],
            "predicted_forward_return": predicted_return,
            "direction": direction,
            "neutral_band": neutral_band,
            "model_version": model["model_version"],
            "model_artifact": str(args.research_model),
            "training_observations": model["training_observations"],
            "training_through": model["training_through"],
            "warnings": ["prediction_is_not_a_validated_company_signal",
                         "human_review_required", "no_execution_or_portfolio_action"],
        }
    if args.retrospective:
        result["warnings"].append("retrospective_signal_is_not_an_asof_call_reproduction")
    if any(item.get("z_score") is not None for item in baseline_dicts) and any(
            flag in {"speaker_identity_unverified", "audio_quality_changed"}
            for row in baseline_rows for flag in [row.quality_flag]):
        result["warnings"].append("baseline_quality_flags_present")
    report = {"company": company.name, "ticker": company.ticker,
              "quarter": call.fiscal_quarter, "call_date": call.call_date.isoformat(),
              "call_id": call.id, **result,
              "model_version": "voice_uncertainty_unvalidated_v1",
              "baseline_version": "historical_baseline_v1",
              "baseline_snapshot_sha256": baseline_snapshot_sha256,
              "speaker_identity_sha256": speaker_identity_sha256,
              "config_sha256": config_digest(config.model_dump(mode="json")),
              "validation_status": "warnings" if result["warnings"] else "passed",
              "human_review_status": "needs_more_evidence",
              "research_prediction": research_prediction,
              "research_score": result["research_score"],
              "research_score_version": result["research_score_version"],
              "research_score_weights": result["research_score_weights"],
              "research_score_status": "experimental_unvalidated",
              "portfolio_or_execution_action": None}
    signal_id = stable_id("signal", args.call_id, config_digest(config.model_dump(mode="json")),
                          report["model_version"], str(args.retrospective),
                          baseline_snapshot_sha256, speaker_identity_sha256,
                          report["research_score_version"])
    with sessions.begin() as db:
        if db.get(Signal, signal_id) is None:
            for older_signal in db.scalars(select(Signal).where(Signal.call_id == args.call_id)).all():
                older_signal.validation_status = "superseded"
            db.add(Signal(id=signal_id, call_id=args.call_id,
                          composite_score=report["composite_score"], direction=report["direction"],
                          research_score=report["research_score"],
                          research_score_version=report["research_score_version"],
                          research_score_weights=report["research_score_weights"],
                          confidence=report["confidence"], raw_features=report["raw_features"],
                          standardized_features=report["standardized_features"],
                          feature_weights=report["feature_weights"], warnings=report["warnings"],
                          model_version=report["model_version"], config_hash=report["config_sha256"],
                          validation_status="warnings", review_status="needs_more_evidence"))
        db.get(EarningsCall, args.call_id).workflow_state = "pending_review"
    output = ROOT / "data/outputs" / f"{args.call_id}_signal_{signal_id[:12]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {"signal_id": signal_id, **report}
    output.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    from earnings_signal.reports.signal_report import render_markdown
    report_path = output.with_suffix(".md")
    report_path.write_text(render_markdown(output_payload), encoding="utf-8")
    print(json.dumps({"signal_id": signal_id, "ticker": company.ticker,
                      "direction": report["direction"], "composite_score": report["composite_score"],
                      "confidence": report["confidence"], "status": report["validation_status"],
                      "warnings": report["warnings"], "artifact_path": str(output),
                      "human_report_path": str(report_path)}, indent=2))


def _zscore_for_row(db, call_id: str, baseline: HistoricalBaseline) -> float | None:
    """Recalculate z from the stored baseline snapshot and current feature aggregate."""
    if not baseline_quality_allows_zscore(baseline.quality_flag):
        return None
    if baseline.observation_count < 3 or not baseline.standard_deviation:
        return None
    from earnings_signal.models import AcousticFeature, LinguisticFeature
    kind, name = baseline.feature_name.split(":", 1)
    if kind == "linguistic":
        values = db.scalars(select(LinguisticFeature.value).join(
            TranscriptSegment, LinguisticFeature.segment_id == TranscriptSegment.id
        ).where(LinguisticFeature.call_id == call_id,
                TranscriptSegment.speaker_id == baseline.speaker_id,
                LinguisticFeature.name == name,
                LinguisticFeature.quality_flag == "heuristic_low_confidence")).all()
    else:
        statement = (select(AcousticFeature.value)
                     .join(TranscriptSegment, AcousticFeature.segment_id == TranscriptSegment.id)
                     .where(AcousticFeature.call_id == call_id,
                            TranscriptSegment.speaker_id == baseline.speaker_id,
                            AcousticFeature.name == name,
                            or_(and_(AcousticFeature.method == "numpy_fft_v1+text_alignment_v1",
                                     AcousticFeature.quality_flag == "text_audio_aligned"),
                                and_(AcousticFeature.method == "numpy_fft_v1+human_alignment_review_v1",
                                     AcousticFeature.quality_flag == "human_alignment_reviewed"))))
        values = db.scalars(statement).all()
    current = [float(value) for value in values if value is not None]
    if not current:
        return None
    from statistics import mean
    return (mean(current) - baseline.mean) / baseline.standard_deviation


if __name__ == "__main__":
    main()
