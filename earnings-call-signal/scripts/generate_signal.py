"""Generate an evidence-linked, review-only company research signal."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (ContradictionFlag, EarningsCall, EvidenceSpan,
                                    HistoricalBaseline, Signal, TranscriptSegment)
from earnings_signal.models.ids import stable_id
from earnings_signal.signals.engine import build_signal, config_digest, extract_evidence_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--retrospective", action="store_true",
                        help="Permit backfilled data collected after the target call; flagged in result")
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
        baseline_rows = db.scalars(select(HistoricalBaseline).where(
            HistoricalBaseline.speaker_id.in_(select(TranscriptSegment.speaker_id).where(
                TranscriptSegment.call_id == args.call_id, TranscriptSegment.speaker_id.is_not(None))),
            HistoricalBaseline.as_of == call.call_date,
        )).all()
        baseline_dicts = [{"feature_name": row.feature_name,
                           "z_score": _zscore_for_row(db, args.call_id, row)} for row in baseline_rows]
        contradictions = db.scalars(select(ContradictionFlag).where(
            ContradictionFlag.call_id == args.call_id)).all()
        spans = db.scalars(select(EvidenceSpan).where(EvidenceSpan.call_id == args.call_id)).all()
        segment_names = {row.id: row.speaker_name for row in db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.call_id == args.call_id)).all()}
        company = db.get(__import__("earnings_signal.models", fromlist=["Company"]).Company, call.company_id)
    weights = config.signal.weights
    thresholds = config.signal.thresholds
    available = any(item["z_score"] is not None for item in baseline_dicts)
    if not available:
        raise ValueError("no eligible z-scores; calculate baselines first")
    exploratory = build_signal(baseline_dicts, [flag.score for flag in contradictions],
                          extract_evidence_rows(spans, segment_names), weights,
                          thresholds.positive, thresholds.negative, args.retrospective)
    # Current acoustic inputs are descriptive deviations, not a calibrated measure
    # of vocal uncertainty. Do not publish the legacy composite as a directional signal.
    result = {**exploratory,
              "exploratory_legacy_score": exploratory.get("composite_score"),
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
                  "transcript_content_features_excluded_from_voice_only_signal"]}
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
              "config_sha256": config_digest(config.model_dump(mode="json")),
              "validation_status": "warnings" if result["warnings"] else "passed",
              "human_review_status": "needs_more_evidence",
              "portfolio_or_execution_action": None}
    signal_id = stable_id("signal", args.call_id, config_digest(config.model_dump(mode="json")),
                          report["model_version"], str(args.retrospective))
    with sessions.begin() as db:
        if db.get(Signal, signal_id) is None:
            for older_signal in db.scalars(select(Signal).where(Signal.call_id == args.call_id)).all():
                older_signal.validation_status = "superseded"
            db.add(Signal(id=signal_id, call_id=args.call_id,
                          composite_score=report["composite_score"], direction=report["direction"],
                          confidence=report["confidence"], raw_features=report["raw_features"],
                          standardized_features=report["standardized_features"],
                          feature_weights=report["feature_weights"], warnings=report["warnings"],
                          model_version=report["model_version"], config_hash=report["config_sha256"],
                          validation_status="warnings", review_status="needs_more_evidence"))
    output = ROOT / "data/outputs" / f"{args.call_id}_signal_{signal_id[:12]}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"signal_id": signal_id, **report}, indent=2), encoding="utf-8")
    print(json.dumps({"signal_id": signal_id, "ticker": company.ticker,
                      "direction": report["direction"], "composite_score": report["composite_score"],
                      "confidence": report["confidence"], "status": report["validation_status"],
                      "warnings": report["warnings"], "artifact_path": str(output)}, indent=2))


def _zscore_for_row(db, call_id: str, baseline: HistoricalBaseline) -> float | None:
    """Recalculate z from the stored baseline snapshot and current feature aggregate."""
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
        values = db.scalars(select(AcousticFeature.value).join(
            TranscriptSegment, AcousticFeature.segment_id == TranscriptSegment.id
        ).where(AcousticFeature.call_id == call_id,
                TranscriptSegment.speaker_id == baseline.speaker_id,
                AcousticFeature.name == name,
                AcousticFeature.method == "numpy_fft_v1+text_alignment_v1",
                AcousticFeature.quality_flag == "text_audio_aligned")).all()
    current = [float(value) for value in values if value is not None]
    if not current:
        return None
    from statistics import mean
    return (mean(current) - baseline.mean) / baseline.standard_deviation


if __name__ == "__main__":
    main()
