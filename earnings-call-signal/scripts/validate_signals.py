"""Check historical source availability and run optional offline return research."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AudioFile, Company, DataSource, EarningsCall, Signal, ValidationResult
from earnings_signal.models.ids import stable_id
from earnings_signal.reports.signal_report import refresh_signal_artifact
from earnings_signal.validation.call_review import load_call_review
from earnings_signal.validation.research import (ALL_HORIZONS, assert_asof_eligible,
                                                  evaluate_experimental_composite_scores,
                                                  evaluate_feature_dataset,
                                                  fit_ridge_feature_model, PODCAST_PROVIDERS,
                                                  source_available_at)


def _number(value):
    return float(value) if value is not None and str(value).strip() else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--returns-csv", type=Path,
                        help="CSV from build_returns_dataset.py (signal_id) or build_call_returns.py (call_id) with "
                             "timing_status and forward_return_<N>d columns for N in 1, 5, 30, 60, 90")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--call-review", type=Path,
                        help="reviewed call inventory (default: data/reference/call_metadata_review.csv when present)")
    parser.add_argument("--no-call-review", action="store_true",
                        help="do not exclude calls the review marks as the wrong recording")
    parser.add_argument("--no-controls", action="store_true",
                        help="skip the earnings-shock control (announcement reaction)")
    parser.add_argument("--allow-unverified-timing", action="store_true",
                        help="also evaluate rows without an eligible timing assessment (legacy date-proxy "
                             "windows); reported separately")
    parser.add_argument("--fit-model-horizon", type=int, choices=ALL_HORIZONS,
                        help="after holdout evaluation, fit a future-inference research model on all eligible rows")
    parser.add_argument("--minimum-model-observations", type=int, default=30)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    args = parser.parse_args()
    if args.fit_model_horizon is not None and args.returns_csv is None:
        parser.error("--fit-model-horizon requires --returns-csv")
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    create_schema(engine)
    sessions = session_factory(engine)
    report = {"asof_checks": [],
              "historical_research": ({"status": "not_evaluated",
                                       "reason": "returns_dataset_not_supplied",
                                       "required_input": "licensed local daily adjusted-close prices "
                                                        "converted to forward_returns.csv",
                                       "sample_count": 0,
                                       "limitations": ["future-return relationship has not been evaluated",
                                                       "do not interpret missing evaluation as neutral or predictive"]}
                                      if args.returns_csv is None else None)}
    asof_eligible_signal_ids = set()
    with sessions.begin() as db:
        stored_signals = db.scalars(select(Signal)).all()
        for signal in stored_signals:
            call = db.get(EarningsCall, signal.call_id)
            sources = db.scalars(select(DataSource).where(DataSource.call_id == signal.call_id)).all()
            late_sources = []
            source_date_anomalies = []
            has_publication_proxy = False
            assessed_sources = []
            for source in sources:
                audio = db.scalar(select(AudioFile).where(AudioFile.data_source_id == source.id))
                metadata = (audio.quality_metrics or {}) if audio is not None else {}
                rss_proxy = source.provider_name in PODCAST_PROVIDERS and bool(metadata.get("rss_published_at"))
                call_date_proxy = source.provider_name in PODCAST_PROVIDERS and not rss_proxy
                available_at = source_available_at(
                    source.provider_name, source.collected_at, metadata,
                    call.call_date if call_date_proxy else None,
                )
                has_publication_proxy |= rss_proxy or call_date_proxy
                assessed_sources.append({"source_id": source.id, "provider": source.provider_name,
                                         "quality_status": source.quality_status,
                                         "available_at": available_at.isoformat(),
                                         "availability_basis": ("rss_published_at" if rss_proxy else
                                                                 "call_date_publication_proxy" if call_date_proxy else
                                                                 "collected_at")})
                if metadata.get("date_anomaly") or source.quality_status == "date_anomaly":
                    source_date_anomalies.append(source.id)
                try:
                    assert_asof_eligible(call.call_date, available_at)
                except ValueError:
                    late_sources.append({"source_id": source.id, "provider": source.provider_name,
                                         "collected_at": source.collected_at.isoformat(),
                                         "assessed_available_at": available_at.isoformat()})
            date_proxy = (call.data_quality_status == "publication_date_proxy"
                          or has_publication_proxy)
            date_anomaly = (call.data_quality_status == "date_anomaly" or bool(source_date_anomalies))
            status = "fail" if late_sources or date_anomaly or not sources else ("warnings" if date_proxy else "pass")
            if (status != "fail" and signal.validation_status != "superseded"
                    and "retrospective_source_data" not in signal.warnings):
                asof_eligible_signal_ids.add(signal.id)
            if signal.validation_status != "superseded":
                signal.validation_status = "warnings" if status != "pass" else "passed"
                if status == "fail":
                    call.workflow_state = "validation_failed"
                elif call.workflow_state == "validation_failed":
                    call.workflow_state = "pending_review"
            details = {"call_date": call.call_date.isoformat(),
                       "call_date_quality_status": call.data_quality_status,
                       "call_date_is_publication_proxy": date_proxy,
                       "call_date_proxy_reason": ("Podcast RSS publication timestamp; persisted RSS metadata "
                                                  "was missing" if any(
                                                      item["availability_basis"] == "call_date_publication_proxy"
                                                      for item in assessed_sources) else None),
                       "call_date_anomaly": date_anomaly,
                       "assessed_sources": assessed_sources,
                       "sources_after_call": late_sources,
                       "date_anomaly_source_ids": source_date_anomalies,
                       "signal_has_retrospective_warning": "retrospective_source_data" in signal.warnings}
            report["asof_checks"].append({"signal_id": signal.id, "call_id": signal.call_id,
                                          "status": status, **details})
            result_id = stable_id("asof_validation", signal.id)
            validation = db.get(ValidationResult, result_id)
            if validation is None:
                validation = ValidationResult(id=result_id, call_id=signal.call_id,
                                              signal_id=signal.id, check_name="source_asof_availability",
                                              status=status, details=details)
                db.add(validation)
            else:
                validation.status = status
                validation.details = details
        if args.returns_csv:
            with args.returns_csv.open(newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            horizons = [h for h in ALL_HORIZONS if rows and f"forward_return_{h}d" in rows[0]]
            if rows and "signal_id" not in rows[0] and "call_id" in rows[0]:
                # Per-call returns (build_call_returns.py): use each call's current signal here.
                current = {}
                for signal in stored_signals:
                    if signal.validation_status != "superseded":
                        current.setdefault(signal.call_id, []).append(signal.id)
                ambiguous = sorted(call_id for call_id, ids in current.items() if len(ids) > 1)
                if ambiguous:
                    raise ValueError(f"calls with more than one current signal: {', '.join(ambiguous)}")
                rows = [{**row, "signal_id": current[row["call_id"]][0]} for row in rows
                        if row["call_id"] in current]
                report["returns_rows_without_a_stored_signal"] = sum(
                    1 for row in csv.DictReader(args.returns_csv.open(encoding="utf-8-sig"))
                    if row["call_id"] not in current)
            if not rows or "signal_id" not in rows[0] or not horizons:
                raise ValueError("returns CSV must contain signal_id (or call_id) and at least one "
                                 f"forward_return_<N>d column for N in {', '.join(map(str, ALL_HORIZONS))}")
            review_path = None if args.no_call_review else (
                args.call_review or ROOT / "data/reference/call_metadata_review.csv")
            reviewed = load_call_review(review_path) if review_path is not None and review_path.is_file() else {}
            signal_by_id = {signal.id: signal for signal in stored_signals}
            normalized = []
            rejected_rows = 0
            excluded_by_review = []
            timing_rejected, unverified_included = [], []
            seen_calls = set()
            for row in rows:
                signal = signal_by_id.get(row["signal_id"])
                if signal is None:
                    raise ValueError(f"returns row references unknown signal_id: {row['signal_id']}")
                if signal.id not in asof_eligible_signal_ids:
                    rejected_rows += 1
                    continue
                review = reviewed.get(signal.call_id)
                if review is not None and not review.usable:
                    excluded_by_review.append({"call_id": signal.call_id, "status": review.status})
                    continue
                timing_status = (row.get("timing_status") or "").strip()
                if timing_status != "eligible":
                    if args.allow_unverified_timing and timing_status in ("", "legacy_unverified"):
                        unverified_included.append(signal.call_id)
                    else:
                        timing_rejected.append({"call_id": signal.call_id, "status": timing_status or "missing",
                                                "reasons": row.get("timing_reasons") or "no timing columns"})
                        continue
                call = db.get(EarningsCall, signal.call_id)
                if call.id in seen_calls:
                    raise ValueError(f"returns CSV contains multiple signal rows for call_id: {call.id}")
                seen_calls.add(call.id)
                features = {}
                for name, value in (signal.raw_features or {}).items():
                    try:
                        features[str(name)] = float(value) if value is not None else None
                    except (TypeError, ValueError):
                        features[str(name)] = None
                company = db.get(Company, call.company_id)
                official_day = (row.get("signal_date") or "").strip()
                item = {"signal_id": signal.id, "call_id": call.id,
                        "ticker": company.ticker if company else None,
                        "call_date": official_day or call.call_date.date().isoformat(), "features": features,
                        "research_score": signal.research_score,
                        "research_score_version": signal.research_score_version,
                        "research_score_config_hash": signal.config_hash,
                        "research_score_weights": signal.research_score_weights}
                for horizon in horizons:
                    item[f"forward_return_{horizon}d"] = _number(row.get(f"forward_return_{horizon}d"))
                    excess_key = f"forward_excess_return_{horizon}d"
                    if excess_key in row:
                        item[excess_key] = _number(row.get(excess_key))
                for control in ("announcement_reaction_return", "announcement_excess_reaction_return",
                                "eps_surprise"):
                    if control in row:
                        item[control] = _number(row.get(control))
                if review is not None:
                    item["call_review_status"] = review.status
                normalized.append(item)
            report["historical_research"] = evaluate_feature_dataset(normalized, args.train_fraction,
                                                                     use_controls=not args.no_controls)
            report["historical_research"]["rejected_non_asof_or_retrospective_rows"] = rejected_rows
            report["historical_research"]["excluded_by_call_review"] = excluded_by_review
            report["historical_research"]["excluded_by_timing"] = timing_rejected
            report["historical_research"]["unverified_timing_rows_included"] = unverified_included
            report["historical_research"]["horizons_in_returns_csv"] = horizons
            report["historical_research"]["eligible_calls_with_features"] = sum(bool(row["features"]) for row in normalized)
            report["historical_research"]["experimental_composite_score"] = (
                evaluate_experimental_composite_scores(normalized, args.train_fraction))
            if args.fit_model_horizon is not None:
                model = fit_ridge_feature_model(normalized, args.fit_model_horizon,
                                                ridge_alpha=args.ridge_alpha,
                                                minimum_observations=args.minimum_model_observations)
                model["config_sha256"] = sha256(json.dumps(config.model_dump(mode="json"),
                                                           sort_keys=True).encode()).hexdigest()
                model_digest = sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()[:12]
                model_path = ROOT / "data/models" / f"forward_return_{args.fit_model_horizon}d_{model_digest}.json"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model_path.write_text(json.dumps(model, indent=2, sort_keys=True), encoding="utf-8")
                report["historical_research"]["deployment_model_artifact"] = str(model_path)
                report["historical_research"]["deployment_model_training_count"] = model["training_observations"]
    for check in report["asof_checks"]:
        artifact_path = ROOT / "data/outputs" / f"{check['call_id']}_signal_{check['signal_id'][:12]}.json"
        try:
            check["signal_artifact_refreshed"] = refresh_signal_artifact(artifact_path, check)
        except (OSError, ValueError) as exc:
            check["signal_artifact_refreshed"] = False
            check["signal_artifact_refresh_error"] = str(exc)[:500]
    output = ROOT / "data/outputs" / "phase7_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"asof_checks": len(report["asof_checks"]),
                      "asof_failures": sum(item["status"] == "fail" for item in report["asof_checks"]),
                      "asof_warnings": sum(item["status"] == "warnings" for item in report["asof_checks"]),
                      "historical_research_status": (
                          report["historical_research"].get("status", "evaluated")
                          if isinstance(report["historical_research"], dict) else "not_evaluated"),
                      "artifact_path": str(output)}, indent=2))


if __name__ == "__main__":
    main()
