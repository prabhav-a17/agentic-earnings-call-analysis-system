"""Human-readable rendering for stored, review-only signal artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _timestamp(seconds: Any) -> str:
    try:
        value = max(0.0, float(seconds))
    except (TypeError, ValueError):
        return "unknown"
    minutes, remainder = divmod(value, 60)
    return f"{int(minutes):02d}:{remainder:04.1f}"


def _number(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "unavailable"


def render_markdown(report: dict[str, Any]) -> str:
    """Render a generated-signal JSON object without inventing missing values."""
    company = report.get("company") or "Unknown company"
    ticker = report.get("ticker") or "Unknown ticker"
    lines = [f"# Earnings-call research report: {company} ({ticker})", ""]
    lines.extend([
        f"- **Quarter:** {report.get('quarter') or 'unknown'}",
        f"- **Call date:** {report.get('call_date') or 'unknown'}",
        f"- **Signal direction:** {report.get('direction') or 'unavailable'}",
        f"- **Composite score:** {_number(report.get('composite_score'))}",
        f"- **Confidence:** {_number(report.get('confidence'))}",
        f"- **Validation:** {report.get('validation_status') or 'not evaluated'}",
        f"- **Human review:** {report.get('human_review_status') or 'pending'}",
        f"- **Call ID:** {report.get('call_id') or 'unknown'}",
        "",
        "> Research support only. This report does not determine investment suitability and makes no portfolio or execution action.",
        "",
        "## Feature values",
    ])

    if "research_score" in report:
        lines.extend(["", "## Experimental composite score",
                      f"- **Score:** {_number(report.get('research_score'))}",
                      f"- **Version:** {report.get('research_score_version') or 'unknown'}",
                      f"- **Sign convention:** {report.get('sign_convention') or 'not recorded'}",
                      "- **Status:** Experimental; used for offline evaluation only. It is not the released signal."])
        weights = report.get("research_score_weights") or {}
        if weights:
            lines.extend(["- **Feature weights:** " + ", ".join(
                f"{name}={_number(value)}" for name, value in sorted(weights.items()))])

    asof = report.get("asof_validation")
    if asof:
        lines.extend(["", "## As-of source availability",
                      f"- **Status:** {asof.get('status') or 'not evaluated'}",
                      f"- **Call date quality:** {asof.get('call_date_quality_status') or 'unknown'}",
                      f"- **Call date is a publication-date proxy:** {bool(asof.get('call_date_is_publication_proxy'))}"])
        late_sources = asof.get("sources_after_call") or []
        if late_sources:
            lines.append("- **Sources first available after the call date:**")
            lines.extend(f"  - {item.get('provider') or 'unknown provider'}: "
                         f"{item.get('assessed_available_at') or 'unknown time'} "
                         f"(source {item.get('source_id') or 'unknown'})"
                         for item in late_sources)
        if asof.get("date_anomaly_source_ids"):
            lines.append("- **Sources with date anomalies:** " +
                         ", ".join(asof["date_anomaly_source_ids"]))

    raw = report.get("raw_features") or {}
    standardized = report.get("standardized_features") or {}
    weights = report.get("feature_weights") or {}
    if not raw and not standardized:
        lines.append("No feature values were stored.")
    else:
        lines.extend(["| Feature | Raw value | Standardized | Weight |", "|---|---:|---:|---:|"])
        for name in sorted(set(raw) | set(standardized) | set(weights)):
            lines.append(f"| {name} | {_number(raw.get(name))} | "
                         f"{_number(standardized.get(name))} | {_number(weights.get(name))} |")

    lines.extend(["", "## Main contributing features"])
    contributors = report.get("top_contributors") or []
    if contributors:
        for item in contributors:
            lines.append(f"- **{item.get('feature', 'unknown')}** — contribution "
                         f"{_number(item.get('weighted_contribution'))}; raw value {_number(item.get('value'))}; "
                         f"weight {_number(item.get('weight'))}.")
    else:
        lines.append("No ranked contributors were available.")

    lines.extend(["", "## Evidence"])
    evidence = report.get("evidence") or []
    if evidence:
        for item in evidence:
            start, end = item.get("start_time"), item.get("end_time")
            if start is None and end is None:
                timestamp = "timestamp unavailable"
            else:
                timestamp = f"{_timestamp(start)}–{_timestamp(end)}"
            quote = str(item.get("quote") or "").replace("\n", " ").strip()
            lines.append(f"- **{item.get('speaker') or 'Unknown speaker'}** ({timestamp}; "
                         f"quality: {item.get('quality_flag') or 'unknown'}): “{quote}”")
    else:
        lines.append("No evidence spans were stored.")

    prediction = report.get("research_prediction")
    if prediction:
        lines.extend(["", "## Exploratory forward-return estimate",
                      "This is a research-only offline estimate. It is not the validated company signal.",
                      f"- **Horizon:** {prediction.get('horizon_days', 'unknown')} days",
                      f"- **Predicted forward return:** {_number(prediction.get('predicted_forward_return'))}",
                      f"- **Estimated direction:** {prediction.get('direction') or 'unavailable'}",
                      f"- **Model:** {prediction.get('model_version') or 'unknown'}",
                      f"- **Training observations:** {prediction.get('training_observations', 'unknown')}"])

    warnings = report.get("warnings") or []
    prediction_warnings = prediction.get("warnings", []) if prediction else []
    lines.extend(["", "## Data-quality and validation warnings"])
    if warnings or prediction_warnings:
        lines.extend(f"- {warning}" for warning in dict.fromkeys(warnings + prediction_warnings))
    else:
        lines.append("No warnings were recorded; this does not imply that the signal is correct.")

    lines.extend(["", "## Reproducibility", "",
                  f"- **Signal model:** {report.get('model_version') or 'unknown'}",
                  f"- **Baseline version:** {report.get('baseline_version') or 'unknown'}",
                  f"- **Configuration SHA-256:** {report.get('config_sha256') or 'unknown'}",
                  f"- **Signal ID:** {report.get('signal_id') or 'unknown'}", ""])
    return "\n".join(lines)


def refresh_signal_artifact(json_path: Path, asof_validation: dict) -> bool:
    """Attach final source-availability validation and refresh its Markdown report."""
    json_path = Path(json_path)
    if not json_path.is_file():
        return False
    report = json.loads(json_path.read_text(encoding="utf-8"))
    signal_status = report.get("signal_validation_status", report.get("validation_status"))
    report.setdefault("signal_validation_status", signal_status)
    signal_warnings = report.get("signal_validation_warnings", report.get("warnings") or [])
    report.setdefault("signal_validation_warnings", signal_warnings)
    report["asof_validation"] = asof_validation
    warnings = list(signal_warnings)
    if asof_validation.get("status") == "fail":
        report["validation_status"] = "fail"
        warnings.append("asof_source_availability_failed")
    elif asof_validation.get("status") == "warnings":
        report["validation_status"] = "warnings"
        warnings.append("asof_availability_uses_publication_date_proxy")
    else:
        report["validation_status"] = signal_status or "passed"
    report["warnings"] = list(dict.fromkeys(warnings))
    markdown_path = json_path.with_suffix(".md")
    json_tmp = json_path.with_suffix(json_path.suffix + ".tmp")
    markdown_tmp = markdown_path.with_suffix(markdown_path.suffix + ".tmp")
    json_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_tmp.write_text(render_markdown(report), encoding="utf-8")
    os.replace(json_tmp, json_path)
    os.replace(markdown_tmp, markdown_path)
    return True
