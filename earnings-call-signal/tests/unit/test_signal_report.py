import json

from earnings_signal.reports.signal_report import refresh_signal_artifact, render_markdown


def test_signal_report_renders_decision_context_and_evidence():
    markdown = render_markdown({
        "company": "Example Corp", "ticker": "EX", "quarter": "FY2026Q1",
        "call_date": "2026-01-20", "direction": "unavailable", "composite_score": None,
        "confidence": None, "validation_status": "warnings", "human_review_status": "needs_more_evidence",
        "raw_features": {"hedging": 0.4}, "standardized_features": {"hedging": 0.2},
        "feature_weights": {"hedging": 1.0}, "top_contributors": [],
        "evidence": [{"speaker": "CEO", "quote": "We saw stable demand.",
                      "start_time": 12.5, "end_time": 15.0, "quality_flag": "verified"}],
        "warnings": ["call_date_unverified"], "model_version": "test-v1",
        "baseline_version": "base-v1", "config_sha256": "abc123",
        "research_prediction": {"status": "research_only_unvalidated_for_live_use",
                                "horizon_days": 90, "predicted_forward_return": 0.03,
                                "direction": "positive", "warnings": ["human_review_required"]},
    })
    assert "Example Corp (EX)" in markdown
    assert "**Signal direction:** unavailable" in markdown
    assert "We saw stable demand." in markdown
    assert "00:12.5–00:15.0" in markdown
    assert "call_date_unverified" in markdown
    assert "research-only" in markdown.lower()
    assert "no portfolio or execution action" in markdown.lower()


def test_report_handles_missing_evidence_and_features():
    markdown = render_markdown({"company": "Example", "ticker": "EX", "warnings": []})
    assert "No evidence spans were stored" in markdown
    assert "No feature values were stored" in markdown


def test_asof_validation_refresh_is_reproducible_and_can_recover(tmp_path):
    artifact = tmp_path / "signal.json"
    artifact.write_text(json.dumps({"validation_status": "warnings",
                                    "warnings": ["voice_uncertainty_not_calibrated"],
                                    "evidence": []}), encoding="utf-8")
    failure = {"status": "fail", "call_date_quality_status": "ok",
               "call_date_is_publication_proxy": False,
               "sources_after_call": [{"provider": "local_file",
                                        "assessed_available_at": "2026-11-01T00:00:00+00:00",
                                        "source_id": "source-late"}]}
    assert refresh_signal_artifact(artifact, failure)
    failed_report = json.loads(artifact.read_text(encoding="utf-8"))
    assert failed_report["validation_status"] == "fail"
    assert "asof_source_availability_failed" in failed_report["warnings"]
    markdown = artifact.with_suffix(".md").read_text(encoding="utf-8")
    assert "source-late" in markdown

    passed = {"status": "pass", "call_date_quality_status": "ok",
              "call_date_is_publication_proxy": False, "sources_after_call": []}
    assert refresh_signal_artifact(artifact, passed)
    passed_report = json.loads(artifact.read_text(encoding="utf-8"))
    assert passed_report["validation_status"] == "warnings"
    assert passed_report["warnings"] == ["voice_uncertainty_not_calibrated"]
