from datetime import date, datetime, timezone

import numpy as np
import pytest

from earnings_signal.validation.research import (assert_asof_eligible, chronological_split,
                                                  _moving_block_bootstrap_correlations,
                                                  _moving_block_bootstrap_interval,
                                                  benjamini_hochberg,
                                                  evaluate_experimental_composite_scores,
                                                  evaluate_dataset, evaluate_feature_dataset,
                                                  evaluate_feature_model, evaluate_horizon,
                                                  source_available_at)


def test_asof_check_rejects_late_sources():
    assert_asof_eligible(date(2025, 1, 1), date(2025, 1, 1))
    with pytest.raises(ValueError, match="future-data leakage"):
        assert_asof_eligible(date(2025, 1, 1), date(2025, 1, 2))
    with pytest.raises(ValueError, match="future-data leakage"):
        assert_asof_eligible(datetime(2025, 1, 1, 15), datetime(2025, 1, 1, 16))


def test_benjamini_hochberg_adjusts_multiple_tests_and_preserves_missing_values():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, None])
    assert adjusted[:3] == pytest.approx([0.03, 0.04, 0.04])
    assert adjusted[3] is None
    assert benjamini_hochberg([None, None]) == [None, None]


def test_rss_publication_timestamp_is_used_as_availability_not_local_download_time():
    collected = datetime(2026, 11, 26, 12, tzinfo=timezone.utc)
    published = datetime(2026, 8, 26, 21, tzinfo=timezone.utc)
    assert source_available_at("podscan_rss_castify_media", collected,
                               {"rss_published_at": published.isoformat()}) == published
    assert source_available_at("local_file", collected,
                               {"rss_published_at": published.isoformat()}) == collected


def test_podcast_call_date_can_fallback_as_explicit_publication_proxy():
    collected = datetime(2026, 11, 26, 12, tzinfo=timezone.utc)
    published = datetime(2026, 8, 26, 21, tzinfo=timezone.utc)
    assert source_available_at("podscan_rss_castify_media", collected, {}, published) == published
    assert source_available_at("local_file", collected, {}, published) == collected


def test_chronological_split_does_not_shuffle():
    rows = [{"call_date": f"2025-0{month}-01"} for month in (3, 1, 2, 4)]
    train, test = chronological_split(rows, 0.5)
    assert [r["call_date"] for r in train] == ["2025-01-01", "2025-02-01"]
    assert [r["call_date"] for r in test] == ["2025-03-01", "2025-04-01"]


def test_chronological_split_keeps_same_day_calls_together():
    rows = [{"call_date": "2025-01-01", "call_id": "a"},
            {"call_date": "2025-01-01", "call_id": "b"},
            {"call_date": "2025-02-01", "call_id": "c"},
            {"call_date": "2025-03-01", "call_id": "d"}]
    train, test = chronological_split(rows, train_fraction=0.5)
    assert {row["call_date"] for row in train} == {"2025-01-01"}
    assert {row["call_date"] for row in test} == {"2025-02-01", "2025-03-01"}
    assert {row["call_id"] for row in train} == {"a", "b"}


def test_small_holdout_reports_limit_instead_of_claiming_performance():
    rows = [{"call_date": f"2025-0{month}-01", "composite_score": float(month),
             "forward_return_30d": float(month - 3)} for month in (1, 2, 3, 4)]
    result = evaluate_horizon(rows, 30, train_fraction=0.5)
    assert result["out_of_sample_size"] == 2
    assert result["purged_train_rows"] == 1
    assert result["pearson_correlation"] is None
    assert result["limitations"]


def test_feature_holdout_reports_uncertainty_and_significance():
    rows = [{"call_date": date(2020 + (month - 1) // 12, (month - 1) % 12 + 1, 1).isoformat(),
             "call_id": f"call-{month}",
             "features": {"linguistic_evasiveness": month / 100},
             "forward_return_30d": month / 1000}
            for month in range(1, 25)]
    result = evaluate_feature_model(rows, 30, train_fraction=0.7)
    assert result["out_of_sample_size"] >= 3
    assert result["out_of_sample_date_count"] >= 3
    assert result["pearson_p_value"] is not None
    assert result["spearman_p_value"] is not None
    assert result["correlation_inference_method"] == "centered_moving_block_bootstrap_by_event_date"
    assert result["correlation_bootstrap_replications"] >= 100
    assert result["pearson_confidence_interval_95"] is not None
    interval = result["mae_improvement_95_ci"]
    assert interval is not None and len(interval) == 2 and interval[0] <= interval[1]
    assert result["mae_improvement_ci_method"] == "moving_block_bootstrap_by_event_date"
    assert result["mae_improvement_ci_block_event_dates"] == 1


def test_event_date_bootstrap_uses_contiguous_blocks_for_overlapping_horizons():
    rows = [{"call_date": day, "composite_score": float(index),
             "forward_return_90d": float(index * 0.1)}
            for index, day in enumerate(("2025-01-01", "2025-01-31", "2025-03-02",
                                         "2025-04-01", "2025-05-01", "2025-05-31",
                                         "2025-06-30", "2025-07-30", "2025-08-29", "2025-09-28"))]
    result = evaluate_horizon(rows, 90, train_fraction=0.5)
    assert result["confidence_interval_method"] == "moving_block_bootstrap_by_event_date"
    assert result["confidence_interval_block_event_dates"] == 3
    assert result["confidence_interval_95"] is not None
    assert result["correlation_inference_method"] == "centered_moving_block_bootstrap_by_event_date"
    assert result["pearson_p_value"] is not None
    assert result["spearman_p_value"] is not None


def test_bootstrap_withholds_inference_when_horizon_blocks_leave_too_few_resamples():
    dates = ["2025-01-01", "2025-01-31", "2025-03-02"]
    values = np.asarray([1.0, 2.0, 3.0])
    interval, block_length = _moving_block_bootstrap_interval(values, dates, 90)
    correlations = _moving_block_bootstrap_correlations(values, values, dates, 90)
    assert interval is None
    assert block_length == 3
    assert correlations["pearson_ci"] is None
    assert correlations["pearson_p"] is None
    assert correlations["replications"] == 0

    rows = [{"call_date": day, "composite_score": float(index),
             "forward_return_90d": float(index * 2)}
            for index, day in enumerate(("2024-10-03", "2024-11-02", "2024-12-02",
                                         *dates))]
    result = evaluate_horizon(rows, 90, train_fraction=0.5)
    assert result["confidence_interval_95"] is None
    assert result["pearson_p_value"] is None
    assert result["correlation_bootstrap_replications"] == 0
    assert any("distinct contiguous event-date blocks" in item
               for item in result["limitations"])
    assert result["classification_accuracy"] is None
    assert result["majority_class_baseline_accuracy"] is None


def test_feature_evaluation_reports_missing_labels_and_imputed_features():
    rows = []
    for month in range(1, 37):
        day = date(2020 + (month - 1) // 12, (month - 1) % 12 + 1, 1).isoformat()
        rows.append({"call_date": day, "features": {"hedging": month / 100},
                     "forward_return_30d": None if month == 1 else month / 1000})
    for row in rows:
        if row["call_date"] >= "2021-12-01":
            row["features"]["hedging"] = None
    result = evaluate_feature_model(rows, 30, train_fraction=0.7)
    assert result["missing_outcome_observations"] == 1
    assert result["missing_feature_values"]["out_of_sample"]["hedging"] > 0
    assert result["rows_with_missing_features"]["out_of_sample"] > 0


def test_feature_dataset_evaluates_market_excess_returns_separately():
    rows = [{"call_date": date(2020 + (month - 1) // 12, (month - 1) % 12 + 1, 1).isoformat(),
             "features": {"hedging": month / 100}, "forward_return_30d": month / 1000,
             "forward_excess_return_30d": month / 2000}
            for month in range(1, 25)]
    report = evaluate_feature_dataset(rows)
    assert "raw_return" in report["outcomes"]
    assert "benchmark_excess_return" in report["outcomes"]
    assert report["outcomes"]["benchmark_excess_return"]["combined"][0]["sample_size"] == 24
    method_report = report["outcomes"]["raw_return"]["combined"][0]
    assert "pearson_fdr_q_value" in method_report
    assert "spearman_fdr_q_value" in method_report


def test_experimental_composite_score_is_evaluated_separately_by_version():
    rows = [{"call_date": date(2018 + (month - 1) // 12, (month - 1) % 12 + 1, 1).isoformat(),
             "call_id": f"call-{month}", "research_score_version": "candidate-v1",
             "research_score": month / 100,
             **{f"forward_return_{horizon}d": month / (horizon * 1000) for horizon in (30, 60, 90)}}
            for month in range(1, 37)]
    rows[0]["research_score"] = None
    report = evaluate_experimental_composite_scores(rows, train_fraction=0.7)
    assert report["scores_are_experimental_not_released_signals"] is True
    version = report["score_versions"]["candidate-v1"]
    assert version["observation_count"] == 36
    assert version["candidate_score_count"] == 35
    assert len(version["horizons"]) == 3
    assert all(item["missing_observations"] >= 1 for item in version["horizons"])
    assert all("pearson_fdr_q_value" in item and "spearman_fdr_q_value" in item
               for item in version["horizons"])
    changed_config = [{**row, "research_score_config_hash": "different-config"}
                      for row in rows[:12]]
    combined = evaluate_experimental_composite_scores(rows + changed_config)
    assert set(combined["score_versions"]) == {
        "candidate-v1", "candidate-v1@different-co"}

    changing_weights = [{**row, "research_score_weights": {"hedging": 1.0}}
                        if index % 2 == 0 else
                        {**row, "research_score_weights": {"directness": 1.0}}
                        for index, row in enumerate(rows)]
    weight_report = evaluate_experimental_composite_scores(changing_weights)
    variants = weight_report["score_versions"]["candidate-v1"]["effective_feature_weight_variants"]
    assert variants == [
        {"weights": {"directness": 1.0}, "call_count": 18},
        {"weights": {"hedging": 1.0}, "call_count": 18},
    ]


def test_base_signal_dataset_reports_q_values_for_multiple_horizons():
    rows = [{"call_date": date(2018 + (month - 1) // 12, (month - 1) % 12 + 1, 1).isoformat(),
             "composite_score": month / 100,
             **{f"forward_return_{horizon}d": month / (horizon * 1000)
                for horizon in (30, 60, 90)}}
            for month in range(1, 37)]
    report = evaluate_dataset(rows, train_fraction=0.7)
    assert report["method"] == "chronological_holdout_v5_event_date_block_bootstrap_fdr"
    assert all("pearson_fdr_q_value" in row and "spearman_fdr_q_value" in row
               for row in report["horizons"])
