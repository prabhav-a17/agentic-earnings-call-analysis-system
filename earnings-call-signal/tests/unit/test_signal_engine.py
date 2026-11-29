from earnings_signal.signals.engine import baseline_quality_allows_zscore, build_signal


WEIGHTS = {"linguistic_evasiveness": 0.25, "hedging": 0.2,
           "unanswered_questions": 0.2, "contradiction": 0.2,
           "acoustic_deviation": 0.15}


def test_no_eligible_history_is_reported_as_unavailable():
    result = build_signal([], [], [], WEIGHTS, -0.5, 0.5)
    assert result["status"] == "unavailable"
    assert result["composite_score"] is None
    assert result["direction"] == "neutral"
    assert "no_usable_features" in result["warnings"]


def test_signal_renormalizes_only_available_research_inputs():
    result = build_signal([{"feature_name": "linguistic:hedging", "z_score": 1.0}],
                          [], [], WEIGHTS, -0.5, 0.5)
    assert result["status"] == "research_only"
    assert result["composite_score"] == 0.5
    assert result["feature_weights"] == {"hedging": 1.0}
    assert "missing_feature:acoustic_deviation" in result["warnings"]


def test_unverified_or_incomparable_baselines_cannot_enter_signal():
    for quality_flag in ("role_changed", "speaker_identity_unverified",
                         "audio_quality_changed", "retrospective_source"):
        assert baseline_quality_allows_zscore(quality_flag) is False
    assert baseline_quality_allows_zscore("ok") is True
    assert baseline_quality_allows_zscore(None) is True
