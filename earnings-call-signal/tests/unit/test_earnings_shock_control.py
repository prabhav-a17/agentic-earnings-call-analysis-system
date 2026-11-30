from datetime import date, timedelta

import numpy as np

from earnings_signal.validation.research import (default_controls, evaluate_feature_dataset,
                                                  evaluate_feature_model, horizons_present)


def _rows(feature_effect: float, seed: int = 0, count: int = 48) -> list[dict]:
    """Synthetic calls: the 5-day return follows the announcement reaction; the
    feature adds information only when feature_effect is non-zero."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        reaction = rng.normal(0, 0.05)
        evasiveness = rng.normal()
        drift = 0.6 * reaction + feature_effect * evasiveness + rng.normal(0, 0.002)
        rows.append({"call_date": (date(2014, 1, 15) + timedelta(days=91 * i)).isoformat(),
                     "features": {"linguistic_evasiveness": evasiveness},
                     "announcement_reaction_return": reaction, "forward_return_5d": drift,
                     "forward_return_1d": rng.normal(0, 0.01)})
    return rows


def test_controls_are_chosen_from_the_columns_not_the_results():
    rows = _rows(0.0)
    assert horizons_present(rows) == (1, 5)
    assert set(default_controls(rows).values()) == {"announcement_reaction_return"}
    assert default_controls(rows, "forward_excess_return") == {}
    assert default_controls([{"forward_return_30d": 0.1}]) == {}
    assert horizons_present([{"forward_return_30d": 0.1}]) == (30,)


def test_feature_with_no_extra_information_does_not_beat_the_control():
    result = evaluate_feature_model(_rows(0.0), 5, control_key="announcement_reaction_return")
    assert result["control"] == "announcement_reaction_return"
    assert result["mae_improvement_vs_control"] < 0.05
    # The control alone already beats the plain mean, because drift follows day one here.
    assert result["control_only_mae"] < result["mean_baseline_mae"]


def test_feature_with_real_information_beats_the_control():
    result = evaluate_feature_model(_rows(0.02), 5, control_key="announcement_reaction_return")
    assert result["mae_improvement_vs_control"] > 0.3
    assert "__control__:announcement_reaction_return" in result["feature_names"]


def test_dataset_report_names_the_controls_it_used():
    report = evaluate_feature_dataset(_rows(0.0))
    assert report["controls"]["raw_return"]["5"] == "announcement_reaction_return"
    linguistic = report["outcomes"]["raw_return"]["linguistic_only"]
    assert [item["horizon_days"] for item in linguistic] == [1, 5]
    assert {item["control"] for item in linguistic} == {"announcement_reaction_return"}
    plain = evaluate_feature_dataset(_rows(0.0), use_controls=False)
    assert plain["outcomes"]["raw_return"]["linguistic_only"][1]["control"] is None
