from pathlib import Path

import pytest

from earnings_signal.config import load_config
from earnings_signal.schemas import TranscriptSegmentSchema


ROOT = Path(__file__).resolve().parents[2]


def test_configuration_loads_and_weights_sum_to_one():
    config = load_config(ROOT / "configs" / "signal_config.yaml")
    assert sum(config.signal.weights.values()) == pytest.approx(1.0)
    assert config.signal.thresholds.positive < config.signal.thresholds.negative
    assert config.baseline.minimum_observations >= 2
    assert config.processing.max_retries >= 0


def test_configuration_rejects_invalid_weights(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("signal:\n  weights: {hedging: 0.4}\n  thresholds: {positive: -0.5, negative: 0.5}\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_segment_schema_rejects_reversed_timestamps():
    with pytest.raises(ValueError):
        TranscriptSegmentSchema(id="s1", call_id="c1", segment_type="unknown", start_time=2, end_time=1, text="Example", source="test")
