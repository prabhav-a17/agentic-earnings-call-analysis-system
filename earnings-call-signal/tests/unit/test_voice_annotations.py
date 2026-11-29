import json
from pathlib import Path
import wave

import numpy as np
import pytest

from earnings_signal.validation.voice_annotations import (
    BoundedRegressor,
    evaluate_call_heldout,
    load_annotated_clip_rows,
)


def write_clip(path: Path, frequency: float):
    rate = 16000
    samples = (np.sin(np.arange(rate * 2) * 2 * np.pi * frequency / rate) * 7000).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def json_file(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_load_merged_ratings_as_blinded_audio_only_training_rows(tmp_path):
    roots = []
    for call_index in range(3):
        root = tmp_path / f"batch_call{call_index}"
        roots.append(root)
        clips = []
        clip_key = {}
        ratings = []
        for clip_index in range(2):
            clip_id = f"clip_{call_index}_{clip_index}"
            filename = f"{clip_id}.wav"
            clips.append({"clip_id": clip_id, "audio_file": filename})
            write_clip(root / "clips" / filename, 180 + call_index * 30 + clip_index * 20)
            clip_key[clip_id] = {"call_id": f"call_{call_index}", "speaker_code": "voice_1",
                                 "start_time": clip_index * 2, "end_time": (clip_index + 1) * 2}
            ratings.extend([{"annotator_code": f"rater_{rater}", "clip_id": clip_id,
                             "rating": 2 + clip_index, "audio_quality": "good"}
                            for rater in range(3)])
        json_file(root / "batch.json", {"batch_id": root.name, "clips": clips})
        json_file(root / "private_key.json", {"batch_id": root.name, "clip_key": clip_key})
        json_file(root / "merged_ratings.json", {"individual_ratings": ratings})
    rows, summary = load_annotated_clip_rows(roots)
    assert len(rows) == 6
    assert summary["included_call_count"] == 3
    assert rows[0]["target_mean_uncertainty"] == pytest.approx(2.0)
    assert rows[0]["rater_count"] == 3
    assert "speaker_code" not in rows[0]
    assert "speaker_group" not in rows[0]
    assert "words_per_minute" not in rows[0]["features"]


def test_voice_model_validation_holds_out_whole_calls():
    rows = [{"call_id": f"call_{call}", "target_mean_uncertainty": float(2 + clip / 3),
             "features": {"pitch_mean": float(180 + call * 20 + clip * 2),
                          "rms_energy": float(0.1 + clip * 0.02)}}
            for call in range(3) for clip in range(3)]
    report = evaluate_call_heldout(rows, maximum_folds=3)
    assert report["status"] == "evaluated"
    assert report["fold_count"] == 3
    for fold in report["folds"]:
        assert len(fold["test_call_ids"]) == 1
        assert fold["train_call_count"] == 2
    assert report["out_of_fold_mae"] is not None
    assert report["out_of_fold_calibration"]["mean_observed_rating"] == pytest.approx(
        np.mean([row["target_mean_uncertainty"] for row in rows])
    )
    assert len(report["mean_call_mae_improvement_95_ci"]) == 2


def test_call_heldout_validation_refuses_too_few_calls():
    rows = [{"call_id": "one", "target_mean_uncertainty": 3.0,
             "features": {"pitch_mean": 200.0}}]
    report = evaluate_call_heldout(rows)
    assert report["status"] == "insufficient_calls"


def test_annotation_training_refuses_mixed_rubric_versions(tmp_path):
    roots = []
    for call_index, protocol in enumerate(("vocal_delivery_uncertainty_v1", "legacy_unknown")):
        root = tmp_path / f"batch_protocol_{call_index}"
        roots.append(root)
        clip_id = f"clip_{call_index}"
        write_clip(root / "clips" / f"{clip_id}.wav", 190 + call_index * 20)
        json_file(root / "batch.json", {
            "batch_id": root.name, "annotation_protocol_version": protocol,
            "clips": [{"clip_id": clip_id, "audio_file": f"{clip_id}.wav"}],
        })
        json_file(root / "private_key.json", {
            "batch_id": root.name,
            "clip_key": {clip_id: {"call_id": f"call_{call_index}", "speaker_code": "voice_1"}},
        })
        json_file(root / "merged_ratings.json", {
            "individual_ratings": [
                {"annotator_code": f"rater_{rater}", "clip_id": clip_id,
                 "rating": 3, "audio_quality": "good"}
                for rater in range(3)
            ]
        })
    with pytest.raises(ValueError, match="different annotation protocol versions"):
        load_annotated_clip_rows(roots)


def test_call_heldout_baseline_weights_each_training_call_equally():
    rows = ([{"call_id": "call_0", "target_mean_uncertainty": 1.0,
              "features": {"pitch_mean": 180.0}}] +
            [{"call_id": "call_1", "target_mean_uncertainty": 5.0,
              "features": {"pitch_mean": 200.0 + index}} for index in range(5)] +
            [{"call_id": "call_2", "target_mean_uncertainty": 5.0,
              "features": {"pitch_mean": 240.0 + index}} for index in range(2)])
    report = evaluate_call_heldout(rows, maximum_folds=3)
    held_out = next(row for row in report["per_call"] if row["call_id"] == "call_2")
    assert held_out["training_mean_baseline_mae"] == pytest.approx(2.0)


def test_bounded_regressor_clips_predictions_to_rating_scale():
    class OutOfRangeEstimator:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.asarray([-10.0, 3.0, 12.0])

    model = BoundedRegressor(OutOfRangeEstimator()).fit(np.zeros((3, 1)), np.ones(3))
    assert model.predict(np.zeros((3, 1))).tolist() == [1.0, 3.0, 5.0]


def test_bounded_regressor_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="lower prediction bound"):
        BoundedRegressor(object(), lower=5.0, upper=1.0)
