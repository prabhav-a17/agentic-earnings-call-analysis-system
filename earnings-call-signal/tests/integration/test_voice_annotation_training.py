"""End-to-end test for the human-rated call-clip training command."""

import importlib.util
import csv
import json
from pathlib import Path
import sys
import wave

import numpy as np
import joblib


ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    path = ROOT / "scripts/train_annotated_voice_uncertainty.py"
    spec = importlib.util.spec_from_file_location("train_annotated_voice_uncertainty", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_clip(path: Path, frequency: float):
    rate = 16000
    samples = (np.sin(np.arange(rate * 2) * 2 * np.pi * frequency / rate) * 7000).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def test_training_cli_builds_call_heldout_report_and_research_model(tmp_path, monkeypatch, capsys):
    module = _load_script()
    monkeypatch.setattr(module, "ROOT", tmp_path)
    annotation_root = tmp_path / "data/processed/voice_annotation_batches"
    batch_ids = []
    for call_index in range(5):
        batch_id = f"batch_call_{call_index}"
        batch_ids.append(batch_id)
        batch_root = annotation_root / batch_id
        clip_id = f"clip_{call_index}"
        filename = f"{clip_id}.wav"
        _write_clip(batch_root / "clips" / filename, 180 + call_index * 25)
        _json(batch_root / "batch.json", {"batch_id": batch_id, "clip_count": 1,
                                            "clips": [{"clip_id": clip_id, "audio_file": filename}]})
        _json(batch_root / "private_key.json", {"batch_id": batch_id,
                                                   "clip_key": {clip_id: {"call_id": f"call_{call_index}",
                                                                          "speaker_code": "voice_1"}}})
        _json(batch_root / "merged_ratings.json", {"individual_ratings": [
            {"annotator_code": f"rater_{rater}", "clip_id": clip_id,
             "rating": min(5, 2 + call_index // 2), "audio_quality": "good"}
            for rater in range(3)]})
    monkeypatch.setattr(sys, "argv", ["train_annotated_voice_uncertainty.py",
                                       *sum((["--batch-id", batch_id] for batch_id in batch_ids), []),
                                       "--fit-final"])

    module.main()

    result = json.loads(capsys.readouterr().out)
    output_dir = Path(result["output_dir"])
    report = json.loads((output_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert result["evaluation_status"] == "evaluated"
    assert result["call_count"] == 5
    assert report["evaluation"]["fold_count"] == 5
    assert Path(result["model_path"]).is_file()
    csv_text = (output_dir / "annotated_clips.csv").read_text(encoding="utf-8")
    assert "speaker_code" not in csv_text
    assert "voice_1" not in csv_text
    artifact = joblib.load(result["model_path"])
    assert artifact["prediction_bounds"] == [1.0, 5.0]
    feature_names = artifact["feature_names"]
    prediction_matrix = []
    for row in csv.DictReader(csv_text.splitlines()):
        prediction_matrix.append([float(row[name]) if row[name] else np.nan for name in feature_names])
    predictions = artifact["model"].predict(np.asarray(prediction_matrix, dtype=float))
    assert np.all(predictions >= 1.0)
    assert np.all(predictions <= 5.0)
