"""Offline annotation merging and agreement report integration tests."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script():
    path = ROOT / "scripts/merge_voice_annotations.py"
    spec = importlib.util.spec_from_file_location("merge_voice_annotations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_merge_creates_rating_missingness_and_weighted_agreement_reports(tmp_path, monkeypatch):
    module = _load_script()
    batch_id = "batch_test123"
    batch_root = tmp_path / "data/processed/voice_annotation_batches" / batch_id
    batch_root.mkdir(parents=True)
    clips = [{"clip_id": f"clip_{index}"} for index in range(3)]
    _write_json(batch_root / "batch.json", {"batch_id": batch_id, "clips": clips,
                                              "annotation_protocol_version": "vocal_delivery_uncertainty_v1"})
    first = tmp_path / "reviewer_a.json"
    second = tmp_path / "reviewer_b.json"
    _write_json(first, {"batch_id": batch_id, "annotator_code": "reviewer_a",
                        "ratings": [{"clip_id": f"clip_{index}", "rating": value,
                                     "audio_quality": "good"}
                                    for index, value in enumerate([1, 2, 3])]})
    _write_json(second, {"batch_id": batch_id, "annotator_code": "reviewer_b",
                         "ratings": [{"clip_id": f"clip_{index}", "rating": value,
                                      "audio_quality": "good"}
                                     for index, value in enumerate([1, 3, 3])]})
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["merge_voice_annotations.py", "--batch-id", batch_id,
                                      "--ratings-file", str(first), "--ratings-file", str(second)])
    module.main()

    report = json.loads((batch_root / "interrater_report.json").read_text())
    merged = json.loads((batch_root / "merged_ratings.json").read_text())
    assert report["rating_distribution"]["usable_rating_count"] == 6
    assert report["annotation_protocol_version"] == "vocal_delivery_uncertainty_v1"
    assert report["mean_pairwise_quadratic_weighted_kappa"] is not None
    assert report["pairwise_agreement"][0]["quadratic_weighted_kappa"] is not None
    assert report["coverage"]["clips_meeting_minimum"] == 0
    assert report["coverage"]["clips_below_minimum"] == [f"clip_{index}" for index in range(3)]
    assert report["coverage"]["meets_planned_pilot_coverage"] is False
    assert any("at least 3 independent reviewers" in warning
               for warning in report["coverage_warnings"])
    assert merged["clip_summaries"][0]["rater_count"] == 2
    assert merged["clip_summaries"][0]["missing_submission_count"] == 0
    assert (batch_root / "merged_ratings.csv").is_file()


def test_merge_reports_incomplete_per_clip_reviewer_coverage(tmp_path, monkeypatch):
    module = _load_script()
    batch_id = "batch_coverage1"
    batch_root = tmp_path / "data/processed/voice_annotation_batches" / batch_id
    batch_root.mkdir(parents=True)
    clips = [{"clip_id": f"clip_{index}"} for index in range(3)]
    _write_json(batch_root / "batch.json", {"batch_id": batch_id, "clips": clips})
    submissions = []
    for reviewer in ("reviewer_a", "reviewer_b", "reviewer_c"):
        path = tmp_path / f"{reviewer}.json"
        _write_json(path, {"batch_id": batch_id, "annotator_code": reviewer,
                           "ratings": [{"clip_id": "clip_0", "rating": 3,
                                        "audio_quality": "good"}]})
        submissions.extend(["--ratings-file", str(path)])
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["merge_voice_annotations.py", "--batch-id", batch_id,
                                      *submissions])
    module.main()

    report = json.loads((batch_root / "interrater_report.json").read_text())
    assert report["coverage"]["clips_meeting_minimum"] == 1
    assert report["coverage"]["clips_below_minimum"] == ["clip_1", "clip_2"]
    assert report["coverage"]["meets_planned_pilot_coverage"] is False


def test_merge_rejects_duplicate_rater_clip_submissions(tmp_path, monkeypatch):
    module = _load_script()
    batch_id = "batch_test456"
    batch_root = tmp_path / "data/processed/voice_annotation_batches" / batch_id
    batch_root.mkdir(parents=True)
    _write_json(batch_root / "batch.json", {"batch_id": batch_id,
                                            "clips": [{"clip_id": "clip_1"}]})
    files = []
    for index in range(2):
        path = tmp_path / f"reviewer_{index}.json"
        _write_json(path, {"batch_id": batch_id, "annotator_code": "same_reviewer",
                           "ratings": [{"clip_id": "clip_1", "rating": 3,
                                        "audio_quality": "good"}]})
        files.extend(["--ratings-file", str(path)])
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["merge_voice_annotations.py", "--batch-id", batch_id, *files])
    with pytest.raises(ValueError, match="duplicate rating"):
        module.main()


def test_merge_rejects_unknown_ratings_schema(tmp_path):
    module = _load_script()
    path = tmp_path / "future-schema.json"
    _write_json(path, {"schema_version": 99, "batch_id": "batch_x", "ratings": []})
    with pytest.raises(ValueError, match="unsupported ratings schema"):
        module.read_rows(path, "batch_x")
