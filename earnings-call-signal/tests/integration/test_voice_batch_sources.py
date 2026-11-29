from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import numpy as np
import pytest

from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (
    AcousticFeature, AudioFile, Company, DataSource, EarningsCall, Transcript, TranscriptSegment,
)

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/create_voice_annotation_batch.py"


def load_script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("create_voice_annotation_batch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    return module


def tone(path: Path, seconds: int = 120) -> Path:
    samples = (np.sin(np.linspace(0, 2000 * np.pi, 16000 * seconds)) * 8000).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(samples.tobytes())
    return path


def labels_file(tmp_path, call_id, company, intervals, disagree=()):
    rows = []
    for row in intervals:
        start = row["start_time"]
        while start + 5 <= row["end_time"]:
            index = len(rows)
            rows.append({"index": index, "segment_id": f"s{index}", "start_time": start, "end_time": start + 5,
                         "text": "answer", "role": "executive", "speaker": row["speaker_label"],
                         "confidence": row["confidence"], "method": row["method"],
                         "rule_role": "mixed" if start in disagree else "executive", "rule_speaker": None})
            start += 5
        rows.append({"index": len(rows), "segment_id": f"gap{len(rows)}", "start_time": start, "end_time": start + 1,
                     "text": "next question", "role": "operator", "speaker": None, "confidence": 0.7,
                     "method": "rules", "rule_role": "operator", "rule_speaker": None})
    path = tmp_path / f"{call_id}_qa_labels_v1.json"
    path.write_text(json.dumps({"call_id": call_id, "company": company, "ticker": company[:3].upper(),
                                "audio_path": str(tone(tmp_path / f"{call_id}.wav")), "duration_seconds": 120,
                                "settings": {"min_seconds": 8.0, "trim_seconds": 0.0, "edge_segments": 0},
                                "segments": rows, "participants": [], "intervals": intervals}))
    return str(path)


def interval(start, end, code, label, method="rules"):
    return {"start_time": start, "end_time": end, "speaker_code": code, "speaker_label": label,
            "confidence": 0.4, "method": method}


def run(module, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["create_voice_annotation_batch.py", *argv])
    module.main()
    root = next((module.ROOT / "data/processed/voice_annotation_batches").iterdir())
    return (json.loads((root / "batch.json").read_text()), json.loads((root / "private_key.json").read_text()))


def test_one_batch_mixes_calls_and_caps_each_speaker(tmp_path, monkeypatch):
    module = load_script(tmp_path, monkeypatch)
    ko = labels_file(tmp_path, "ko-q3", "Coca-Cola Co", [interval(10, 60, "voice_1", "John Murphy"),
                                                        interval(70, 75, "voice_2", "Too Short")])
    nee = labels_file(tmp_path, "nee-q3", "NextEra Energy", [interval(5, 100, "voice_1", "John Ketchum", "llm:x")])
    public, private = run(module, monkeypatch, ["--intervals-file", ko, "--intervals-file", nee,
                                                "--clips-per-speaker", "3"])
    assert public["clip_count"] == 6
    assert "Coca-Cola" not in json.dumps(public) and "ko-q3" not in json.dumps(public)
    assert private["source_call_ids"] == ["ko-q3", "nee-q3"]
    by_call = {}
    for clip in private["clip_key"].values():
        by_call.setdefault((clip["call_id"], clip["company"]), []).append(clip)
    assert {key: len(rows) for key, rows in by_call.items()} == {("ko-q3", "Coca-Cola Co"): 3,
                                                                 ("nee-q3", "NextEra Energy"): 3}
    assert {clip["speaker_identity_status"] for clip in by_call[("nee-q3", "NextEra Energy")]} == {
        "llm_labeled_unverified"}
    assert all(10 <= clip["start_time"] and clip["end_time"] <= 60 for clip in by_call[("ko-q3", "Coca-Cola Co")])


@pytest.mark.parametrize("flags, types, count", [
    (["--qa-only"], {"management_answer"}, 5),
    ([], {"prepared_remarks", "management_answer"}, 10),
])
def test_qa_only_keeps_management_answers_from_transcript_path(tmp_path, monkeypatch, flags, types, count):
    module = load_script(tmp_path, monkeypatch)
    sessions = session_factory(engine := create_db_engine(f"sqlite:///{tmp_path / 'nvda.db'}"))
    create_schema(engine)
    wav = tone(tmp_path / "nvda.wav")
    with sessions.begin() as db:
        db.add(Company(id="nvda", ticker="NVDA", name="NVIDIA"))
        db.add(EarningsCall(id="nvda-q3", company_id="nvda", fiscal_quarter="FY2027Q3",
                            call_date=datetime(2026, 11, 17, tzinfo=timezone.utc)))
        db.add(DataSource(id="src", call_id="nvda-q3", provider_name="local", file_type="audio/mpeg",
                          collected_at=datetime.now(timezone.utc), quality_status="ok", content_hash="sha256:x"))
        db.add(AudioFile(id="audio", call_id="nvda-q3", data_source_id="src",
                         quality_metrics={"standardized_path": str(wav), "duration_seconds": 120}))
        db.add(Transcript(id="t", call_id="nvda-q3", data_source_id="src", original_text="x", format="pdf"))
        for number, (kind, start) in enumerate([("prepared_remarks", 0), ("management_answer", 60)]):
            db.add(TranscriptSegment(id=f"seg{number}", call_id="nvda-q3", transcript_id="t", speaker_name="Jensen",
                                     speaker_role="management", segment_type=kind, start_time=start,
                                     end_time=start + 40, text="x", source="pdf", sequence_number=number))
            db.add(AcousticFeature(id=f"f{number}", call_id="nvda-q3", segment_id=f"seg{number}", audio_file_id="audio",
                                   name="rate", method="m", start_time=start, end_time=start + 40,
                                   quality_flag="text_audio_aligned"))
    config = SimpleNamespace(paths=SimpleNamespace(database_url=f"sqlite:///{tmp_path / 'nvda.db'}"))
    monkeypatch.setattr(module, "load_config", lambda path: config)
    _, private = run(module, monkeypatch, ["--call-id", "nvda-q3", *flags, "--clips-per-speaker", "10"])
    assert {clip["segment_type"] for clip in private["clip_key"].values()} == types
    assert private["source_call_id"] == "nvda-q3"
    assert len(private["clip_key"]) == count


def test_batches_use_only_agreed_segments_unless_allowed(tmp_path, monkeypatch):
    module = load_script(tmp_path, monkeypatch)
    nee = labels_file(tmp_path, "nee-q3", "NextEra Energy", [interval(0, 40, "voice_1", "John", "llm:x")],
                      disagree={10, 15, 20, 25})
    _, private = run(module, monkeypatch, ["--intervals-file", nee, "--clips-per-speaker", "10"])
    assert all(clip["end_time"] <= 10 or clip["start_time"] >= 30 for clip in private["clip_key"].values())
    assert len(private["clip_key"]) == 2


def test_allow_disagreement_uses_file_intervals(tmp_path, monkeypatch):
    module = load_script(tmp_path, monkeypatch)
    nee = labels_file(tmp_path, "nee-q3", "NextEra Energy", [interval(0, 40, "voice_1", "John", "llm:x")],
                      disagree={10, 15, 20, 25})
    _, private = run(module, monkeypatch, ["--intervals-file", nee, "--clips-per-speaker", "10",
                                           "--allow-disagreement"])
    assert len(private["clip_key"]) == 5
