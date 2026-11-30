from pathlib import Path
import wave

import numpy as np
import pytest

from earnings_signal.features.answer_voice import interval_voice
from earnings_signal.features.qa_language import answer_language, has_number, hedge_count, is_numeric_question
from earnings_signal.features.answer_features import POOL, answer_turns, call_features


def speech_like(path: Path, gain: float = 1.0) -> Path:
    rate = 16000
    parts = []
    for index in range(10):
        t = np.arange(int(rate * 1.5)) / rate
        parts.append(0.3 * np.sin(2 * np.pi * (120 + 10 * index) * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)))
        parts.append(np.zeros(int(rate * 0.5)))
    samples = (np.concatenate(parts) * gain * 32767).clip(-32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    return path


def test_voice_features_count_pauses_and_ignore_recording_gain(tmp_path):
    loud = interval_voice(speech_like(tmp_path / "loud.wav"), [{"start_time": 0, "end_time": 20, "words": 50}])
    quiet = interval_voice(speech_like(tmp_path / "quiet.wav", 0.2), [{"start_time": 0, "end_time": 20, "words": 50}])
    assert loud["pause_rate"] == pytest.approx(27, abs=4)
    assert loud["mean_pause_seconds"] == pytest.approx(0.5, abs=0.15)
    assert 110 < loud["pitch_mean_hz"] < 220
    for name in ("pause_rate", "mean_pause_seconds", "speech_rate", "pitch_mean_hz", "energy_variability_db"):
        assert quiet[name] == pytest.approx(loud[name], rel=0.05)


def test_voice_features_are_empty_without_usable_audio(tmp_path):
    result = interval_voice(speech_like(tmp_path / "a.wav"), [{"start_time": 5, "end_time": 5.5, "words": 3}])
    assert result["pause_rate"] is None and result["answer_seconds"] == 0


def test_language_features():
    assert hedge_count("I think we might see it, maybe. Kind of early.") == 4
    assert is_numeric_question("How much margin expansion do you expect?") and not is_numeric_question("Why now?")
    assert not is_numeric_question("Is there a big slowdown in 2028 after the 75% growth?")
    assert not is_numeric_question("Can you speak to maintaining gross margin?")
    assert is_numeric_question("Can you quantify the impact?") and is_numeric_question("What's the range for capex?")
    assert has_number("about 3%") and has_number("roughly two points") and not has_number("we are pleased")
    assert not has_number("one of those is the Neo Clouds")
    result = answer_language([("How much will margins grow?", "We think margins improve over time."),
                              ("What percent comes from China?", "About 20 percent comes from China."),
                              ("Why the delay?", "Supply chain delay in Europe.")])
    assert result["numeric_questions"] == 2
    assert result["numeric_questions_unanswered_share"] == 0.5
    assert result["hedges_per_100_words"] == pytest.approx(100 / 16)
    assert 0 < result["question_answer_overlap"] < 1


def labels():
    segments = [("o1", "operator", "Next question comes from Ann."), ("a1", "analyst", "How much will margins grow?"),
                ("e1", "executive", "We think margins grow."), ("e2", "executive", "About 2 points."),
                ("o2", "operator", "Next question comes from Bo."), ("a2", "analyst", "Why the delay?"),
                ("e3", "executive", "Supply chain.")]
    return {"call_id": "c1", "ticker": "EXM",
            "segments": [{"segment_id": key, "role": role, "text": text} for key, role, text in segments],
            "intervals": [{"start_time": 10, "end_time": 20, "speaker_label": "Jane Doe", "segment_ids": ["e1", "e2"]},
                          {"start_time": 30, "end_time": 40, "speaker_label": "unidentified_executive",
                           "segment_ids": ["e3"]}]}


def test_answer_turns_pair_questions_and_pool_unnamed_speakers():
    named = answer_turns(labels())
    assert [(turn["question"], list(turn["answers"])) for turn in named if turn["answers"]] == [
        ("How much will margins grow?", ["Jane Doe"])]
    assert named[0]["answers"]["Jane Doe"][0]["words"] == 7
    pooled = answer_turns(labels(), pool=True)
    assert [list(turn["answers"]) for turn in pooled if turn["answers"]] == [[POOL], [POOL]]


def test_call_features_one_row_per_named_executive_or_one_pooled_row(tmp_path):
    audio = str(speech_like(tmp_path / "call.wav"))
    named = call_features(labels(), audio, "2025-08-05", {"call_minutes": 60})
    assert [(row["executive"], row["intervals"], row["call_minutes"]) for row in named] == [("Jane Doe", 1, 60)]
    assert named[0]["answer_seconds"] == 10 and named[0]["numeric_questions"] == 1
    pooled = call_features(labels(), audio, "2025-08-05", pool=True)
    assert [(row["executive"], row["intervals"]) for row in pooled] == [(POOL, 2)]
    assert pooled[0]["answer_seconds"] == 10 and pooled[0]["pause_rate"] > 0
