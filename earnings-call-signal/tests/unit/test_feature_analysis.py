from pathlib import Path
import wave

import numpy as np
import pytest

from earnings_signal.agents.linguistic import assess_answer, detect_potential_inconsistencies
from earnings_signal.features.acoustic import extract_annotation_clip_features, extract_turn_features
from earnings_signal.schemas import TranscriptSegmentSchema
from earnings_signal.validation.evidence import verify_evidence_span


def turn(id, kind, text, role="management", start=None, end=None):
    return TranscriptSegmentSchema(id=id, call_id="call", segment_type=kind, speaker_role=role,
                                   text=text, source="test", start_time=start, end_time=end)


def test_linguistic_agent_returns_structured_exact_evidence():
    question = turn("q", "analyst_question", "Can you quantify customer orders?", "analyst")
    answer = turn("a", "management_answer", "We are evaluating several possibilities, and cannot provide a number yet.")
    result = assess_answer(question, answer)
    assert result.question_id == "q" and result.answer_id == "a"
    assert result.hedging_score > 0
    assert result.confidence < 0.6
    assert result.evidence_spans
    for evidence in result.evidence_spans:
        assert verify_evidence_span(answer.text, evidence.text, evidence.char_start, evidence.char_end)
    assert "number" in result.reasoning_summary.lower()


def test_evidence_verification_rejects_invented_quote():
    assert verify_evidence_span("Actual answer text", "Actual", 0, 6)
    assert not verify_evidence_span("Actual answer text", "Invented", 0, 8)
    assert not verify_evidence_span("Actual answer text", "Actual", 1, 7)


def test_contradiction_flag_uses_cautious_label_and_exact_text():
    prepared = turn("p", "prepared_remarks", "Demand remains strong across our customer base.")
    answer = turn("a", "management_answer", "Demand is variable across customer groups.")
    flags = detect_potential_inconsistencies([prepared], [answer])
    assert len(flags) == 1
    assert flags[0].topic == "demand"
    assert "potential inconsistency" in flags[0].explanation.lower()
    assert flags[0].prepared_claim == prepared.text
    assert flags[0].answer_text == answer.text


def test_acoustic_features_and_invalid_timestamps(tmp_path):
    rate = 16000
    tone = np.sin(np.arange(rate) * 2 * np.pi * 220 / rate) * 6000
    samples = np.concatenate([tone, np.zeros(rate), tone]).astype("<i2")
    audio = tmp_path / "sample.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(samples.tobytes())
    segment = turn("s", "unknown", "This is a short test utterance", "unknown", 0, 3)
    features = extract_turn_features(audio, segment)
    assert features["segment_duration"].value == pytest.approx(3)
    assert features["words_per_minute"].value == pytest.approx(120)
    assert features["pause_count"].value >= 1
    assert features["rms_energy"].value > 0
    assert features["pitch_mean"].value == pytest.approx(220, abs=20)
    assert features["jitter"].value is None
    assert features["jitter"].quality_flag == "unavailable"
    bad = turn("bad", "unknown", "Out of bounds", "unknown", 2, 5)
    invalid = extract_turn_features(audio, bad)
    assert all(item.value is None and item.quality_flag == "timestamp_invalid" for item in invalid.values())


def test_annotation_clip_features_are_audio_only(tmp_path):
    rate = 16000
    tone = (np.sin(np.arange(rate * 2) * 2 * np.pi * 220 / rate) * 7000).astype("<i2")
    audio = tmp_path / "rated_clip.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(tone.tobytes())
    features = extract_annotation_clip_features(audio)
    assert features["duration_seconds"] == pytest.approx(2.0)
    assert features["pitch_mean"] == pytest.approx(220, abs=20)
    assert features["rms_energy"] > 0
    assert "speaking_rate" not in features
    assert "words_per_minute" not in features
