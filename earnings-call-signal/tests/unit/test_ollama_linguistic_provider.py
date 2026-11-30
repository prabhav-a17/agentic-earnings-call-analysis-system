import json
from unittest.mock import patch

import pytest

from earnings_signal.providers.ollama_linguistic import OllamaLinguisticProvider
from earnings_signal.schemas import TranscriptSegmentSchema


def _segments():
    q = TranscriptSegmentSchema(id="q1", call_id="c1", segment_type="analyst_question",
                                text="What margin compression is acceptable?", source="test")
    a = TranscriptSegmentSchema(id="a1", call_id="c1", segment_type="management_answer",
                                text="That is something for the future. We will think through pricing.",
                                source="test")
    return q, a


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self):
        return json.dumps(self.payload).encode()


def test_ollama_structured_result_is_turned_into_exact_evidence():
    output = {"directness_score": 0.2, "evasion_score": 0.7, "hedging_score": 0.8,
              "topic_avoidance_score": 0.2, "answered_directly": False,
              "reasoning_summary": "The answer deferred a threshold.",
              "evidence_quotes": ["something for the future"], "confidence": 0.7}
    with patch("earnings_signal.providers.ollama_linguistic.urlopen",
               return_value=_Response({"response": json.dumps(output)})) as open_url:
        result = OllamaLinguisticProvider().assess_answer(*_segments())
    assert result.question_id == "q1"
    span = result.evidence_spans[0]
    assert span.text == "something for the future"
    assert _segments()[1].text[span.char_start:span.char_end] == span.text
    request = open_url.call_args.args[0]
    sent = json.loads(request.data)
    assert request.full_url.endswith("/api/generate")
    assert sent["model"] == "qwen3.5:9b"
    assert sent["options"]["temperature"] == 0


def test_ollama_rejects_quote_not_present_in_answer():
    output = {"directness_score": 0.2, "evasion_score": 0.7, "hedging_score": 0.8,
              "topic_avoidance_score": 0.2, "answered_directly": False,
              "reasoning_summary": "Deferred.", "evidence_quotes": ["invented evidence"],
              "confidence": 0.7}
    with patch("earnings_signal.providers.ollama_linguistic.urlopen",
               return_value=_Response({"response": json.dumps(output)})):
        with pytest.raises(ValueError, match="exact substring"):
            OllamaLinguisticProvider().assess_answer(*_segments())


def test_ollama_rejects_cross_call_question_answer():
    q, a = _segments()
    a.call_id = "other"
    with pytest.raises(ValueError, match="same call"):
        OllamaLinguisticProvider().assess_answer(q, a)
