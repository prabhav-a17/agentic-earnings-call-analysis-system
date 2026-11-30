"""Local Ollama linguistic assessment with transcript-grounded evidence."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field

from earnings_signal.providers.interfaces import LinguisticProvider
from earnings_signal.schemas import LinguisticAssessment, TextEvidence, TranscriptSegmentSchema


class _AssessmentPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    directness_score: float = Field(ge=0, le=1)
    evasion_score: float = Field(ge=0, le=1)
    hedging_score: float = Field(ge=0, le=1)
    topic_avoidance_score: float = Field(ge=0, le=1)
    answered_directly: bool
    reasoning_summary: str
    evidence_quotes: list[str] = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)


class OllamaLinguisticProvider(LinguisticProvider):
    """Use an Ollama chat model; no hosted API or API key is required."""

    def __init__(self, model: str = "qwen3.5:9b",
                 base_url: str = "http://127.0.0.1:11434", timeout: float = 180.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.model_version = f"ollama:{model}:structured-v1"

    def assess_answer(self, question: TranscriptSegmentSchema,
                      answer: TranscriptSegmentSchema) -> LinguisticAssessment:
        if question.call_id != answer.call_id:
            raise ValueError("question and answer must belong to the same call")
        if question.segment_type != "analyst_question" or answer.segment_type != "management_answer":
            raise ValueError("linguistic assessment requires an analyst question and management answer")
        schema = _AssessmentPayload.model_json_schema()
        system = (
            "Analyze how directly management answered the analyst's question. Score communication patterns, "
            "not truthfulness, deception, or investment value. Acknowledge partial answers. Use only the supplied "
            "question and answer. Evidence quotes must be exact, contiguous substrings copied from the answer, "
            "with no quotation marks added. Return JSON matching the supplied schema. Confidence is the model's "
            "self-assessment and is not calibrated. Return only a JSON object with fields and types matching this schema: "
            + json.dumps(schema)
        )
        # JSON mode works across local backends. Some Ollama MLX builds return
        # 501 for constrained JSON Schema decoding.
        payload = {"model": self.model, "stream": False, "think": False,
                   "system": system, "options": {"temperature": 0, "num_predict": 700},
                   "prompt": json.dumps({"question": question.text, "answer": answer.text,
                                         "requested_output_schema": schema}, ensure_ascii=False)}
        # /api/generate currently works with the Ollama MLX runner used by
        # Qwen3.5 on macOS; /api/chat returns 501 on that backend build.
        request = Request(self.base_url + "/api/generate", data=json.dumps(payload).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama request failed at {self.base_url}: {exc}") from exc
        try:
            content = body["response"]
            result = _AssessmentPayload.model_validate_json(content)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Ollama returned invalid structured linguistic output") from exc

        spans = []
        for quote in result.evidence_quotes:
            if not quote or quote not in answer.text:
                raise ValueError("Ollama evidence quote is not an exact substring of the answer")
            start = answer.text.find(quote)
            spans.append(TextEvidence(text=quote, char_start=start, char_end=start + len(quote)))
        return LinguisticAssessment(
            question_id=question.id, answer_id=answer.id,
            directness_score=result.directness_score, evasion_score=result.evasion_score,
            hedging_score=result.hedging_score, topic_avoidance_score=result.topic_avoidance_score,
            answered_directly=result.answered_directly, reasoning_summary=result.reasoning_summary,
            evidence_spans=spans, confidence=result.confidence,
        )
