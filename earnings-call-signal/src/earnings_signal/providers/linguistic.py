"""Factory for replaceable transcript linguistic-analysis providers."""

from earnings_signal.agents.linguistic import assess_answer
from earnings_signal.providers.interfaces import LinguisticProvider
from earnings_signal.providers.ollama_linguistic import OllamaLinguisticProvider
from earnings_signal.schemas import LinguisticAssessment, TranscriptSegmentSchema


class LocalRulesLinguisticProvider(LinguisticProvider):
    model_version = "local_rules_v1"

    def assess_answer(self, question: TranscriptSegmentSchema,
                      answer: TranscriptSegmentSchema) -> LinguisticAssessment:
        return assess_answer(question, answer)


def get_linguistic_provider(name: str = "local_rules", model: str = "qwen3.5:9b",
                            base_url: str = "http://127.0.0.1:11434",
                            timeout: float = 180.0) -> LinguisticProvider:
    if name == "local_rules":
        return LocalRulesLinguisticProvider()
    if name == "ollama":
        return OllamaLinguisticProvider(model=model, base_url=base_url, timeout=timeout)
    raise ValueError(f"unsupported linguistic provider: {name}")
