"""Low-confidence deterministic linguistic research features, with exact evidence."""

import re

from earnings_signal.schemas import (
    ContradictionAssessment, LinguisticAssessment, TextEvidence, TranscriptSegmentSchema,
)


HEDGES = ("may", "might", "could", "approximately", "roughly", "we expect", "we believe", "we are evaluating", "uncertain")
DEFLECTIONS = ("cannot provide", "not in a position to", "we do not disclose", "we'll get back", "too early to say")
STOP = {"the", "a", "an", "and", "or", "to", "of", "in", "for", "on", "with", "is", "are", "was", "were", "you", "we", "our", "can", "could", "what", "how", "do", "does", "that", "this", "it", "i"}
NUMERIC_QUESTION = re.compile(r"\b(?:quantify|how many|how much|percentage|percent|number|margin|growth rate)\b", re.I)
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:%|percent|billion|million)?\b", re.I)


def _tokens(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"\b[\w'-]+\b", text) if len(word) > 2 and word.casefold() not in STOP}


def _spans(text: str, terms: tuple[str, ...]) -> list[TextEvidence]:
    found = []
    for term in terms:
        match = re.search(re.escape(term), text, re.I)
        if match and all(not (match.start() < e.char_end and match.end() > e.char_start) for e in found):
            found.append(TextEvidence(text=text[match.start():match.end()], char_start=match.start(), char_end=match.end()))
    if not found:
        end = min(len(text), 120)
        found.append(TextEvidence(text=text[:end], char_start=0, char_end=end))
    return found[:3]


def assess_answer(question: TranscriptSegmentSchema, answer: TranscriptSegmentSchema) -> LinguisticAssessment:
    if question.call_id != answer.call_id or question.segment_type != "analyst_question" or answer.segment_type != "management_answer":
        raise ValueError("assessment requires a linked analyst question and management answer from one call")
    q_tokens, a_tokens = _tokens(question.text), _tokens(answer.text)
    overlap = len(q_tokens & a_tokens) / max(1, len(q_tokens))
    hedge_hits = sum(bool(re.search(r"\b" + re.escape(term) + r"\b", answer.text, re.I)) for term in HEDGES)
    deflect_hits = sum(term in answer.text.casefold() for term in DEFLECTIONS)
    asks_number = bool(NUMERIC_QUESTION.search(question.text))
    omits_number = asks_number and not bool(NUMBER.search(answer.text))
    hedging = min(1.0, hedge_hits / 3)
    topic_avoidance = round(max(0.0, 0.55 - overlap), 3)
    evasion = min(1.0, 0.35 * (1 - overlap) + 0.25 * min(1, deflect_hits) + 0.25 * omits_number + 0.15 * hedging)
    directness = max(0.0, min(1.0, 1 - evasion))
    directly = directness >= 0.6 and not omits_number
    reasons = ["Heuristic topic overlap and wording check."]
    if omits_number:
        reasons.append("The question requested a number, but this answer contains no numeric figure.")
    if hedge_hits:
        reasons.append("Hedging language is present.")
    if deflect_hits:
        reasons.append("A non-disclosure or deferral phrase is present.")
    return LinguisticAssessment(
        question_id=question.id, answer_id=answer.id,
        directness_score=round(directness, 3), evasion_score=round(evasion, 3),
        hedging_score=round(hedging, 3), topic_avoidance_score=topic_avoidance,
        answered_directly=directly, reasoning_summary=" ".join(reasons),
        evidence_spans=_spans(answer.text, HEDGES + DEFLECTIONS), confidence=0.4,
    )


TOPICS = {
    "demand": ("demand", "orders", "customer"),
    "margins": ("margin", "profitability"),
    "guidance": ("guidance", "outlook", "forecast"),
    "pricing": ("pricing", "price"),
    "hiring": ("hiring", "headcount"),
    "inventory": ("inventory",),
}
POSITIVE = re.compile(r"\b(?:strong|steady|improv(?:e|ing|ed)|accelerat(?:e|ing|ed))\b", re.I)
NEGATIVE = re.compile(r"\b(?:weak|variable|soft|declin(?:e|ing|ed)|pressure|slow(?:ing|ed)?)\b", re.I)


def detect_potential_inconsistencies(
    prepared: list[TranscriptSegmentSchema], answers: list[TranscriptSegmentSchema],
) -> list[ContradictionAssessment]:
    """Flag opposite cue words on the same topic for review; never assert deception."""
    flags = []
    for topic, keywords in TOPICS.items():
        relevant_prepared = [s for s in prepared if any(k in s.text.casefold() for k in keywords)]
        relevant_answers = [s for s in answers if any(k in s.text.casefold() for k in keywords)]
        for claim in relevant_prepared:
            for answer in relevant_answers:
                if len(claim.text) > 500 or len(answer.text) > 500:
                    continue
                claim_positive, claim_negative = bool(POSITIVE.search(claim.text)), bool(NEGATIVE.search(claim.text))
                answer_positive, answer_negative = bool(POSITIVE.search(answer.text)), bool(NEGATIVE.search(answer.text))
                opposite = ((claim_positive and not claim_negative and answer_negative and not answer_positive)
                            or (claim_negative and not claim_positive and answer_positive and not answer_negative))
                if opposite:
                    flags.append(ContradictionAssessment(
                        topic=topic, prepared_segment_id=claim.id, answer_segment_id=answer.id,
                        prepared_claim=claim.text, answer_text=answer.text,
                        contradiction_score=0.4,
                        explanation="Potential inconsistency in wording on the same topic; context and timing require human review.",
                        confidence=0.3,
                    ))
    return flags
