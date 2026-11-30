"""Judge whether management answered each analyst question.

The LLM path (local open-source model through Ollama) returns JSON constrained to a schema;
every evidence quote is then checked against the transcript, with one corrective retry.
If the model is unavailable or keeps failing, the rule-based scorer from ``linguistic.py``
supplies the verdict and is labeled as a fallback everywhere it appears.
"""

from datetime import datetime, timezone
import json
import re
from typing import Protocol

from pydantic import BaseModel, Field, ValidationError

from earnings_signal.agents.linguistic import NUMBER, NUMERIC_QUESTION, assess_answer
from earnings_signal.review import PROMPT_VERSION
from earnings_signal.review.pairing import RawExchange
from earnings_signal.review.quotes import locate_quotes
from earnings_signal.review.schema import (DEFLECTION_TYPES, VERDICTS, Evidence, Exchange, RulesAssessment,
                                           ScorerInfo, SubQuestion)
from earnings_signal.review.topics import tag_topics
from earnings_signal.schemas import TranscriptSegmentSchema


MAX_ANSWER_WORDS = 3500
RULES_THRESHOLDS = (0.33, 0.5)  # evasion below 0.33 = answered, up to 0.5 = partial, above = deflected


class JsonChatModel(Protocol):
    model_version: str

    def chat_json(self, messages: list[dict], schema: dict) -> str: ...


class _LLMSubQuestion(BaseModel):
    question: str = Field(min_length=1)
    verdict: str


class LLMJudgment(BaseModel):
    sub_questions: list[_LLMSubQuestion] = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)
    deflection_types: list[str] = Field(default_factory=list)
    asks_number: bool = False
    gives_number: bool = False
    reason: str = ""


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sub_questions": {
            "type": "array", "minItems": 1, "maxItems": 4,
            "items": {"type": "object",
                      "properties": {"question": {"type": "string"},
                                     "verdict": {"type": "string", "enum": list(VERDICTS)}},
                      "required": ["question", "verdict"]},
        },
        "evidence": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}},
        "deflection_types": {"type": "array", "maxItems": 4,
                             "items": {"type": "string", "enum": list(DEFLECTION_TYPES)}},
        "asks_number": {"type": "boolean"},
        "gives_number": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["sub_questions", "evidence", "deflection_types", "asks_number", "gives_number", "reason"],
}

SYSTEM_PROMPT = """You review earnings-call Q&A exchanges for an equity analyst.
Judge ONLY whether management's answer gives the analyst what was asked. Do not judge tone, confidence, or whether the news is good or bad.

Step 1. sub_questions: list the distinct things the analyst asked for (1 to 4 items, usually 1 or 2). Ignore greetings, congratulations and background statements.
Step 2. Give each item a verdict:
- "answered": the answer gives the specific thing asked: a number, a direction, a timeline, or a named reason.
- "partial": the answer addresses it only in part, or gives a general direction when something specific (such as a number) was asked.
- "deflected": the answer does not give what was asked. It refuses, defers, changes the subject, recites a general talking point, or answers a different question.
Step 3. evidence: copy 1 to 3 short quotes (5 to 30 words each) EXACTLY, word for word, from the management answer that show your verdict. Never paraphrase, never add words, never quote the analyst.
Step 4. deflection_types: for partial or deflected items, tag how the answer avoided the question; use an empty list if everything was answered.
- policy_refusal: cites a disclosure policy ("we only guide one quarter out", "we don't break that out")
- deferral: "too early to say", "we'll share more at a later date"
- pivot: talks about a different topic than the one asked
- generic: boilerplate with no specific content
- non_numeric: a number was asked for and only a description was given
- different_question: answers a related but different question
Step 5. asks_number: did the analyst ask for a number or quantity? gives_number: does the answer give a relevant number?
Step 6. reason: one sentence of at most 25 words explaining the overall judgment.
Return only JSON that matches the schema."""

# Fictional worked examples (never taken from the evaluation set) to show the format.
_EXAMPLES = [
    ("Company: Acme Devices (ACME), FY2026Q2 earnings call\nAnalyst: Sam Rivera (Example Securities)\n\n"
     "<question>\nCan you quantify how much gross margin improves next quarter, and what is driving it?\n</question>\n\n"
     "<answer>\nJordan Lee (Chief Financial Officer): We expect gross margin of about 71% next quarter, up roughly 150 "
     "basis points, mainly because yields on the new product have improved and freight costs have come down.\n</answer>",
     {"sub_questions": [{"question": "How much will gross margin improve next quarter?", "verdict": "answered"},
                        {"question": "What is driving the improvement?", "verdict": "answered"}],
      "evidence": ["We expect gross margin of about 71% next quarter, up roughly 150 basis points"],
      "deflection_types": [], "asks_number": True, "gives_number": True,
      "reason": "Gives a specific margin figure and names the two drivers."}),
    ("Company: Acme Devices (ACME), FY2026Q2 earnings call\nAnalyst: Pat Chen (Sample Capital)\n\n"
     "<question>\nWhat revenue do you expect from the China market next year?\n</question>\n\n"
     "<answer>\nAlex Morgan (Chief Executive Officer): We don't guide beyond the current quarter. What I can tell you is "
     "that demand for our platform is incredibly strong everywhere, and we're excited about the opportunity ahead.\n</answer>",
     {"sub_questions": [{"question": "What revenue is expected from China next year?", "verdict": "deflected"}],
      "evidence": ["We don't guide beyond the current quarter.",
                   "demand for our platform is incredibly strong everywhere"],
      "deflection_types": ["policy_refusal", "pivot", "generic"], "asks_number": True, "gives_number": False,
      "reason": "Declines to give the China figure, citing guidance policy, then pivots to general demand."}),
    ("Company: Acme Devices (ACME), FY2026Q2 earnings call\nAnalyst: Dana Smith (Model Partners)\n\n"
     "<question>\nHow long will the supply constraints last, and how big is the backlog today?\n</question>\n\n"
     "<answer>\nJordan Lee (Chief Financial Officer): Supply will stay tight through the first half of next year while we "
     "bring on new capacity. Our backlog is substantial and it keeps growing.\n</answer>",
     {"sub_questions": [{"question": "How long will supply constraints last?", "verdict": "answered"},
                        {"question": "How big is the backlog?", "verdict": "partial"}],
      "evidence": ["Supply will stay tight through the first half of next year",
                   "Our backlog is substantial and it keeps growing."],
      "deflection_types": ["non_numeric"], "asks_number": True, "gives_number": False,
      "reason": "Gives a timeline for supply but describes the backlog only in general terms."}),
]


def overall_verdict(sub_verdicts: list[str]) -> str:
    if sub_verdicts and all(v == "answered" for v in sub_verdicts):
        return "answered"
    if sub_verdicts and all(v == "deflected" for v in sub_verdicts):
        return "deflected"
    return "partial"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _truncate(text: str, limit: int = MAX_ANSWER_WORDS) -> str:
    words = text.split(" ")
    return text if len(words) <= limit else " ".join(words[:limit]) + " [answer truncated]"


def build_user_message(raw: RawExchange, company: str, ticker: str, fiscal_quarter: str) -> str:
    analyst = raw.analyst or "Unknown analyst"
    if raw.firm:
        analyst += f" ({raw.firm})"
    return (f"Company: {company} ({ticker}), {fiscal_quarter} earnings call\nAnalyst: {analyst}\n\n"
            f"<question>\n{_truncate(raw.question, 900)}\n</question>\n\n"
            f"<answer>\n{_truncate(raw.answer_text(labeled=True))}\n</answer>")


def build_messages(raw: RawExchange, company: str, ticker: str, fiscal_quarter: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for user, assistant in _EXAMPLES:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": json.dumps(assistant)})
    messages.append({"role": "user", "content": build_user_message(raw, company, ticker, fiscal_quarter)})
    return messages


def rules_assessment(raw: RawExchange, call_id: str) -> tuple[RulesAssessment, list[Evidence], list[str], bool, bool]:
    """Run the existing keyword scorer and translate it to the shared verdict scale."""
    question = TranscriptSegmentSchema(id=raw.exchange_id + "-q", call_id=call_id, segment_type="analyst_question",
                                       text=raw.question, source="review_pairing")
    answer = TranscriptSegmentSchema(id=raw.exchange_id + "-a", call_id=call_id, segment_type="management_answer",
                                     text=raw.answer_text(), source="review_pairing")
    result = assess_answer(question, answer)
    low, high = RULES_THRESHOLDS
    verdict = "answered" if result.evasion_score < low else ("partial" if result.evasion_score <= high else "deflected")
    asks_number = bool(NUMERIC_QUESTION.search(raw.question))
    gives_number = bool(NUMBER.search(raw.answer_text()))
    types: list[str] = []
    lowered = raw.answer_text().casefold()
    if verdict != "answered":
        if any(term in lowered for term in ("cannot provide", "not in a position to", "we do not disclose")):
            types.append("policy_refusal")
        if any(term in lowered for term in ("too early to say", "we'll get back")):
            types.append("deferral")
        if asks_number and not gives_number:
            types.append("non_numeric")
    quotes = [span.text for span in result.evidence_spans if len(span.text.split()) >= 1]
    evidence = [e for e in locate_quotes(quotes, raw.answer_turns) if e.verified] if quotes else []
    if not evidence:
        first = next((t.text for t in raw.answer_turns if len(t.text.split()) >= 8), raw.answer_turns[0].text)
        snippet = " ".join(first.split()[:25])
        evidence = locate_quotes([snippet], raw.answer_turns)
    rules = RulesAssessment(verdict=verdict, evasion_score=result.evasion_score,
                            hedging_score=result.hedging_score, directness_score=result.directness_score)
    return rules, evidence, types, asks_number, gives_number


def _parse_judgment(content: str) -> LLMJudgment | None:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    try:
        judgment = LLMJudgment.model_validate(data)
    except ValidationError:
        return None
    for item in judgment.sub_questions:
        if item.verdict not in VERDICTS:
            return None
    judgment.deflection_types = [t for t in dict.fromkeys(judgment.deflection_types) if t in DEFLECTION_TYPES]
    return judgment


class ExchangeScorer:
    """Score exchanges with an LLM when one is given, else with the rules."""

    def __init__(self, llm: JsonChatModel | None = None, company: str = "", ticker: str = ""):
        self.llm = llm
        self.company = company
        self.ticker = ticker

    def _rules_exchange(self, raw: RawExchange, call_id: str, note: str, rules_parts=None) -> Exchange:
        rules, evidence, types, asks_number, gives_number = rules_parts or rules_assessment(raw, call_id)
        reason = {"answered": "Keyword rules: the answer overlaps the question and avoids deferral phrases.",
                  "partial": "Keyword rules: limited overlap with the question or hedged wording.",
                  "deflected": "Keyword rules: little overlap with the question, deferral phrases, or a missing number."}[rules.verdict]
        return Exchange(
            exchange_id=raw.exchange_id, order=raw.order, analyst=raw.analyst, firm=raw.firm,
            executives=raw.executives, primary_executive=raw.primary_executive, question=raw.question,
            question_turns=raw.question_turns, answer_turns=raw.answer_turns, verdict=rules.verdict,
            sub_questions=[SubQuestion(question=raw.question[:300], verdict=rules.verdict)],
            deflection_types=types, reason=reason, evidence=evidence,
            topics=tag_topics(raw.question, raw.answer_text()), asks_number=asks_number, gives_number=gives_number,
            rules=rules, scorer=ScorerInfo(method="rules_fallback", note=note, scored_at=_now()))

    def score(self, raw: RawExchange, call_id: str, fiscal_quarter: str) -> Exchange:
        rules_parts = rules_assessment(raw, call_id)
        if self.llm is None:
            return self._rules_exchange(raw, call_id, "No local model configured.", rules_parts)
        messages = build_messages(raw, self.company, self.ticker, fiscal_quarter)
        attempts = 0
        judgment: LLMJudgment | None = None
        content = ""
        error_note = None
        # Attempt 1, plus one retry for invalid JSON.
        for _ in range(2):
            attempts += 1
            try:
                content = self.llm.chat_json(messages, OUTPUT_SCHEMA)
            except Exception as error:  # noqa: BLE001 - any model failure falls back to rules
                error_note = f"Model call failed: {error}"
                break
            judgment = _parse_judgment(content)
            if judgment is not None:
                break
        if judgment is None:
            return self._rules_exchange(raw, call_id, error_note or "Model returned invalid JSON twice.", rules_parts)
        evidence = locate_quotes(judgment.evidence, raw.answer_turns)
        first_pass_ok = bool(evidence) and all(e.verified for e in evidence)
        if not first_pass_ok:
            missing = [e.quote for e in evidence if not e.verified] or judgment.evidence or ["(no quote given)"]
            retry_messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "These evidence quotes were not found word for word in the management answer: "
                                            + json.dumps(missing) + ". Return the same JSON again, but copy every "
                                            "evidence quote exactly from the answer text."},
            ]
            attempts += 1
            try:
                retry = _parse_judgment(self.llm.chat_json(retry_messages, OUTPUT_SCHEMA))
            except Exception:  # noqa: BLE001
                retry = None
            if retry is not None:
                retry_evidence = locate_quotes(retry.evidence, raw.answer_turns)
                if sum(e.verified for e in retry_evidence) > sum(e.verified for e in evidence):
                    judgment, evidence = retry, retry_evidence
        sub_questions = [SubQuestion(question=item.question.strip(), verdict=item.verdict)
                         for item in judgment.sub_questions]
        verdict = overall_verdict([item.verdict for item in sub_questions])
        types = [] if verdict == "answered" else judgment.deflection_types
        reason = " ".join(judgment.reason.split()[:40]) or "No reason given."
        return Exchange(
            exchange_id=raw.exchange_id, order=raw.order, analyst=raw.analyst, firm=raw.firm,
            executives=raw.executives, primary_executive=raw.primary_executive, question=raw.question,
            question_turns=raw.question_turns, answer_turns=raw.answer_turns, verdict=verdict,
            sub_questions=sub_questions, deflection_types=types, reason=reason, evidence=evidence,
            topics=tag_topics(raw.question, raw.answer_text()), asks_number=judgment.asks_number,
            gives_number=judgment.gives_number, rules=rules_parts[0],
            scorer=ScorerInfo(method="llm", model=getattr(self.llm, "model_version", None),
                              prompt_version=PROMPT_VERSION, attempts=attempts,
                              first_pass_quotes_verified=first_pass_ok, scored_at=_now()))
