"""The CallReview contract shared by the pipeline, the API and the front end."""

from typing import Literal

from pydantic import BaseModel, Field

from earnings_signal.review import SCHEMA_VERSION


Verdict = Literal["answered", "partial", "deflected"]
VERDICTS: tuple[str, ...] = ("answered", "partial", "deflected")
VERDICT_ORDINAL = {"answered": 1, "partial": 2, "deflected": 3}
DEFLECTION_TYPES: tuple[str, ...] = (
    "policy_refusal", "deferral", "pivot", "generic", "non_numeric", "different_question",
)
Flag = Literal["none", "notable", "unusual", "insufficient_history"]


class Turn(BaseModel):
    speaker: str
    role: str
    title: str | None = None
    text: str = Field(min_length=1)
    # How the speaker's name is known: None for a published transcript (it names every speaker);
    # "hand-off" / "introduced" (stated in the call) or "addressed" / "voice" / "only executive"
    # (a best guess) for a podcast-sourced call; "user" once someone labels it on the page.
    speaker_basis: str | None = None
    speaker_note: str | None = None


class Evidence(BaseModel):
    quote: str
    verified: bool
    part_index: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class SubQuestion(BaseModel):
    question: str
    verdict: Verdict


class RulesAssessment(BaseModel):
    verdict: Verdict
    evasion_score: float
    hedging_score: float
    directness_score: float


class ScorerInfo(BaseModel):
    method: Literal["llm", "rules_fallback"]
    model: str | None = None
    prompt_version: str | None = None
    attempts: int = 1
    first_pass_quotes_verified: bool | None = None
    note: str | None = None
    scored_at: str


class Exchange(BaseModel):
    exchange_id: str
    order: int
    analyst: str | None = None
    firm: str | None = None
    executives: list[str]
    primary_executive: str | None = None
    question: str
    question_turns: list[Turn]
    answer_turns: list[Turn]
    verdict: Verdict
    sub_questions: list[SubQuestion]
    deflection_types: list[str]
    reason: str
    evidence: list[Evidence]
    topics: list[str]
    asks_number: bool
    gives_number: bool
    rules: RulesAssessment
    scorer: ScorerInfo


class HistoryPoint(BaseModel):
    call_id: str
    fiscal_quarter: str
    call_date: str
    value: float | None


class ExecMetric(BaseModel):
    executive: str
    title: str | None = None
    metric: str
    label: str
    unit: str
    value: float | None
    n_answers: int
    history: list[HistoryPoint]
    baseline_mean: float | None = None
    baseline_sd: float | None = None
    z: float | None = None
    flag: Flag


class LargestChange(BaseModel):
    executive: str
    metric: str
    label: str
    value: float | None
    baseline_mean: float | None
    z: float


class Summary(BaseModel):
    questions: int
    answered: int
    partial: int
    deflected: int
    answered_share: float | None
    largest_change: LargestChange | None = None


class PressureCell(BaseModel):
    topic: str
    call_id: str
    fiscal_quarter: str
    questions: int
    partial: int
    deflected: int


class MarketContext(BaseModel):
    available: bool
    ticker: str | None = None
    benchmark: str | None = None
    anchor_close_date: str | None = None
    reaction_end_date: str | None = None
    reaction_return: float | None = None
    benchmark_return: float | None = None
    excess_return: float | None = None
    note: str = "Descriptive only: the stock's move after the call, not a prediction."
    source: str | None = None


class Executive(BaseModel):
    name: str
    title: str | None = None
    role: str | None = None


class Provenance(BaseModel):
    transcript_source: str | None = None
    transcript_format: str | None = None
    generated_at: str
    code_commit: str | None = None
    scorer_methods: dict[str, int]
    model: str | None = None
    prompt_version: str | None = None
    quotes_total: int
    quotes_verified: int
    library_calls_used_for_history: list[str]


class CallReview(BaseModel):
    schema_version: str = SCHEMA_VERSION
    call_id: str
    company: str
    ticker: str
    fiscal_quarter: str
    period_label: str | None = None
    call_date: str
    source_url: str | None = None
    origin: Literal["library", "upload", "sourced", "fixture"] = "library"
    executives: list[Executive]
    summary: Summary
    exchanges: list[Exchange]
    exec_metrics: list[ExecMetric]
    pressure: list[PressureCell]
    pressure_calls: list[dict]
    market: MarketContext
    provenance: Provenance
    warnings: list[str] = Field(default_factory=list)
