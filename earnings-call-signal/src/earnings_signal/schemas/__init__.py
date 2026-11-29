"""Typed input/output contracts; database rows are kept separate from API schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class CompanySchema(BaseModel):
    id: str
    ticker: str
    name: str


class CallSchema(BaseModel):
    id: str
    company_id: str
    fiscal_quarter: str
    call_date: datetime


class FixtureFile(BaseModel):
    path: str
    provider_name: str
    file_type: str
    source_url: str | None = None
    licensing_notes: str
    quality_status: str
    content_hash: str
    collected_at: datetime


class FixtureManifest(BaseModel):
    company: CompanySchema
    call: CallSchema
    transcript: FixtureFile
    audio: FixtureFile


class TranscriptSegmentSchema(BaseModel):
    id: str
    call_id: str
    speaker_id: str | None = None
    speaker_name: str | None = None
    speaker_role: Literal["management", "analyst", "operator", "unknown"] | None = None
    segment_type: Literal["prepared_remarks", "analyst_question", "management_answer", "operator", "unknown"]
    start_time: float | None = Field(default=None, ge=0)
    end_time: float | None = Field(default=None, ge=0)
    text: str = Field(min_length=1)
    source: str
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check_times(self):
        if self.start_time is not None and self.end_time is not None and self.end_time < self.start_time:
            raise ValueError("end_time precedes start_time")
        return self


class TranscriptDocument(BaseModel):
    call_id: str
    format: str
    segments: list[TranscriptSegmentSchema]


class QuestionAnswerLink(BaseModel):
    question_segment_id: str
    answer_segment_id: str


class ParsedTranscript(BaseModel):
    call_id: str
    original_text: str
    format: str
    segments: list[TranscriptSegmentSchema]
    question_answer_links: list[QuestionAnswerLink]


class ImportSummary(BaseModel):
    call_id: str
    transcript_id: str
    segment_count: int
    question_count: int
    answer_count: int
    speaker_count: int


class AudioQualitySchema(BaseModel):
    duration_seconds: float = Field(ge=0)
    sample_rate_hz: int = Field(gt=0)
    channels: int = Field(gt=0)
    rms: float = Field(ge=0)
    peak: float = Field(ge=0)
    silence_fraction: float = Field(ge=0, le=1)
    clipping_fraction: float = Field(ge=0, le=1)
    status: Literal["ok", "warning"]
    warnings: list[str] = Field(default_factory=list)


class TranscriptionResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    mode: str
    model_version: str
    segments: list[TranscriptSegmentSchema]
    transcription_confidence: float | None = Field(default=None, ge=0, le=1)
    warnings: list[str] = Field(default_factory=list)


class DiarizedTurn(BaseModel):
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)
    speaker_label: str = Field(min_length=1)
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check_times(self):
        if self.end_time <= self.start_time:
            raise ValueError("diarized turn end_time must be after start_time")
        return self


class DiarizationResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    provider: str
    model_version: str
    turns: list[DiarizedTurn]
    warnings: list[str] = Field(default_factory=list)


class TextEvidence(BaseModel):
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    start_time: float | None = None
    end_time: float | None = None


class LinguisticAssessment(BaseModel):
    question_id: str
    answer_id: str
    directness_score: float = Field(ge=0, le=1)
    evasion_score: float = Field(ge=0, le=1)
    hedging_score: float = Field(ge=0, le=1)
    topic_avoidance_score: float = Field(ge=0, le=1)
    answered_directly: bool
    reasoning_summary: str
    evidence_spans: list[TextEvidence]
    confidence: float = Field(ge=0, le=1)


class ContradictionAssessment(BaseModel):
    topic: str
    prepared_segment_id: str
    answer_segment_id: str
    prepared_claim: str
    answer_text: str
    contradiction_score: float = Field(ge=0, le=1)
    explanation: str
    confidence: float = Field(ge=0, le=1)


class FeatureValue(BaseModel):
    name: str
    value: float | None
    unit: str | None
    method: str
    quality_flag: str
    error_message: str | None = None
