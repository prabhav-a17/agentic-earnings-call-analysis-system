"""Portable SQLAlchemy schema for imported material, analysis, and review."""

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Record:
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class Company(Record, Base):
    __tablename__ = "companies"
    ticker: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    exchange: Mapped[str | None] = mapped_column(String(64))


class EarningsCall(Record, Base):
    __tablename__ = "earnings_calls"
    __table_args__ = (UniqueConstraint("company_id", "fiscal_quarter", "call_date"),)
    company_id: Mapped[str] = mapped_column(ForeignKey("companies.id"), nullable=False, index=True)
    fiscal_quarter: Mapped[str] = mapped_column(String(32), nullable=False)
    call_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    workflow_state: Mapped[str] = mapped_column(String(32), default="discovered", nullable=False)
    data_quality_status: Mapped[str] = mapped_column(String(32), default="unreviewed", nullable=False)


class DataSource(Record, Base):
    __tablename__ = "data_sources"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    provider_name: Mapped[str] = mapped_column(String(100), nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    local_path: Mapped[str | None] = mapped_column(Text)
    file_type: Mapped[str] = mapped_column(String(100), nullable=False)
    collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    quality_status: Mapped[str] = mapped_column(String(32), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    licensing_notes: Mapped[str | None] = mapped_column(Text)


class AudioFile(Record, Base):
    __tablename__ = "audio_files"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    data_source_id: Mapped[str] = mapped_column(ForeignKey("data_sources.id"), nullable=False)
    duration_seconds: Mapped[float | None] = mapped_column(Float)
    sample_rate_hz: Mapped[int | None] = mapped_column(Integer)
    channels: Mapped[int | None] = mapped_column(Integer)
    quality_metrics: Mapped[dict | None] = mapped_column(JSON)


class Transcript(Record, Base):
    __tablename__ = "transcripts"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    data_source_id: Mapped[str] = mapped_column(ForeignKey("data_sources.id"), nullable=False)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    format: Mapped[str] = mapped_column(String(100), nullable=False)
    language: Mapped[str | None] = mapped_column(String(32))
    transcription_confidence: Mapped[float | None] = mapped_column(Float)


class Speaker(Record, Base):
    __tablename__ = "speakers"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    name: Mapped[str | None] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default="unknown", nullable=False)
    organization: Mapped[str | None] = mapped_column(String(255))
    identity_confidence: Mapped[float | None] = mapped_column(Float)


class TranscriptSegment(Record, Base):
    __tablename__ = "transcript_segments"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    transcript_id: Mapped[str] = mapped_column(ForeignKey("transcripts.id"), nullable=False)
    speaker_id: Mapped[str | None] = mapped_column(ForeignKey("speakers.id"))
    speaker_name: Mapped[str | None] = mapped_column(String(255))
    speaker_role: Mapped[str | None] = mapped_column(String(32))
    segment_type: Mapped[str] = mapped_column(String(32), nullable=False)
    start_time: Mapped[float | None] = mapped_column(Float)
    end_time: Mapped[float | None] = mapped_column(Float)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float)
    sequence_number: Mapped[int] = mapped_column(Integer, nullable=False)


class AnalystQuestion(Record, Base):
    __tablename__ = "analyst_questions"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    segment_id: Mapped[str] = mapped_column(ForeignKey("transcript_segments.id"), nullable=False, unique=True)
    speaker_id: Mapped[str | None] = mapped_column(ForeignKey("speakers.id"))
    topic: Mapped[str | None] = mapped_column(String(100))


class ManagementAnswer(Record, Base):
    __tablename__ = "management_answers"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    segment_id: Mapped[str] = mapped_column(ForeignKey("transcript_segments.id"), nullable=False, unique=True)
    question_id: Mapped[str | None] = mapped_column(ForeignKey("analyst_questions.id"))
    speaker_id: Mapped[str | None] = mapped_column(ForeignKey("speakers.id"))


class LinguisticFeature(Record, Base):
    __tablename__ = "linguistic_features"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    segment_id: Mapped[str | None] = mapped_column(ForeignKey("transcript_segments.id"))
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(40))
    method: Mapped[str] = mapped_column(String(100), nullable=False)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    agent_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id"))


class AcousticFeature(Record, Base):
    __tablename__ = "acoustic_features"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    segment_id: Mapped[str | None] = mapped_column(ForeignKey("transcript_segments.id"))
    audio_file_id: Mapped[str] = mapped_column(ForeignKey("audio_files.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    value: Mapped[float | None] = mapped_column(Float)
    unit: Mapped[str | None] = mapped_column(String(40))
    method: Mapped[str] = mapped_column(String(100), nullable=False)
    start_time: Mapped[float | None] = mapped_column(Float)
    end_time: Mapped[float | None] = mapped_column(Float)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    agent_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id"))


class HistoricalBaseline(Record, Base):
    __tablename__ = "historical_baselines"
    speaker_id: Mapped[str] = mapped_column(ForeignKey("speakers.id"), nullable=False, index=True)
    feature_name: Mapped[str] = mapped_column(String(100), nullable=False)
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    mean: Mapped[float | None] = mapped_column(Float)
    standard_deviation: Mapped[float | None] = mapped_column(Float)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)
    source_call_ids: Mapped[list] = mapped_column(JSON, default=list, nullable=False)


class ContradictionFlag(Record, Base):
    __tablename__ = "contradiction_flags"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    topic: Mapped[str] = mapped_column(String(100), nullable=False)
    prepared_segment_id: Mapped[str] = mapped_column(ForeignKey("transcript_segments.id"), nullable=False)
    answer_segment_id: Mapped[str] = mapped_column(ForeignKey("transcript_segments.id"), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float)
    agent_run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id"))


class Signal(Record, Base):
    __tablename__ = "signals"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    composite_score: Mapped[float | None] = mapped_column(Float)
    research_score: Mapped[float | None] = mapped_column(Float)
    research_score_version: Mapped[str | None] = mapped_column(String(100))
    research_score_weights: Mapped[dict | None] = mapped_column(JSON)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float)
    raw_features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    standardized_features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    feature_weights: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
    warnings: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    config_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    validation_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="pending_review", nullable=False)


class EvidenceSpan(Record, Base):
    __tablename__ = "evidence_spans"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    signal_id: Mapped[str | None] = mapped_column(ForeignKey("signals.id"))
    segment_id: Mapped[str] = mapped_column(ForeignKey("transcript_segments.id"), nullable=False)
    exact_text: Mapped[str] = mapped_column(Text, nullable=False)
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float | None] = mapped_column(Float)
    end_time: Mapped[float | None] = mapped_column(Float)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False)


class AgentRun(Record, Base):
    __tablename__ = "agent_runs"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    agent_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    code_version: Mapped[str] = mapped_column(String(100), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    input_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    output_refs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float)
    error_message: Mapped[str | None] = mapped_column(Text)


class ValidationResult(Record, Base):
    __tablename__ = "validation_results"
    call_id: Mapped[str] = mapped_column(ForeignKey("earnings_calls.id"), nullable=False, index=True)
    signal_id: Mapped[str | None] = mapped_column(ForeignKey("signals.id"))
    check_name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)


class HumanReview(Record, Base):
    __tablename__ = "human_reviews"
    signal_id: Mapped[str] = mapped_column(ForeignKey("signals.id"), nullable=False, index=True)
    reviewer: Mapped[str] = mapped_column(String(255), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class AuditLog(Record, Base):
    __tablename__ = "audit_logs"
    call_id: Mapped[str | None] = mapped_column(ForeignKey("earnings_calls.id"), index=True)
    actor: Mapped[str] = mapped_column(String(255), nullable=False)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_id: Mapped[str] = mapped_column(String(64), nullable=False)
    details: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)
