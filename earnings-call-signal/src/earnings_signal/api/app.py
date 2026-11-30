"""Optional local dashboard/API for signal inspection and human review."""

from datetime import date, datetime, time, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import secrets
import shutil
import tempfile
import threading
import time as monotonic_time
from queue import Empty, Queue
from typing import Literal
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pypdf import PdfReader
from sqlalchemy import or_, select
from starlette.background import BackgroundTask

from earnings_signal.config import load_config
from earnings_signal.audio.processing import (extract_clip, inspect_wav, standardize_audio,
                                              waveform_peaks)
from earnings_signal.api.callroom import build_callroom_report
from earnings_signal.annotation_bundles import export_offline_bundle
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.transcripts import import_local_transcript, parse_transcript
from earnings_signal.models import (AcousticFeature, AgentRun, AnalystQuestion, AudioFile, AuditLog,
                                    Company, DataSource, EarningsCall, EvidenceSpan, HumanReview,
                                    ManagementAnswer, Signal, Speaker, Transcript, TranscriptSegment,
                                    ValidationResult)
from earnings_signal.models.ids import stable_id
from earnings_signal.schemas import (CallSchema, CompanySchema, FixtureFile,
                                     TranscriptSegmentSchema)
from earnings_signal.features.acoustic import extract_turn_features
from earnings_signal.api.review_routes import router as review_router
from earnings_signal.api.brief_routes import router as brief_router


ROOT = Path(__file__).resolve().parents[3]
ANNOTATION_ROOT = ROOT / "data/processed/voice_annotation_batches"
UPLOAD_ROOT = ROOT / "data/processed/voice_annotation_uploads"
OFFLINE_TEMPLATE = ROOT / "src/earnings_signal/api/static/annotate_offline_template.html"
config = load_config(ROOT / "configs/signal_config.yaml")
db_url = config.paths.database_url
if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
    db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
engine = create_db_engine(db_url)
create_schema(engine)
Sessions = session_factory(engine)
app = FastAPI(title="Earnings Call Signal Review", version="0.1.0")
app.include_router(brief_router)  # trader brief API at /api/brief
app.include_router(review_router)  # Earnings Call Review Copilot at /review

MAX_UPLOAD_BYTES = 250 * 1024 * 1024
MAX_TRANSCRIPT_BYTES = 25 * 1024 * 1024
MAX_CALL_SECONDS = 3 * 60 * 60
MAX_INTERVALS_PER_BATCH = 50
MAX_CLIPS_PER_BATCH = 100
ANNOTATION_PROTOCOL_VERSION = "vocal_delivery_uncertainty_v1"


class ReviewInput(BaseModel):
    reviewer: str = Field(min_length=1, max_length=255)
    decision: str
    notes: str | None = None


class TickerResearchRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=10, pattern=r"^[A-Za-z0-9.^_-]+$")
    company_name: str | None = Field(default=None, max_length=255)
    max_calls: int = Field(default=6, ge=1, le=20)
    transcribe_all: bool = False
    dry_run: bool = False


class SpeakerIdentityReviewInput(BaseModel):
    reviewer: str = Field(min_length=1, max_length=255)
    decision: Literal["verified", "unverified"]
    confirmed_name: str | None = Field(default=None, min_length=1, max_length=255)
    confirmed_role: Literal["management", "analyst", "operator", "unknown"] | None = None
    notes: str = Field(min_length=5, max_length=4000)

    @model_validator(mode="after")
    def verified_identity_needs_label(self):
        if not self.reviewer.strip() or len(self.notes.strip()) < 5:
            raise ValueError("reviewer and notes must contain non-whitespace text")
        if self.confirmed_name is not None:
            self.confirmed_name = self.confirmed_name.strip()
        if self.decision == "verified" and (not self.confirmed_name or self.confirmed_role is None):
            raise ValueError("verified identity requires a confirmed name and role")
        return self


class TranscriptAlignmentReviewInput(BaseModel):
    reviewer: str = Field(min_length=1, max_length=255)
    start_time: float = Field(ge=0, allow_inf_nan=False)
    end_time: float = Field(gt=0, allow_inf_nan=False)
    notes: str = Field(min_length=5, max_length=4000)

    @model_validator(mode="after")
    def validate_review_text_and_range(self):
        if not self.reviewer.strip() or len(self.notes.strip()) < 5:
            raise ValueError("reviewer and notes must contain non-whitespace text")
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be later than start_time")
        return self


class VoiceRating(BaseModel):
    clip_id: str
    rating: int | None = Field(default=None, ge=1, le=5)
    audio_quality: str = "good"


class VoiceRatingSubmission(BaseModel):
    annotator_code: str = Field(min_length=1, max_length=80, pattern=r"^\S(?:.*\S)?$")
    ratings: list[VoiceRating] = Field(min_length=1, max_length=MAX_CLIPS_PER_BATCH)


class SelectedVoiceInterval(BaseModel):
    start_time: float = Field(ge=0, allow_inf_nan=False)
    end_time: float = Field(gt=0, allow_inf_nan=False)
    speaker_code: str = Field(min_length=1, max_length=40, pattern=r"^\S(?:.*\S)?$")


class UploadedCallBatchRequest(BaseModel):
    intervals: list[SelectedVoiceInterval] = Field(min_length=1, max_length=MAX_INTERVALS_PER_BATCH)
    clip_seconds: float = Field(default=8.0, ge=3.0, le=30.0, allow_inf_nan=False)
    clips_per_speaker: int = Field(default=6, ge=1, le=30)


class OrganizerDraftInput(BaseModel):
    intervals: list[SelectedVoiceInterval] = Field(default_factory=list, max_length=MAX_INTERVALS_PER_BATCH)
    clip_seconds: float = Field(default=8.0, ge=3.0, le=30.0, allow_inf_nan=False)
    clips_per_speaker: int = Field(default=6, ge=1, le=30)


class UploadedCallMetadata(BaseModel):
    company_name: str = Field(min_length=1, max_length=255)
    ticker: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9.^_-]+$")
    fiscal_quarter: str = Field(min_length=1, max_length=32)
    call_date: date
    source_url: str | None = Field(default=None, max_length=2000)
    licensing_notes: str = Field(min_length=1, max_length=4000)

    @field_validator("company_name", "ticker", "fiscal_quarter", "licensing_notes")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value must not be blank")
        return value

    @field_validator("source_url")
    @classmethod
    def strip_source_url(cls, value: str | None) -> str | None:
        return value.strip() or None if value is not None else None


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "src/earnings_signal/api/static/index.html")


@app.get("/annotate", include_in_schema=False)
def voice_annotation_page():
    return FileResponse(ROOT / "src/earnings_signal/api/static/annotate.html")


@app.get("/prepare", include_in_schema=False)
def prepare_annotation_page():
    return FileResponse(ROOT / "src/earnings_signal/api/static/prepare.html")


@app.get("/research", include_in_schema=False)
def research_page():
    return FileResponse(ROOT / "src/earnings_signal/api/static/research.html")


@app.get("/callroom", include_in_schema=False)
def callroom_page():
    path = ROOT.parent / "callroom_sp500_validation.html"
    if not path.is_file():
        raise HTTPException(404, "Callroom page is not present in the project workspace")
    return FileResponse(path)


@app.get("/api/callroom/{call_id}")
def callroom_call_report(call_id: str):
    if not call_id or len(call_id) > 100 or not all(char.isalnum() or char in "-_" for char in call_id):
        raise HTTPException(404, "call report not found")
    with Sessions() as db:
        try:
            return build_callroom_report(db, call_id, ROOT, config.models.linguistic)
        except LookupError as exc:
            raise HTTPException(404, "call report not found") from exc


def _run_ticker_research(run_id: str, request: TickerResearchRequest) -> None:
    import subprocess
    import sys
    run_root = ROOT / "data/outputs/ticker_agent_runs"
    run_root.mkdir(parents=True, exist_ok=True)
    status_path = run_root / f"{run_id}.json"
    status_path.write_text(json.dumps({"run_id": run_id, "status": "running",
                                      "ticker": request.ticker.upper(),
                                      "started_at": datetime.now(timezone.utc).isoformat()}, indent=2),
                          encoding="utf-8")
    command = [sys.executable, "scripts/run_ticker_agent.py", request.ticker.upper(),
               "--max-calls", str(request.max_calls)]
    if request.company_name:
        command.extend(["--company-name", request.company_name])
    if request.transcribe_all:
        command.append("--transcribe-all")
    if request.dry_run:
        command.append("--dry-run")
    try:
        started = monotonic_time.monotonic()
        started_wall = datetime.now(timezone.utc).timestamp()
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        output_queue: Queue = Queue()

        def collect_output() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                output_queue.put(line.rstrip())
            output_queue.put(None)

        reader = threading.Thread(target=collect_output, daemon=True)
        reader.start()
        lines: list[str] = []
        stream_closed = False
        while process.poll() is None or not stream_closed or not output_queue.empty():
            try:
                line = output_queue.get(timeout=1.0)
                if line is None:
                    stream_closed = True
                else:
                    lines.append(line)
                    lines = lines[-80:]
            except Empty:
                pass
            status_path.write_text(json.dumps({
                "run_id": run_id, "ticker": request.ticker.upper(), "status": "running",
                "command": command, "elapsed_seconds": round(monotonic_time.monotonic() - started),
                "latest_output": lines[-12:], "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2), encoding="utf-8")
        reader.join(timeout=1)
        return_code = process.wait()
        runner_manifests = sorted(
            (path for path in (ROOT / "data/outputs").glob(
                f"ticker_agent_{request.ticker.lower()}_*.json")
             if path.stat().st_mtime >= started_wall - 2),
            key=lambda path: path.stat().st_mtime, reverse=True,
        )
        runner_result = None
        if runner_manifests:
            try:
                runner_result = json.loads(runner_manifests[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                runner_result = None
        run_status = "completed" if return_code == 0 else "failed"
        if runner_result and runner_result.get("status") == "partially_completed":
            run_status = "partially_completed"
        payload = {"run_id": run_id, "ticker": request.ticker.upper(),
                   "status": run_status,
                   "return_code": return_code, "command": command,
                   "elapsed_seconds": round(monotonic_time.monotonic() - started),
                   "stdout": "\n".join(lines)[-12000:],
                   "runner_manifest": str(runner_manifests[0]) if runner_manifests else None,
                   "call_ids": runner_result.get("call_ids") if runner_result else None,
                   "run_warnings": runner_result.get("warnings") if runner_result else None,
                   "processing_results": runner_result.get("processing_results") if runner_result else None,
                   "finished_at": datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        payload = {"run_id": run_id, "ticker": request.ticker.upper(), "status": "failed",
                   "error": f"{type(exc).__name__}: {exc}",
                   "finished_at": datetime.now(timezone.utc).isoformat()}
    status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


@app.post("/api/research")
def start_ticker_research(request: TickerResearchRequest, background_tasks: BackgroundTasks):
    run_root = ROOT / "data/outputs/ticker_agent_runs"
    run_root.mkdir(parents=True, exist_ok=True)
    for previous in run_root.glob("*.json"):
        try:
            state = json.loads(previous.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (state.get("ticker") == request.ticker.upper()
                and state.get("status") in {"queued", "running"}):
            raise HTTPException(409, f"A {request.ticker.upper()} research run is already active ({state.get('run_id')}).")
    run_id = uuid4().hex[:12]
    (run_root / f"{run_id}.json").write_text(json.dumps({
        "run_id": run_id, "ticker": request.ticker.upper(), "status": "queued",
        "queued_at": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    background_tasks.add_task(_run_ticker_research, run_id, request)
    return {"run_id": run_id, "status": "queued", "status_url": f"/api/research/{run_id}"}


@app.get("/api/research/{run_id}")
def ticker_research_status(run_id: str):
    if not run_id.isalnum() or len(run_id) != 12:
        raise HTTPException(404, "research run not found")
    path = ROOT / "data/outputs/ticker_agent_runs" / f"{run_id}.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(404, "research run not found") from exc
    q_and_a_reviews, contradictions, feature_comparisons = [], [], []
    for call_id in state.get("call_ids") or []:
        baseline_files = sorted((ROOT / "data/outputs").glob(
            f"{call_id}_baselines_*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
        if baseline_files:
            try:
                baseline = json.loads(baseline_files[0].read_text(encoding="utf-8"))
                feature_comparisons.extend(baseline.get("features") or [])
            except (OSError, json.JSONDecodeError):
                pass
        candidates = sorted((ROOT / "data/processed").glob(
            f"{call_id}_linguistic_assessments_*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
        if not candidates:
            continue
        artifact = None
        for candidate in candidates:
            try:
                parsed = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if artifact is None or parsed.get("assessments"):
                artifact = parsed
            if parsed.get("assessments"):
                break
        if artifact is None:
            continue
        contradictions.extend(artifact.get("potential_inconsistencies") or [])
        with Sessions() as db:
            for assessment in artifact.get("assessments") or []:
                question = db.get(TranscriptSegment, assessment.get("question_id"))
                answer = db.get(TranscriptSegment, assessment.get("answer_id"))
                if question is None or answer is None:
                    continue
                q_and_a_reviews.append({
                    "call_id": call_id, "method": artifact.get("method"),
                    "question": question.text, "answer": answer.text,
                    "speaker": answer.speaker_name,
                    "answer_start": answer.start_time,
                    "answer_end": answer.end_time,
                    "audio_url": (f"/api/calls/{call_id}/segments/{answer.id}/review-audio"
                                  if answer.start_time is not None and answer.end_time is not None else None),
                    "directness_score": assessment.get("directness_score"),
                    "evasion_score": assessment.get("evasion_score"),
                    "hedging_score": assessment.get("hedging_score"),
                    "topic_avoidance_score": assessment.get("topic_avoidance_score"),
                    "answered_directly": assessment.get("answered_directly"),
                    "reasoning_summary": assessment.get("reasoning_summary"),
                    "confidence": assessment.get("confidence"),
                    "evidence_spans": assessment.get("evidence_spans") or [],
                })
    state["q_and_a_reviews"] = q_and_a_reviews
    state["potential_inconsistencies"] = contradictions
    state["feature_comparisons"] = feature_comparisons
    return state


def _annotation_batch(batch_id: str) -> tuple[Path, dict]:
    if not batch_id.startswith("batch_") or Path(batch_id).name != batch_id:
        raise HTTPException(404, "annotation batch not found")
    batch_root = ANNOTATION_ROOT / batch_id
    try:
        manifest = json.loads((batch_root / "batch.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(404, "annotation batch not found")
    return batch_root, manifest


def _uploaded_call(call_id: str) -> tuple[Path, dict]:
    if not call_id.startswith("call_") or Path(call_id).name != call_id:
        raise HTTPException(404, "uploaded call not found")
    call_root = UPLOAD_ROOT / call_id
    try:
        metadata = json.loads((call_root / "private_metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(404, "uploaded call not found")
    return call_root, metadata


def _validate_selected_intervals(intervals: list[SelectedVoiceInterval], duration: float,
                                 clip_seconds: float) -> list[SelectedVoiceInterval]:
    ordered = sorted(intervals, key=lambda item: item.start_time)
    prior_end = -1.0
    for interval in ordered:
        if interval.end_time > duration or interval.end_time <= interval.start_time:
            raise HTTPException(422, "Every interval must be within the uploaded call and have positive duration")
        if interval.end_time - interval.start_time < clip_seconds:
            raise HTTPException(422, f"Each interval must be at least {clip_seconds:g} seconds")
        if interval.start_time < prior_end:
            raise HTTPException(422, "Selected intervals cannot overlap")
        prior_end = interval.end_time
    return ordered


@app.post("/api/annotation-calls")
async def upload_annotation_call(
    audio: UploadFile = File(...), transcript: UploadFile | None = File(default=None),
    internal_label: str = Form(default=""),
    company_name: str = Form(...), ticker: str = Form(...),
    fiscal_quarter: str = Form(...), call_date: str = Form(...),
    source_url: str | None = Form(default=None),
    transcript_source_url: str | None = Form(default=None),
    licensing_notes: str = Form(...),
):
    try:
        call_metadata = UploadedCallMetadata.model_validate({
            "company_name": company_name, "ticker": ticker, "fiscal_quarter": fiscal_quarter,
            "call_date": call_date, "source_url": source_url,
            "licensing_notes": licensing_notes,
        })
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    call_timestamp = datetime.combine(call_metadata.call_date, time.min, tzinfo=timezone.utc)
    normalized_ticker = call_metadata.ticker.upper()
    with Sessions() as db:
        existing_company = db.scalar(select(Company).where(Company.ticker == normalized_ticker))
        existing_call = None
        if existing_company is not None:
            existing_call = db.scalar(select(EarningsCall).where(
                EarningsCall.company_id == existing_company.id,
                EarningsCall.fiscal_quarter == call_metadata.fiscal_quarter,
                EarningsCall.call_date == call_timestamp,
            ))
        if existing_call:
            raise HTTPException(409, f"This call is already registered as {existing_call.id}")
    call_id = "call_" + uuid4().hex[:12]
    transcript_bytes = None
    transcript_file_type = None
    transcript_suffix = None
    transcript_raw_text = None
    if transcript is not None and transcript.filename:
        transcript_suffix = Path(transcript.filename).suffix.lower()
        transcript_types = {".txt": "text/plain", ".json": "application/json",
                            ".vtt": "text/vtt", ".srt": "application/x-subrip",
                            ".pdf": "application/pdf"}
        transcript_file_type = transcript_types.get(transcript_suffix)
        if transcript_file_type is None:
            await transcript.close()
            raise HTTPException(415, "Transcript must be a PDF, TXT, JSON, VTT, or SRT file")
        try:
            transcript_bytes = await transcript.read(MAX_TRANSCRIPT_BYTES + 1)
        finally:
            await transcript.close()
        if not transcript_bytes:
            raise HTTPException(400, "The uploaded transcript is empty")
        if len(transcript_bytes) > MAX_TRANSCRIPT_BYTES:
            raise HTTPException(413, "Transcript upload limit is 25 MB")
        try:
            if transcript_file_type == "application/pdf":
                transcript_raw_text = "\n".join(
                    page.extract_text() or "" for page in PdfReader(BytesIO(transcript_bytes)).pages)
            else:
                try:
                    transcript_raw_text = transcript_bytes.decode("utf-8-sig")
                except UnicodeDecodeError:
                    transcript_raw_text = transcript_bytes.decode("cp1252")
            if not transcript_raw_text.strip():
                raise ValueError("transcript contains no extractable text")
            parse_transcript(transcript_raw_text, transcript_file_type, call_id)
        except Exception as exc:
            raise HTTPException(422, f"Could not parse this transcript: {exc}") from exc
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".mp4", ".aac"}:
        raise HTTPException(415, "Upload a WAV, MP3, M4A, MP4, or AAC audio file")
    call_root = UPLOAD_ROOT / call_id
    call_root.mkdir(parents=True, exist_ok=False)
    source_path = call_root / f"source{suffix}"
    digest = hashlib.sha256()
    size = 0
    max_bytes = MAX_UPLOAD_BYTES
    try:
        with source_path.open("wb") as output:
            while chunk := await audio.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    shutil.rmtree(call_root, ignore_errors=True)
                    raise HTTPException(413, "Audio upload limit is 250 MB")
                output.write(chunk)
                digest.update(chunk)
    finally:
        await audio.close()
    if size == 0:
        shutil.rmtree(call_root, ignore_errors=True)
        raise HTTPException(400, "The uploaded audio file is empty")
    standardized_path = call_root / f"standardized_{config.audio.target_sample_rate}hz_mono.wav"
    try:
        standardize_audio(source_path, standardized_path,
                          target_sample_rate=config.audio.target_sample_rate)
        quality = inspect_wav(standardized_path,
                              minimum_duration_seconds=config.audio.minimum_duration_seconds,
                              maximum_silence_fraction=config.audio.maximum_silence_fraction)
    except Exception as exc:
        shutil.rmtree(call_root, ignore_errors=True)
        raise HTTPException(422, f"Could not read this audio file: {exc}") from exc
    if quality.duration_seconds > MAX_CALL_SECONDS:
        shutil.rmtree(call_root, ignore_errors=True)
        raise HTTPException(413, "Audio calls longer than 3 hours are not supported")
    source_id = stable_id("source", call_id, digest.hexdigest())
    audio_id = stable_id("audio", call_id, digest.hexdigest())
    transcript_digest = hashlib.sha256(transcript_bytes).hexdigest() if transcript_bytes else None
    collected_at = datetime.now(timezone.utc)
    metadata = {"call_id": call_id, "internal_label": internal_label.strip()[:160],
                "company_name": call_metadata.company_name, "ticker": normalized_ticker,
                "fiscal_quarter": call_metadata.fiscal_quarter,
                "call_date": call_metadata.call_date.isoformat(),
                "source_url": call_metadata.source_url,
                "transcript_source_url": transcript_source_url,
                "licensing_notes": call_metadata.licensing_notes,
                "original_filename": Path(audio.filename or "audio").name,
                "source_sha256": digest.hexdigest(), "source_bytes": size,
                "duration_seconds": quality.duration_seconds,
                "audio_quality": quality.model_dump(mode="json"),
                "standardized_path": str(standardized_path),
                "created_at": collected_at.isoformat(),
                "data_source_id": source_id, "audio_file_id": audio_id}
    transcript_source = None
    if transcript_bytes and transcript_suffix and transcript_file_type and transcript_digest:
        transcript_path = call_root / f"transcript{transcript_suffix}"
        transcript_path.write_bytes(transcript_bytes)
        transcript_source = FixtureFile(
            path=str(transcript_path), provider_name="local_organizer_upload",
            file_type=transcript_file_type, source_url=transcript_source_url,
            licensing_notes=call_metadata.licensing_notes, quality_status="unreviewed",
            content_hash=f"sha256:{transcript_digest}", collected_at=collected_at,
        )
        metadata["transcript_original_filename"] = Path(transcript.filename).name
        metadata["transcript_sha256"] = transcript_digest
        metadata["transcript_file_type"] = transcript_file_type
    elif transcript is not None:
        await transcript.close()
    (call_root / "private_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    company_id = existing_company.id if existing_company else stable_id("company", normalized_ticker)
    try:
        with Sessions.begin() as db:
            company = db.get(Company, company_id)
            if company is None:
                db.add(Company(id=company_id, ticker=normalized_ticker, name=call_metadata.company_name))
            db.add(EarningsCall(id=call_id, company_id=company_id,
                                fiscal_quarter=call_metadata.fiscal_quarter,
                                call_date=call_timestamp, workflow_state="downloaded",
                                data_quality_status=quality.status))
            db.add(DataSource(
                id=source_id, call_id=call_id, provider_name="local_organizer_upload",
                source_url=call_metadata.source_url, local_path=str(source_path),
                file_type=f"audio/{suffix.removeprefix('.')}", collected_at=collected_at,
                quality_status=quality.status, content_hash=f"sha256:{digest.hexdigest()}",
                licensing_notes=call_metadata.licensing_notes,
            ))
            db.add(AudioFile(
                id=audio_id, call_id=call_id, data_source_id=source_id,
                duration_seconds=quality.duration_seconds,
                sample_rate_hz=quality.sample_rate_hz, channels=quality.channels,
                quality_metrics={**quality.model_dump(mode="json"),
                                 "standardized_path": str(standardized_path)},
            ))
        transcript_summary = None
        if transcript_source is not None:
            transcript_summary = import_local_transcript(
                Sessions,
                CompanySchema(id=company_id, ticker=normalized_ticker, name=call_metadata.company_name),
                CallSchema(id=call_id, company_id=company_id,
                           fiscal_quarter=call_metadata.fiscal_quarter, call_date=call_timestamp),
                transcript_source, transcript_source.path,
            )
    except Exception as exc:
        with Sessions() as db:
            call_was_registered = db.get(EarningsCall, call_id) is not None
        if not call_was_registered:
            shutil.rmtree(call_root, ignore_errors=True)
        detail = (f"Call audio was registered, but transcript import failed: {exc}"
                  if call_was_registered else f"Could not register uploaded call metadata: {exc}")
        raise HTTPException(409, detail) from exc
    return {"call_id": call_id, "company": call_metadata.company_name,
            "ticker": normalized_ticker, "fiscal_quarter": call_metadata.fiscal_quarter,
            "call_date": call_metadata.call_date.isoformat(),
            "data_source_id": source_id, "audio_file_id": audio_id,
            "transcript_id": transcript_summary.transcript_id if transcript_summary else None,
            "transcript_segments": transcript_summary.segment_count if transcript_summary else 0,
            "duration_seconds": quality.duration_seconds,
            "audio_quality": quality.status, "warnings": quality.warnings,
            "audio_url": f"/api/annotation-calls/{call_id}/audio"}


@app.get("/api/annotation-calls/{call_id}/audio")
def preview_uploaded_call(call_id: str):
    call_root, metadata = _uploaded_call(call_id)
    return FileResponse(Path(metadata["standardized_path"]), media_type="audio/wav")


@app.get("/api/annotation-drafts")
def list_organizer_drafts():
    """List resumable local drafts for the organizer; never used in reviewer exports."""
    drafts = []
    if not UPLOAD_ROOT.is_dir():
        return {"drafts": []}
    for call_root in sorted(UPLOAD_ROOT.glob("call_*"), key=lambda path: path.stat().st_mtime,
                            reverse=True):
        try:
            metadata = json.loads((call_root / "private_metadata.json").read_text(encoding="utf-8"))
            draft = json.loads((call_root / "draft.json").read_text(encoding="utf-8"))
            if draft.get("call_id") != call_root.name:
                continue
            drafts.append({"call_id": call_root.name, "company": metadata["company_name"],
                           "ticker": metadata["ticker"], "fiscal_quarter": metadata["fiscal_quarter"],
                           "call_date": metadata["call_date"], "saved_at": draft["saved_at"],
                           "interval_count": len(draft["intervals"])})
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return {"drafts": drafts}


@app.get("/api/annotation-calls/{call_id}/draft")
def get_organizer_draft(call_id: str):
    call_root, metadata = _uploaded_call(call_id)
    path = call_root / "draft.json"
    try:
        draft = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        draft = {"call_id": call_id, "intervals": [], "clip_seconds": 8.0,
                 "clips_per_speaker": 6, "saved_at": None}
    if draft.get("call_id") != call_id:
        raise HTTPException(409, "saved draft does not match this call")
    return {**draft, "company": metadata["company_name"], "ticker": metadata["ticker"],
            "fiscal_quarter": metadata["fiscal_quarter"], "call_date": metadata["call_date"],
            "duration_seconds": metadata["duration_seconds"],
            "audio_url": f"/api/annotation-calls/{call_id}/audio"}


@app.put("/api/annotation-calls/{call_id}/draft")
def save_organizer_draft(call_id: str, draft: OrganizerDraftInput):
    call_root, metadata = _uploaded_call(call_id)
    ordered = _validate_selected_intervals(
        draft.intervals, float(metadata["duration_seconds"]), draft.clip_seconds)
    payload = {"call_id": call_id, "intervals": [item.model_dump(mode="json") for item in ordered],
               "clip_seconds": draft.clip_seconds,
               "clips_per_speaker": draft.clips_per_speaker,
               "saved_at": datetime.now(timezone.utc).isoformat()}
    path = call_root / "draft.json"
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp_path, path)
    return {"saved_at": payload["saved_at"], "interval_count": len(ordered)}


@app.get("/api/annotation-calls/{call_id}/waveform")
def uploaded_call_waveform(call_id: str):
    call_root, metadata = _uploaded_call(call_id)
    path = Path(metadata["standardized_path"])
    if call_root.resolve() not in path.resolve().parents:
        raise HTTPException(404, "uploaded audio is unavailable")
    if not path.is_file():
        raise HTTPException(404, "uploaded audio is unavailable")
    try:
        return waveform_peaks(path, maximum_points=2400)
    except Exception as exc:
        raise HTTPException(422, f"Could not calculate waveform: {exc}") from exc


@app.post("/api/annotation-calls/{call_id}/batches")
def create_uploaded_call_batch(call_id: str, request: UploadedCallBatchRequest):
    call_root, metadata = _uploaded_call(call_id)
    duration = float(metadata["duration_seconds"])
    ordered = _validate_selected_intervals(request.intervals, duration, request.clip_seconds)
    grouped = {}
    for interval in ordered:
        grouped.setdefault(interval.speaker_code.strip(), []).append(interval)
    if any(not code for code in grouped):
        raise HTTPException(422, "Every interval needs a speaker code such as voice_1")

    rng = random.Random()
    selections = []
    for speaker_code, intervals in sorted(grouped.items()):
        windows = []
        for interval in intervals:
            start = interval.start_time
            while start + request.clip_seconds <= interval.end_time + 1e-6:
                windows.append((start, start + request.clip_seconds))
                start += request.clip_seconds
        rng.shuffle(windows)
        selections.extend((speaker_code, start, end)
                          for start, end in windows[:request.clips_per_speaker])
    if not selections:
        raise HTTPException(422, "No complete clips fit in the selected intervals")
    if len(selections) > MAX_CLIPS_PER_BATCH:
        raise HTTPException(422, f"A batch may contain at most {MAX_CLIPS_PER_BATCH} clips; shorten intervals or reduce clips per speaker")

    batch_id = "batch_" + uuid4().hex[:12]
    batch_root = ANNOTATION_ROOT / batch_id
    clips_dir = batch_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=False)
    public_clips, private_key = [], {}
    try:
        for speaker_code, start, end in selections:
            clip_id = secrets.token_hex(6)
            filename = f"{clip_id}.wav"
            extract_clip(metadata["standardized_path"], clips_dir / filename, start, end)
            public_clips.append({"clip_id": clip_id, "audio_file": filename})
            private_key[clip_id] = {"call_id": call_id, "internal_label": metadata["internal_label"],
                                    "speaker_code": speaker_code, "start_time": round(start, 3),
                                    "end_time": round(end, 3),
                                    "speaker_identity_status": "organizer_labeled_not_voice_verified"}
    except Exception as exc:
        shutil.rmtree(batch_root, ignore_errors=True)
        raise HTTPException(422, f"Could not extract selected audio clips: {exc}") from exc
    rng.shuffle(public_clips)
    public_manifest = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(),
                       "annotation_protocol_version": ANNOTATION_PROTOCOL_VERSION,
                       "clip_seconds": request.clip_seconds,
                       "clip_count": len(public_clips), "clips": public_clips}
    (batch_root / "batch.json").write_text(json.dumps(public_manifest, indent=2), encoding="utf-8")
    (batch_root / "private_key.json").write_text(json.dumps({"batch_id": batch_id,
                                                                "call_id": call_id,
                                                                "speaker_identity_status": "organizer_labeled_not_voice_verified",
                                                                "clip_key": private_key}, indent=2),
                                                  encoding="utf-8")
    (batch_root / "ratings.json").write_text(json.dumps({"batch_id": batch_id, "ratings": []}, indent=2),
                                               encoding="utf-8")
    bundle_path = ROOT / "data/outputs" / f"voice_annotation_{batch_id}.zip"
    export_offline_bundle(batch_root, OFFLINE_TEMPLATE, bundle_path)
    return {"batch_id": batch_id, "clip_count": len(public_clips),
            "clip_seconds": request.clip_seconds,
            "bundle_url": f"/api/annotation-batches/{batch_id}/bundle"}


@app.get("/api/annotation-batches/{batch_id}")
def get_annotation_batch(batch_id: str):
    _, manifest = _annotation_batch(batch_id)
    return {"batch_id": batch_id, "clip_seconds": manifest["clip_seconds"],
            "clip_count": manifest["clip_count"],
            "clips": [{"clip_id": clip["clip_id"],
                       "audio_url": f"/api/annotation-batches/{batch_id}/clips/{clip['clip_id']}"}
                      for clip in manifest["clips"]]}


@app.get("/api/annotation-batches")
def list_annotation_batches():
    """Organizer-only local index; deliberately omits private call/speaker mappings."""
    batches = []
    if not ANNOTATION_ROOT.is_dir():
        return {"batches": []}
    for batch_root in sorted(ANNOTATION_ROOT.glob("batch_*"), key=lambda path: path.stat().st_mtime,
                             reverse=True):
        try:
            manifest = json.loads((batch_root / "batch.json").read_text(encoding="utf-8"))
            ratings = json.loads((batch_root / "ratings.json").read_text(encoding="utf-8"))
            if manifest.get("batch_id") != batch_root.name:
                continue
            rows = ratings.get("ratings", [])
            history = ratings.get("submission_history", [])
            merged_path = batch_root / "merged_ratings.json"
            report_path = batch_root / "interrater_report.json"
            report, merged = {}, {}
            try:
                if report_path.is_file() and merged_path.is_file():
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    merged = json.loads(merged_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                report, merged = {}, {}
            merged_summary = merged.get("report") if isinstance(merged, dict) else None
            is_merged = (isinstance(report, dict) and isinstance(merged_summary, dict) and
                         report.get("batch_id") == batch_root.name and
                         merged_summary.get("batch_id") == batch_root.name)
            batches.append({
                "batch_id": batch_root.name,
                "created_at": manifest.get("created_at"),
                "clip_count": int(manifest.get("clip_count", len(manifest.get("clips", [])))),
                "rating_count": int(report.get("rating_count", len(rows))) if is_merged else len(rows),
                "usable_rating_count": report.get("usable_rating_count") if is_merged else None,
                "reviewer_count": (int(report.get("rater_count", 0)) if is_merged else
                                   len({row.get("annotator_code") for row in rows
                                        if row.get("annotator_code")})),
                "submission_count": len(history),
                "merge_status": "merged" if is_merged else "not_merged",
                "mean_pairwise_quadratic_weighted_kappa": (
                    report.get("mean_pairwise_quadratic_weighted_kappa") if is_merged else None),
                "bundle_available": (ROOT / "data/outputs" / f"voice_annotation_{batch_root.name}.zip").is_file(),
            })
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return {"batches": batches}


@app.get("/api/annotation-batches/{batch_id}/bundle")
def download_annotation_bundle(batch_id: str):
    _annotation_batch(batch_id)
    path = ROOT / "data/outputs" / f"voice_annotation_{batch_id}.zip"
    if not path.is_file():
        raise HTTPException(404, "reviewer bundle not found")
    return FileResponse(path, media_type="application/zip", filename=path.name)


@app.get("/api/annotation-batches/{batch_id}/clips/{clip_id}")
def get_annotation_clip(batch_id: str, clip_id: str):
    batch_root, manifest = _annotation_batch(batch_id)
    clip = next((item for item in manifest["clips"] if item["clip_id"] == clip_id), None)
    if clip is None:
        raise HTTPException(404, "clip not found")
    return FileResponse(batch_root / "clips" / clip["audio_file"], media_type="audio/wav")


@app.post("/api/annotation-batches/{batch_id}/ratings")
def save_voice_ratings(batch_id: str, submission: VoiceRatingSubmission):
    batch_root, manifest = _annotation_batch(batch_id)
    valid_ids = {clip["clip_id"] for clip in manifest["clips"]}
    if len({item.clip_id for item in submission.ratings}) != len(submission.ratings):
        raise HTTPException(422, "duplicate clip IDs in submission")
    for item in submission.ratings:
        if item.clip_id not in valid_ids:
            raise HTTPException(422, "rating references an unknown clip")
        if item.audio_quality not in {"good", "poor", "unratable"}:
            raise HTTPException(422, "audio_quality must be good, poor, or unratable")
        if item.audio_quality == "good" and item.rating is None:
            raise HTTPException(422, "a good-quality clip needs a 1–5 rating")
        if item.audio_quality != "good" and item.rating is not None:
            raise HTTPException(422, "poor or unratable clips must not have a confidence rating")
    ratings_path = batch_root / "ratings.json"
    try:
        saved = json.loads(ratings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        saved = {"batch_id": batch_id, "ratings": []}
    now = datetime.now(timezone.utc).isoformat()
    values = saved.setdefault("ratings", [])
    submission_id = "submission_" + uuid4().hex
    saved.setdefault("submission_history", []).append({
        "submission_id": submission_id,
        "annotator_code": submission.annotator_code,
        "submitted_at": now,
        "ratings": [item.model_dump(mode="json") for item in submission.ratings],
    })
    for item in submission.ratings:
        value = {"annotator_code": submission.annotator_code, "clip_id": item.clip_id,
                 "perceived_uncertainty_rating": item.rating,
                 "audio_quality": item.audio_quality, "saved_at": now}
        match = next((i for i, old in enumerate(values)
                      if old["annotator_code"] == submission.annotator_code
                      and old["clip_id"] == item.clip_id), None)
        if match is None:
            values.append(value)
        else:
            values[match] = value
    temp_path = ratings_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    os.replace(temp_path, ratings_path)
    return {"batch_id": batch_id, "annotator_code": submission.annotator_code,
            "saved_count": len(submission.ratings), "submission_id": submission_id}


@app.get("/api/calls/{call_id}/speakers")
def list_call_speakers(call_id: str):
    """Return transcript-labeled speakers and turns for a local identity check."""
    with Sessions() as db:
        if db.get(EarningsCall, call_id) is None:
            raise HTTPException(404, "call not found")
        speakers = db.scalars(select(Speaker).where(Speaker.call_id == call_id)
                              .order_by(Speaker.name, Speaker.id)).all()
        result = []
        for speaker in speakers:
            segments = db.scalars(select(TranscriptSegment).where(
                TranscriptSegment.call_id == call_id,
                TranscriptSegment.speaker_id == speaker.id,
            ).order_by(TranscriptSegment.sequence_number)).all()
            result.append({"speaker_id": speaker.id, "name": speaker.name, "role": speaker.role,
                           "identity_confidence": speaker.identity_confidence,
                           "segments": [{"segment_id": segment.id,
                                         "segment_type": segment.segment_type,
                                         "start_time": segment.start_time,
                                         "end_time": segment.end_time,
                                         "text": segment.text,
                                         "audio_url": (f"/api/calls/{call_id}/segments/{segment.id}/review-audio"
                                                       if segment.start_time is not None and segment.end_time is not None
                                                       else None)} for segment in segments]})
        return {"call_id": call_id, "speakers": result}


@app.get("/api/calls/{call_id}/segments/{segment_id}/review-audio")
def get_speaker_review_audio(call_id: str, segment_id: str, feature_window: bool = False):
    with Sessions() as db:
        segment = db.get(TranscriptSegment, segment_id)
        if segment is None or segment.call_id != call_id:
            raise HTTPException(404, "transcript segment not found")
        aligned = db.scalars(select(AcousticFeature).where(
            AcousticFeature.call_id == call_id,
            AcousticFeature.segment_id == segment_id,
            AcousticFeature.quality_flag.in_({"text_audio_aligned", "human_alignment_reviewed"}),
            AcousticFeature.start_time.is_not(None),
            AcousticFeature.end_time.is_not(None),
        ).limit(1)).first()
        start_time = segment.start_time if segment.start_time is not None else (aligned.start_time if aligned else None)
        end_time = segment.end_time if segment.end_time is not None else (aligned.end_time if aligned else None)
        if feature_window:
            if aligned is None:
                raise HTTPException(422, "No aligned feature window for this answer")
            start_time, end_time = aligned.start_time, aligned.end_time
        if start_time is None or end_time is None or end_time <= start_time:
            raise HTTPException(422, "segment has no valid audio timestamps")
        audio_rows = db.scalars(select(AudioFile).where(AudioFile.call_id == call_id)
                                .order_by(AudioFile.created_at.desc())).all()
        if feature_window:
            audio_rows = [row for row in audio_rows if row.id == aligned.audio_file_id]
        elif aligned is not None:
            audio_rows.sort(key=lambda row: row.id != aligned.audio_file_id)
        audio_path = next((Path((row.quality_metrics or {}).get("standardized_path", ""))
                           for row in audio_rows
                           if (row.quality_metrics or {}).get("standardized_path") and
                           Path((row.quality_metrics or {})["standardized_path"]).is_file()), None)
        audio_duration = next((row.duration_seconds for row in audio_rows if row.duration_seconds), None)
    if audio_path is None:
        raise HTTPException(404, "standardized local audio is unavailable")
    start_time = float(start_time)
    end_time = min(float(end_time), start_time + 180.0)
    if audio_duration is None or end_time > audio_duration:
        raise HTTPException(422, "segment timestamps exceed the registered audio duration")
    temp_dir = Path(tempfile.mkdtemp(prefix="earnings-speaker-review-"))
    clip_path = temp_dir / "turn.wav"
    try:
        extract_clip(audio_path, clip_path, start_time, end_time)
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(422, f"Could not create review excerpt: {exc}") from exc
    return FileResponse(clip_path, media_type="audio/wav", filename="speaker-review-turn.wav",
                        background=BackgroundTask(shutil.rmtree, temp_dir, ignore_errors=True))


@app.get("/api/calls/{call_id}/review-audio")
def get_full_call_review_audio(call_id: str):
    with Sessions() as db:
        if db.get(EarningsCall, call_id) is None:
            raise HTTPException(404, "call not found")
        audio_rows = db.scalars(select(AudioFile).where(AudioFile.call_id == call_id)
                                .order_by(AudioFile.created_at.desc())).all()
        audio_path = next((Path((row.quality_metrics or {}).get("standardized_path", ""))
                           for row in audio_rows
                           if (row.quality_metrics or {}).get("standardized_path") and
                           Path((row.quality_metrics or {})["standardized_path"]).is_file()), None)
    if audio_path is None:
        raise HTTPException(404, "standardized local audio is unavailable")
    return FileResponse(audio_path, media_type="audio/wav", filename="earnings-call-review.wav")


@app.post("/api/calls/{call_id}/segments/{segment_id}/alignment-review")
def review_transcript_alignment(call_id: str, segment_id: str,
                                payload: TranscriptAlignmentReviewInput):
    with Sessions() as db:
        call = db.get(EarningsCall, call_id)
        segment = db.get(TranscriptSegment, segment_id)
        if call is None or segment is None or segment.call_id != call_id:
            raise HTTPException(404, "transcript segment not found for call")
        audio_rows = db.scalars(select(AudioFile).where(AudioFile.call_id == call_id)
                                .order_by(AudioFile.created_at.desc())).all()
        audio = next((row for row in audio_rows if (row.quality_metrics or {}).get("standardized_path")
                      and Path((row.quality_metrics or {})["standardized_path"]).is_file()), None)
        if audio is None:
            raise HTTPException(404, "standardized local audio is unavailable")
        audio_path = Path(audio.quality_metrics["standardized_path"])
        duration = audio.duration_seconds
        before = {"start_time": segment.start_time, "end_time": segment.end_time}
        segment_snapshot = TranscriptSegmentSchema(
            id=segment.id, call_id=segment.call_id, speaker_id=segment.speaker_id,
            speaker_name=segment.speaker_name, speaker_role=segment.speaker_role,
            segment_type=segment.segment_type, start_time=payload.start_time,
            end_time=payload.end_time, text=segment.text, source=segment.source,
            confidence=segment.confidence)
        audio_id = audio.id
    if duration is None or payload.end_time > duration:
        raise HTTPException(422, "reviewed timestamps must be within the registered audio duration")

    extracted = extract_turn_features(audio_path, segment_snapshot)
    run_id = stable_id("human_alignment_run", call_id, segment_id,
                       str(payload.start_time), str(payload.end_time), str(uuid4()))
    started_at = datetime.now(timezone.utc)
    feature_records = []
    feature_ids = []
    for name, feature in extracted.items():
        feature_id = stable_id("human_aligned_acoustic", run_id, segment_id, name)
        feature_ids.append(feature_id)
        feature_records.append(AcousticFeature(
            id=feature_id, call_id=call_id, segment_id=segment_id, audio_file_id=audio_id,
            name=name, value=feature.value, unit=feature.unit,
            method=f"{feature.method}+human_alignment_review_v1",
            start_time=payload.start_time, end_time=payload.end_time,
            quality_flag="human_alignment_reviewed" if feature.value is not None else feature.quality_flag,
            error_message=feature.error_message, agent_run_id=run_id))

    with Sessions.begin() as db:
        call = db.get(EarningsCall, call_id)
        segment = db.get(TranscriptSegment, segment_id)
        if call is None or segment is None or segment.call_id != call_id:
            raise HTTPException(404, "transcript segment not found for call")
        current_before = {"start_time": segment.start_time, "end_time": segment.end_time}
        if current_before != before:
            raise HTTPException(409, "segment timing changed during review; reload and review the current window")
        segment.start_time = payload.start_time
        segment.end_time = payload.end_time
        prior_features = db.scalars(select(AcousticFeature).where(
            AcousticFeature.call_id == call_id, AcousticFeature.segment_id == segment_id,
            AcousticFeature.quality_flag.in_(["text_audio_aligned", "human_alignment_reviewed"])
        )).all()
        for feature in prior_features:
            feature.quality_flag = "alignment_review_superseded"
            feature.error_message = "Superseded by a later human-verified transcript/audio alignment."
        for span in db.scalars(select(EvidenceSpan).where(
                EvidenceSpan.call_id == call_id, EvidenceSpan.segment_id == segment_id,
                EvidenceSpan.quality_flag.in_(["aligned_turn_window", "human_turn_alignment_reviewed"]))):
            span.start_time = payload.start_time
            span.end_time = payload.end_time
            span.quality_flag = "human_turn_alignment_reviewed"
        db.add_all(feature_records)
        db.add(AgentRun(
            id=run_id, call_id=call_id, agent_name="human_transcript_audio_alignment_review",
            model_version="human_alignment_review_v1", code_version="0.1.0",
            started_at=started_at, ended_at=datetime.now(timezone.utc), status="completed",
            attempt=1, input_refs=[audio_id, segment_id], output_refs=feature_ids,
            confidence=1.0))
        validation = ValidationResult(
            id=stable_id("human_alignment_validation", run_id), call_id=call_id,
            check_name="human_transcript_audio_alignment", status="passed",
            details={"segment_id": segment_id, "start_time": payload.start_time,
                     "end_time": payload.end_time, "reviewer": payload.reviewer,
                     "notes": payload.notes, "audio_file_id": audio_id})
        db.add(validation)
        stale_signals = db.scalars(select(Signal).where(
            Signal.call_id == call_id, Signal.validation_status != "superseded")).all()
        for signal in stale_signals:
            signal.validation_status = "superseded"
            signal.review_status = "needs_more_evidence"
            signal.warnings = list(signal.warnings or []) + [
                "transcript_audio_alignment_review_changed_recompute_required"]
        call.workflow_state = "features_extracted"
        db.add(AuditLog(
            id=str(uuid4()), call_id=call_id, actor=payload.reviewer,
            action="transcript_audio_alignment_reviewed", entity_type="transcript_segment",
            entity_id=segment_id,
            details={"before": current_before,
                     "after": {"start_time": payload.start_time, "end_time": payload.end_time},
                     "notes": payload.notes, "superseded_acoustic_feature_ids": [
                         feature.id for feature in prior_features],
                     "new_acoustic_feature_ids": feature_ids,
                     "invalidated_signal_ids": [signal.id for signal in stale_signals]}))
    return {"call_id": call_id, "segment_id": segment_id,
            "start_time": payload.start_time, "end_time": payload.end_time,
            "acoustic_features_written": len(feature_records),
            "superseded_feature_count": len(prior_features),
            "invalidated_signal_count": len(stale_signals),
            "next_step": "rerun calculate_baselines.py and generate_signal.py"}


@app.post("/api/calls/{call_id}/speakers/{speaker_id}/review")
def review_speaker_identity(call_id: str, speaker_id: str, payload: SpeakerIdentityReviewInput):
    with Sessions.begin() as db:
        call = db.get(EarningsCall, call_id)
        speaker = db.get(Speaker, speaker_id)
        if call is None or speaker is None or speaker.call_id != call_id:
            raise HTTPException(404, "speaker not found for call")
        segments = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.call_id == call_id,
            TranscriptSegment.speaker_id == speaker_id,
        )).all()
        has_qa_links = any(segment.segment_type in {"analyst_question", "management_answer"}
                           for segment in segments)
        if (payload.decision == "verified" and payload.confirmed_role != speaker.role
                and has_qa_links):
            raise HTTPException(409,
                                "Role correction requires transcript reclassification and Q&A relinking. "
                                "Mark this speaker unverified, correct the transcript source, then reprocess the call.")
        before = {"name": speaker.name, "role": speaker.role,
                  "identity_confidence": speaker.identity_confidence}
        if payload.decision == "verified":
            speaker.name = payload.confirmed_name.strip()
            speaker.role = payload.confirmed_role
            speaker.identity_confidence = 1.0
        else:
            speaker.name = None
            speaker.role = "unknown"
            speaker.identity_confidence = 0.0
        for segment in segments:
            segment.speaker_name = speaker.name
            segment.speaker_role = speaker.role
        stale_signals = db.scalars(select(Signal).where(Signal.call_id == call_id,
                                                        Signal.validation_status != "superseded")).all()
        for signal in stale_signals:
            signal.validation_status = "superseded"
            signal.review_status = "needs_more_evidence"
            signal.warnings = list(signal.warnings or []) + ["speaker_identity_review_changed_recompute_required"]
        call.workflow_state = "features_extracted"
        db.add(AuditLog(id=str(uuid4()), call_id=call_id, actor=payload.reviewer,
                        action="speaker_identity_reviewed", entity_type="speaker", entity_id=speaker_id,
                        details={"decision": payload.decision, "before": before,
                                 "after": {"name": speaker.name, "role": speaker.role,
                                           "identity_confidence": speaker.identity_confidence},
                                 "notes": payload.notes,
                                 "invalidated_signal_ids": [signal.id for signal in stale_signals]}))
    return {"call_id": call_id, "speaker_id": speaker_id, "decision": payload.decision,
            "identity_confidence": 1.0 if payload.decision == "verified" else 0.0,
            "invalidated_signal_count": len(stale_signals),
            "next_step": "rerun calculate_baselines.py and generate_signal.py"}


@app.get("/health")
def health():
    return {"status": "ok", "purpose": "research review only"}


@app.get("/api/signals")
def list_signals():
    with Sessions() as db:
        signals = db.scalars(select(Signal).order_by(Signal.created_at.desc())).all()
        output = []
        for signal in signals:
            call = db.get(EarningsCall, signal.call_id)
            company = db.get(Company, call.company_id) if call else None
            output.append({"id": signal.id, "call_id": signal.call_id,
                           "company": company.name if company else "Unknown",
                           "ticker": company.ticker if company else "?",
                           "quarter": call.fiscal_quarter if call else "?",
                           "call_date": call.call_date.isoformat() if call else None,
                           "score": None if signal.validation_status == "superseded" else signal.composite_score,
                           "research_score": None if signal.validation_status == "superseded" else signal.research_score,
                           "research_score_version": signal.research_score_version,
                           "research_score_weights": signal.research_score_weights,
                           "direction": "superseded" if signal.validation_status == "superseded" else signal.direction,
                           "confidence": signal.confidence, "review_status": signal.review_status,
                           "validation_status": signal.validation_status})
        return output


@app.get("/api/signals/{signal_id}")
def signal_detail(signal_id: str):
    with Sessions() as db:
        signal = db.get(Signal, signal_id)
        if signal is None:
            raise HTTPException(404, "signal not found")
        call = db.get(EarningsCall, signal.call_id)
        company = db.get(Company, call.company_id) if call else None
        evidence = db.scalars(select(EvidenceSpan).where(
            EvidenceSpan.call_id == signal.call_id).order_by(EvidenceSpan.created_at)).all()
        validations = db.scalars(select(ValidationResult).where(
            ValidationResult.signal_id == signal.id).order_by(ValidationResult.created_at)).all()
        reviews = db.scalars(select(HumanReview).where(
            HumanReview.signal_id == signal.id).order_by(HumanReview.reviewed_at.desc())).all()
        return {"id": signal.id, "call_id": signal.call_id,
                "company": company.name if company else "Unknown",
                "ticker": company.ticker if company else "?",
                "quarter": call.fiscal_quarter if call else "?",
                "call_date": call.call_date.isoformat() if call else None,
                "score": None if signal.validation_status == "superseded" else signal.composite_score,
                "research_score": None if signal.validation_status == "superseded" else signal.research_score,
                "research_score_version": signal.research_score_version,
                "research_score_weights": signal.research_score_weights,
                "direction": "superseded" if signal.validation_status == "superseded" else signal.direction,
                "confidence": signal.confidence, "review_status": signal.review_status,
                "validation_status": signal.validation_status,
                "raw_features": signal.raw_features,
                "standardized_features": signal.standardized_features,
                "feature_weights": signal.feature_weights,
                "warnings": signal.warnings,
                "model_version": signal.model_version, "config_hash": signal.config_hash,
                "evidence": [{"quote": row.exact_text, "start_time": row.start_time,
                              "end_time": row.end_time, "quality_flag": row.quality_flag}
                             for row in evidence],
                "validations": [{"check_name": row.check_name, "status": row.status,
                                 "details": row.details} for row in validations],
                "reviews": [{"reviewer": row.reviewer, "decision": row.decision,
                             "notes": row.notes, "reviewed_at": row.reviewed_at.isoformat()}
                            for row in reviews]}


@app.post("/api/signals/{signal_id}/review")
def record_review(signal_id: str, payload: ReviewInput):
    allowed = {"approved", "modified", "rejected", "needs_more_evidence", "insufficient_data"}
    if payload.decision not in allowed:
        raise HTTPException(422, f"decision must be one of {', '.join(sorted(allowed))}")
    with Sessions.begin() as db:
        signal = db.get(Signal, signal_id)
        if signal is None:
            raise HTTPException(404, "signal not found")
        signal.review_status = payload.decision
        call = db.get(EarningsCall, signal.call_id)
        call.workflow_state = (payload.decision if payload.decision in {"approved", "rejected"}
                               else "pending_review")
        review_id = str(uuid4())
        db.add(HumanReview(id=review_id, signal_id=signal.id, reviewer=payload.reviewer,
                           decision=payload.decision, notes=payload.notes,
                           reviewed_at=datetime.now(timezone.utc)))
        db.add(AuditLog(id=str(uuid4()), call_id=signal.call_id, actor=payload.reviewer,
                        action="signal_review_recorded", entity_type="signal", entity_id=signal.id,
                        details={"review_id": review_id, "decision": payload.decision,
                                 "notes": payload.notes}))
    return {"review_id": review_id, "signal_id": signal_id,
            "review_status": payload.decision}
