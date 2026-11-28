"""Optional local dashboard/API for signal inspection and human review."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.audio.processing import extract_clip, inspect_wav, standardize_audio
from earnings_signal.annotation_bundles import export_offline_bundle
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (AuditLog, Company, EarningsCall, EvidenceSpan,
                                    HumanReview, Signal, ValidationResult)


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


class ReviewInput(BaseModel):
    reviewer: str = Field(min_length=1, max_length=255)
    decision: str
    notes: str | None = None


class VoiceRating(BaseModel):
    clip_id: str
    rating: int | None = Field(default=None, ge=1, le=5)
    audio_quality: str = "good"


class VoiceRatingSubmission(BaseModel):
    annotator_code: str = Field(min_length=1, max_length=80)
    ratings: list[VoiceRating]


class SelectedVoiceInterval(BaseModel):
    start_time: float = Field(ge=0)
    end_time: float = Field(gt=0)
    speaker_code: str = Field(min_length=1, max_length=40)


class UploadedCallBatchRequest(BaseModel):
    intervals: list[SelectedVoiceInterval] = Field(min_length=1)
    clip_seconds: float = Field(default=8.0, ge=3.0, le=30.0)
    clips_per_speaker: int = Field(default=6, ge=1, le=30)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "src/earnings_signal/api/static/index.html")


@app.get("/annotate", include_in_schema=False)
def voice_annotation_page():
    return FileResponse(ROOT / "src/earnings_signal/api/static/annotate.html")


@app.get("/prepare", include_in_schema=False)
def prepare_annotation_page():
    return FileResponse(ROOT / "src/earnings_signal/api/static/prepare.html")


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


@app.post("/api/annotation-calls")
async def upload_annotation_call(audio: UploadFile = File(...),
                                 internal_label: str = Form(default="")):
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in {".wav", ".mp3", ".m4a", ".mp4", ".aac"}:
        raise HTTPException(415, "Upload a WAV, MP3, M4A, MP4, or AAC audio file")
    call_id = "call_" + uuid4().hex[:12]
    call_root = UPLOAD_ROOT / call_id
    call_root.mkdir(parents=True, exist_ok=False)
    source_path = call_root / f"source{suffix}"
    digest = hashlib.sha256()
    size = 0
    max_bytes = 250 * 1024 * 1024
    try:
        with source_path.open("wb") as output:
            while chunk := await audio.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    source_path.unlink(missing_ok=True)
                    raise HTTPException(413, "Audio upload limit is 250 MB")
                output.write(chunk)
                digest.update(chunk)
    finally:
        await audio.close()
    if size == 0:
        source_path.unlink(missing_ok=True)
        raise HTTPException(400, "The uploaded audio file is empty")
    standardized_path = call_root / "standardized_16khz_mono.wav"
    try:
        standardize_audio(source_path, standardized_path, target_sample_rate=16000)
        quality = inspect_wav(standardized_path)
    except Exception as exc:
        source_path.unlink(missing_ok=True)
        raise HTTPException(422, f"Could not read this audio file: {exc}") from exc
    if quality.duration_seconds > 3 * 60 * 60:
        raise HTTPException(413, "Audio calls longer than 3 hours are not supported")
    metadata = {"call_id": call_id, "internal_label": internal_label.strip()[:160],
                "original_filename": Path(audio.filename or "audio").name,
                "source_sha256": digest.hexdigest(), "source_bytes": size,
                "duration_seconds": quality.duration_seconds,
                "audio_quality": quality.model_dump(mode="json"),
                "standardized_path": str(standardized_path),
                "created_at": datetime.now(timezone.utc).isoformat()}
    (call_root / "private_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"call_id": call_id, "duration_seconds": quality.duration_seconds,
            "audio_quality": quality.status, "warnings": quality.warnings,
            "audio_url": f"/api/annotation-calls/{call_id}/audio"}


@app.get("/api/annotation-calls/{call_id}/audio")
def preview_uploaded_call(call_id: str):
    call_root, metadata = _uploaded_call(call_id)
    return FileResponse(Path(metadata["standardized_path"]), media_type="audio/wav")


@app.post("/api/annotation-calls/{call_id}/batches")
def create_uploaded_call_batch(call_id: str, request: UploadedCallBatchRequest):
    call_root, metadata = _uploaded_call(call_id)
    duration = float(metadata["duration_seconds"])
    ordered = sorted(request.intervals, key=lambda item: item.start_time)
    prior_end = -1.0
    for interval in ordered:
        if interval.end_time > duration or interval.end_time <= interval.start_time:
            raise HTTPException(422, "Every interval must be within the uploaded call and have positive duration")
        if interval.end_time - interval.start_time < request.clip_seconds:
            raise HTTPException(422, f"Each interval must be at least {request.clip_seconds:g} seconds")
        if interval.start_time < prior_end:
            raise HTTPException(422, "Selected intervals cannot overlap")
        prior_end = interval.end_time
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

    batch_id = "batch_" + uuid4().hex[:12]
    batch_root = ANNOTATION_ROOT / batch_id
    clips_dir = batch_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=False)
    public_clips, private_key = [], {}
    for speaker_code, start, end in selections:
        clip_id = secrets.token_hex(6)
        filename = f"{clip_id}.wav"
        extract_clip(metadata["standardized_path"], clips_dir / filename, start, end)
        public_clips.append({"clip_id": clip_id, "audio_file": filename})
        private_key[clip_id] = {"call_id": call_id, "internal_label": metadata["internal_label"],
                                "speaker_code": speaker_code, "start_time": round(start, 3),
                                "end_time": round(end, 3),
                                "speaker_identity_status": "organizer_labeled_not_voice_verified"}
    rng.shuffle(public_clips)
    public_manifest = {"batch_id": batch_id, "clip_seconds": request.clip_seconds,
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
            "saved_count": len(submission.ratings)}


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
