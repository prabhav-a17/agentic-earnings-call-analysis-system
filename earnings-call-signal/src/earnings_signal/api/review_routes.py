"""HTTP routes for the Earnings Call Review Copilot (local only)."""

from datetime import date
import hashlib
import json
from pathlib import Path
import re
import threading
import traceback
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from earnings_signal.providers.ollama import DEFAULT_MODEL, OllamaChat, ollama_status
from earnings_signal.review.evasiveness import ExchangeScorer
from earnings_signal.review.library import (MARKET_CSV, REVIEW_DIR, ROOT, ScoredCall, assemble,
                                            load_scored_from_reports, pair_call_text, read_transcript_text,
                                            score_paired, write_index, write_reports)
from earnings_signal.review.schema import CallReview


STATIC = Path(__file__).resolve().parent / "static"
APP_DIR = STATIC / "app"
UPLOAD_DIR = ROOT / "data/processed/review_uploads"
EVALUATION_JSON = ROOT / "data/outputs/evaluation/evaluation.json"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ASSETS = {"review.css": "text/css", "review.js": "application/javascript"}
_CALL_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,120}$")

router = APIRouter()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _review_dir() -> Path:
    return REVIEW_DIR


@router.get("/review", include_in_schema=False)
def review_page():
    return FileResponse(STATIC / "review.html")


@router.get("/review/assets/{name}", include_in_schema=False)
def review_asset(name: str):
    if name not in ASSETS:
        raise HTTPException(404, "not found")
    return FileResponse(STATIC / name, media_type=ASSETS[name])


@router.get("/api/review/status")
def review_status(model: str = DEFAULT_MODEL):
    status = ollama_status(model)
    index_path = _review_dir() / "index.json"
    calls = json.loads(index_path.read_text(encoding="utf-8"))["calls"] if index_path.exists() else []
    return {"ollama": status, "model": model, "library_calls": sum(c["origin"] == "library" for c in calls),
            "uploads": sum(c["origin"] == "upload" for c in calls),
            "evaluation_available": EVALUATION_JSON.exists()}


@router.get("/api/review/calls")
def list_calls():
    # Rebuilt from the saved reports on every request (a handful of small files), so the list
    # always carries current verdict counts even if index.json predates them.
    folder = _review_dir()
    return write_index(folder) if folder.exists() else {"calls": []}


@router.get("/api/review/calls/{call_id}")
def get_call(call_id: str):
    if not _CALL_ID.match(call_id):
        raise HTTPException(404, "unknown call")
    for path in (_review_dir() / f"{call_id}.json", _review_dir() / "uploads" / f"{call_id}.json"):
        if path.exists():
            return JSONResponse(json.loads(path.read_text(encoding="utf-8")))
    raise HTTPException(404, "No review for this call yet. Run scripts/build_review_library.py.")


@router.get("/api/review/evaluation")
def get_evaluation():
    if not EVALUATION_JSON.exists():
        return {"available": False}
    return {"available": True, **json.loads(EVALUATION_JSON.read_text(encoding="utf-8"))}


def _set(job_id: str, **values) -> None:
    with _jobs_lock:
        _jobs[job_id].update(values)


def _run_upload(job_id: str, path: Path, meta: dict, use_model: bool, model: str) -> None:
    try:
        _set(job_id, status="running", step="parsing")
        text, mime = read_transcript_text(path)
        _set(job_id, step="pairing")
        paired = pair_call_text(meta, text, mime)
        if not paired.raws:
            raise ValueError("No analyst questions with management answers were found in this transcript.")
        llm = None
        note = None
        if use_model:
            status = ollama_status(model)
            if status["running"] and status["model_available"]:
                llm = OllamaChat(model)
            else:
                note = "The local model is not available, so the keyword rules were used."
        _set(job_id, step="scoring", done=0, total=len(paired.raws), note=note)
        scorer = ExchangeScorer(llm, meta["company"], meta["ticker"])
        exchanges = score_paired(paired, scorer, _review_dir() / "uploads",
                                 lambda _s, info: _set(job_id, done=info["done"], total=info["total"]))
        _set(job_id, step="comparing")
        # Earlier calls for the same ticker, library and uploads alike. A saved report for the same
        # call (same id, or a library copy on the same date) is left out so it can't count twice.
        history = [call for call in load_scored_from_reports(_review_dir(), include_uploads=True)
                   if call.meta.get("ticker", "").upper() == meta["ticker"].upper()
                   and call.meta["call_id"] != meta["call_id"] and call.meta["call_date"] != meta["call_date"]]
        _set(job_id, step="building")
        reports = assemble([ScoredCall(meta, exchanges, paired.participants, paired.transcript_format)],
                           MARKET_CSV, origin="upload", history_calls=history)
        write_reports(reports, _review_dir(), subdir="uploads")
        _set(job_id, status="done", step="done", call_id=meta["call_id"])
    except Exception as error:  # noqa: BLE001 - reported to the page
        _set(job_id, status="error", error=str(error), trace=traceback.format_exc(limit=3))


@router.post("/api/review/analyze")
async def analyze_upload(file: UploadFile = File(...), company: str = Form(...), ticker: str = Form(...),
                         fiscal_quarter: str = Form(...), call_date: str = Form(...),
                         use_model: bool = Form(True), model: str = Form(DEFAULT_MODEL)):
    name = Path(file.filename or "transcript").name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise HTTPException(400, "Upload a PDF or TXT transcript.")
    try:
        date.fromisoformat(call_date)
    except ValueError as error:
        raise HTTPException(400, "Call date must look like 2026-11-17.") from error
    company, ticker, fiscal_quarter = company.strip()[:80], ticker.strip().upper()[:10], fiscal_quarter.strip()[:20]
    if not company or not re.fullmatch(r"[A-Z.]{1,10}", ticker) or not fiscal_quarter:
        raise HTTPException(400, "Company, ticker (letters only) and fiscal quarter are required.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "The file is larger than 25 MB.")
    if suffix == ".pdf" and not data.startswith(b"%PDF"):
        raise HTTPException(400, "That file is not a PDF.")
    digest = hashlib.sha256(data).hexdigest()[:8]
    quarter_slug = re.sub(r"[^a-z0-9]+", "", fiscal_quarter.lower())
    call_id = f"upload-{ticker.lower().replace('.', '')}-{quarter_slug}-{digest}"
    job_id = uuid4().hex[:12]
    folder = UPLOAD_DIR / job_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("transcript" + suffix)
    path.write_bytes(data)
    meta = {"call_id": call_id, "company": company, "ticker": ticker, "fiscal_quarter": fiscal_quarter,
            "period_label": None, "call_date": call_date, "source_url": f"uploaded file: {name}"}
    with _jobs_lock:
        _jobs[job_id] = {"job_id": job_id, "status": "queued", "step": "queued", "done": 0, "total": 0,
                         "call_id": None, "error": None, "note": None}
    threading.Thread(target=_run_upload, args=(job_id, path, meta, use_model, model), daemon=True).start()
    return {"job_id": job_id, "call_id": call_id}


@router.get("/api/review/jobs/{job_id}")
def job_status(job_id: str):
    with _jobs_lock:
        job = dict(_jobs.get(job_id) or {})
    if not job:
        raise HTTPException(404, "unknown job")
    job.pop("trace", None)
    return job


@router.get("/app", include_in_schema=False)
@router.get("/app/{path:path}", include_in_schema=False)
def spa(path: str = ""):
    """The React front end (built by `npm run build` in frontend/). Unknown paths fall back to
    index.html so client-side routes like /app/calls/<id> load directly."""
    index = APP_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "The new front end isn't built. Run `npm install && npm run build` in frontend/, "
                                 "or use the classic view at /review.")
    root = APP_DIR.resolve()
    target = (APP_DIR / path).resolve()
    if path and target.is_file() and root in target.parents:
        return FileResponse(target)
    if path.startswith("assets/"):
        raise HTTPException(404, "not found")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})


def mount_root_redirect(app) -> None:
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/app/" if (APP_DIR / "index.html").exists() else "/review")


def validate_report(payload: dict) -> CallReview:
    return CallReview.model_validate(payload)
