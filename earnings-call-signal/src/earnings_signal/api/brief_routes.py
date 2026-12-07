"""Trader brief API: any ticker, one page of plain-English findings."""

import os
import re
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from earnings_signal.brief import jobs
from earnings_signal.brief import labels as speaker_labels
from earnings_signal.brief.measures import real_voice

from earnings_signal.brief.builder import TICKER, build_brief, search
from earnings_signal.brief.notes import NOTE_MODEL, notes_for
from earnings_signal.providers.ollama import ollama_status

router = APIRouter()


@router.get("/api/brief/companies")
def companies(q: str = "", limit: int = 12):
    return {"companies": search(q[:40], max(1, min(limit, 50)))}


@router.get("/api/brief/status")
def status():
    return {"notes_model": NOTE_MODEL, "ollama": ollama_status(NOTE_MODEL), "analyze": jobs.requirements()}


@router.post("/api/brief/{ticker}/analyze")
def analyze(ticker: str, max_calls: int = jobs.DEFAULT_CALLS):
    """Start finding, transcribing and judging this company's recent earnings calls."""
    if not TICKER.match(ticker or ""):
        raise HTTPException(404, "unknown ticker")
    return jobs.start(ticker, max_calls)


@router.get("/api/brief/{ticker}/analyze")
def analyze_status(ticker: str):
    if not TICKER.match(ticker or ""):
        raise HTTPException(404, "unknown ticker")
    return jobs.status(ticker)


def _brief(ticker: str, call_id: str | None) -> dict:
    if not TICKER.match(ticker or "") or (call_id and len(call_id) > 120):
        raise HTTPException(404, "unknown ticker")
    try:
        return build_brief(ticker, call_id)
    except LookupError as error:
        raise HTTPException(404, "No call with that id for this company.") from error


@router.get("/api/brief/{ticker}")
def brief(ticker: str, call_id: str | None = None):
    return _brief(ticker, call_id)


class SpeakerLabel(BaseModel):
    call_id: str = Field(max_length=120)
    exchange_id: str = Field(max_length=160)
    turn: int = Field(ge=0, le=200)
    name: str | None = Field(default=None, max_length=200)  # None removes the label


@router.post("/api/brief/{ticker}/speakers")
def label_speaker(ticker: str, body: SpeakerLabel):
    """Name the speaker of one answer turn (or, with no name, remove the label)."""
    data = _brief(ticker, body.call_id)
    if data.get("call", {}).get("origin") != "sourced":
        raise HTTPException(400, "This call's transcript already names every speaker.")
    exchange = next((x for x in data["exchanges"] if x["exchange_id"] == body.exchange_id), None)
    if exchange is None or body.turn >= len(exchange.get("answer_turns") or []):
        raise HTTPException(404, "unknown answer")
    try:
        name = speaker_labels.clean_name(body.name)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if name is not None:
        name = speaker_labels.canonical(name, [p["name"] for p in data.get("people") or []])
    text = exchange["answer_turns"][body.turn]["text"]
    speaker_labels.save(ticker.upper(), body.call_id, body.exchange_id, body.turn, text, name)
    return {"ok": True, "name": name}


@router.get("/api/brief/{ticker}/notes")
def notes(ticker: str, scope: str, call_id: str | None = None):
    """Llama notes for one answer (scope=answer:<exchange_id>) or one executive (scope=executive:<name>)."""
    data = _brief(ticker, call_id)
    kind, _, key = scope.partition(":")
    if kind == "answer":
        row = next((x for x in data["exchanges"] if x["exchange_id"] == key), None)
        if row is None:
            raise HTTPException(404, "unknown answer")
        return {"scope": scope, **notes_for(row["measures"], row["speaker"])}
    if kind == "executive":
        card = next((c for c in data["executive_cards"] if c["name"] == key), None)
        if card is None:
            raise HTTPException(404, "unknown executive")
        return {"scope": scope, **notes_for(card["measures"], card["name"])}
    raise HTTPException(400, "scope must be answer:<id> or executive:<name>")


PROJECT = Path(__file__).resolve().parents[3]
_SAFE = re.compile(r"^[A-Za-z0-9._-]{1,160}$")
MAX_CLIP_SECONDS = 180.0


def audio_dirs() -> list[Path]:
    """Where standardized recordings may live: BRIEF_AUDIO_DIR (if set), then data/processed."""
    extra = os.environ.get("BRIEF_AUDIO_DIR")
    return ([Path(extra)] if extra else []) + [PROJECT / "data/processed"]


@router.get("/api/brief/audio/{call_id}/{exchange_id}")
def audio_clip(call_id: str, exchange_id: str):
    """The answer's own audio (first three minutes at most), cut from the call recording."""
    if not _SAFE.match(call_id) or not _SAFE.match(exchange_id):
        raise HTTPException(404, "not found")
    row = (real_voice(call_id) or {}).get(exchange_id) or {}
    window, name = row.get("window") or {}, Path(row.get("audio_file") or "").name
    if not name or window.get("start") is None or window.get("end") is None:
        raise HTTPException(404, "No audio window for this answer.")
    path = next((folder / name for folder in audio_dirs() if (folder / name).is_file()), None)
    if path is None:
        raise HTTPException(404, "The recording for this call isn't on this computer.")
    start = float(window["start"])
    end = min(float(window["end"]), start + MAX_CLIP_SECONDS)
    from earnings_signal.audio.processing import extract_clip  # imported here so the app starts without the audio stack

    folder = Path(tempfile.mkdtemp(prefix="brief-clip-"))
    clip = folder / "answer.wav"
    try:
        extract_clip(path, clip, start, end)
    except Exception as error:  # noqa: BLE001 - reported to the page
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, f"Could not cut this clip: {error}") from error
    return FileResponse(clip, media_type="audio/wav", filename="answer.wav",
                        background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True))
