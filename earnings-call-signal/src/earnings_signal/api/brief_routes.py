"""Trader brief API: any ticker, one page of plain-English findings."""

from fastapi import APIRouter, HTTPException

from earnings_signal.brief.builder import TICKER, build_brief, search
from earnings_signal.brief.notes import NOTE_MODEL, notes_for
from earnings_signal.providers.ollama import ollama_status

router = APIRouter()


@router.get("/api/brief/companies")
def companies(q: str = "", limit: int = 12):
    return {"companies": search(q[:40], max(1, min(limit, 50)))}


@router.get("/api/brief/status")
def status():
    return {"notes_model": NOTE_MODEL, "ollama": ollama_status(NOTE_MODEL)}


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
