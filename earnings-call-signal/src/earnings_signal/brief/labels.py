"""Speaker names typed in on the page, for answers the call itself doesn't name.

Saved per company in ``data/processed/brief_speakers/<TICKER>.json``:

    {"<call_id>": {"<exchange_id>": {"<turn index>": {"name": "Amy Hood", "text": "<start of the turn>"}}}}

The start of the turn's text is kept so a label is dropped, not misapplied, if a later analysis cuts
the answer differently. A label counts as a confirmed name: it is used for that person's usual on
the page and, when the company is analyzed again, for their voice samples. The name "Management"
is a label too: it means "I don't know who this is", which overrides a best guess.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path

from earnings_signal.brief.speakers import CONFIRMED, GUESSES, MANAGEMENT

LABEL_DIR = Path(__file__).resolve().parents[3] / "data/processed/brief_speakers"
PREFIX = 160
MAX_NAME = 80
_NAME = re.compile(r"^[^\x00-\x1f<>{}\[\]]{1,80}$")


def _path(ticker: str, label_dir: Path | None) -> Path:
    return (label_dir or LABEL_DIR) / f"{ticker.upper()}.json"


def load(ticker: str, label_dir: Path | None = None) -> dict:
    try:
        data = json.loads(_path(ticker, label_dir).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def clean_name(name: str | None) -> str | None:
    """A typed name, trimmed; None to remove the label. Raises ValueError for anything that isn't a name."""
    if name is None:
        return None
    name = " ".join(str(name).split())
    if not name or len(name) > MAX_NAME or not _NAME.match(name):
        raise ValueError("A speaker's name should be 1 to 80 characters of plain text.")
    return MANAGEMENT if name.lower() == MANAGEMENT.lower() else name


def canonical(name: str, people: list[str]) -> str:
    """A typed name matched to someone already known for the company: the same full name in any case,
    or a first or last name that only one of them has ("Amy" -> "Amy Hood")."""
    if name == MANAGEMENT:
        return name
    folded = name.casefold()
    exact = [p for p in people if p.casefold() == folded]
    if exact:
        return exact[0]
    if " " not in name:
        parts = [p for p in people if folded in (p.split()[0].casefold(), p.split()[-1].casefold())]
        if len(parts) == 1:
            return parts[0]
    return name


def save(ticker: str, call_id: str, exchange_id: str, turn: int, text: str, name: str | None,
         label_dir: Path | None = None) -> dict:
    """Set (or, with ``name=None``, remove) the label for one answer turn. Returns the company's labels."""
    labels = load(ticker, label_dir)
    turns = labels.setdefault(call_id, {}).setdefault(exchange_id, {})
    if name is None:
        turns.pop(str(turn), None)
    else:
        turns[str(turn)] = {"name": name, "text": text[:PREFIX]}
    if not turns:
        labels[call_id].pop(exchange_id, None)
    if not labels[call_id]:
        labels.pop(call_id, None)
    path = _path(ticker, label_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, prefix=".labels-", suffix=".json")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        json.dump(labels, out, indent=1, sort_keys=True)
    os.replace(temp, path)
    return labels


def by_text(ticker: str, label_dir: Path | None = None) -> dict[str, dict[str, str]]:
    """{call_id: {start of turn text: name}}, for naming turns before voice samples are taken."""
    out: dict[str, dict[str, str]] = {}
    for call_id, exchanges in load(ticker, label_dir).items():
        for turns in exchanges.values():
            for row in turns.values():
                if row.get("text") and row.get("name"):
                    out.setdefault(call_id, {})[row["text"]] = row["name"]
    return out


def _executives_of(turns: list[dict]) -> list[str]:
    names: list[str] = []
    for turn in turns:
        if turn["speaker"] not in names:
            names.append(turn["speaker"])
    return names


def _primary(turns: list[dict]) -> str | None:
    words: dict[str, int] = {}
    for turn in turns:
        words[turn["speaker"]] = words.get(turn["speaker"], 0) + len(turn["text"].split())
    return max(words, key=words.get) if words else None


def _rename(exchange: dict, turns: list[dict]) -> dict:
    return {**exchange, "answer_turns": turns, "executives": _executives_of(turns), "primary_executive": _primary(turns)}


def apply(review: dict, labels: dict, people: dict[str, dict] | None = None) -> dict:
    """The review with this call's labels applied to its answer turns (a copy; unchanged if none apply)."""
    mine = labels.get(review["call_id"]) or {}
    if not mine:
        return review
    people = people or {}
    exchanges, changed = [], False
    for exchange in review["exchanges"]:
        wanted = mine.get(exchange["exchange_id"]) or {}
        turns = [dict(t) for t in exchange.get("answer_turns") or []]
        hit = False
        for index, row in wanted.items():
            i = int(index) if str(index).isdigit() else -1
            if not (0 <= i < len(turns)) or not turns[i]["text"].startswith(row.get("text") or "\x00"):
                continue  # the answer was cut differently since it was labeled
            name = row["name"]
            turns[i].update(speaker=name, speaker_basis="user",
                            title=(people.get(name) or {}).get("title") if name != MANAGEMENT else None,
                            speaker_note="Labeled on this page" if name != MANAGEMENT else "Marked as unknown on this page")
            hit = True
        exchanges.append(_rename(exchange, turns) if hit else exchange)
        changed |= hit
    if not changed:
        return review
    known = {e["name"] for e in review.get("executives") or []}
    added = [{"name": n, "title": (people.get(n) or {}).get("title"), "role": (people.get(n) or {}).get("role")}
             for x in exchanges for n in x["executives"] if n != MANAGEMENT and n not in known]
    unique = list({e["name"]: e for e in added}.values())
    return {**review, "exchanges": exchanges, "executives": (review.get("executives") or []) + unique}


def confirmed_only(exchange: dict) -> dict:
    """The exchange with best-guess turns put back to "Management", for building a person's usual
    from answers known to be theirs."""
    turns = exchange.get("answer_turns") or []
    if not any(t.get("speaker_basis") in GUESSES for t in turns):
        return exchange
    plain = [{**t, "speaker": MANAGEMENT, "title": None} if t.get("speaker_basis") in GUESSES else t for t in turns]
    return _rename(exchange, plain)


def status(turns: list[dict], speaker: str) -> tuple[str, str | None]:
    """How the answering speaker is known, for the page: "transcript", "named", "guess" or "unknown"."""
    own = [t for t in turns if t.get("speaker") == speaker]
    if speaker == MANAGEMENT or not own:
        return "unknown", None
    bases = {t.get("speaker_basis") for t in own}
    if bases <= {None, "transcript"}:
        return "transcript", None
    if bases & set(GUESSES):
        note = next((t.get("speaker_note") for t in own if t.get("speaker_basis") in GUESSES), None)
        return "guess", note
    note = next((t.get("speaker_note") for t in own if t.get("speaker_basis") in CONFIRMED), None)
    return "named", note
