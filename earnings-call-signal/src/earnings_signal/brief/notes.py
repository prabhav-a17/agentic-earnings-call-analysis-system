"""Very short plain-English notes for metric comparisons, written by a local Llama model.

One model call per answer (or per executive) covers all of its measures. Every note is checked
before it is shown: at most 16 words, no guesses about feelings, honesty or the stock, and every
number must come from the comparison it describes. A note that fails falls back to the template
sentence. Results are cached on disk, so the demo never waits twice for the same note.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path

from earnings_signal.providers.ollama import OllamaChat, OllamaError, ollama_status

NOTE_MODEL = os.environ.get("BRIEF_NOTE_MODEL", "llama3.1:8b")
PROMPT_VERSION = "brief-notes-v1"
CACHE = Path(__file__).resolve().parents[3] / "data/processed/brief/notes_cache.jsonl"
MAX_WORDS = 16
SIZE = {"unusual": "large", "notable": "moderate", "typical": "small"}
_BANNED = re.compile(r"\b(lie|lies|lying|lied|decept\w*|dishonest\w*|honest\w*|nervous\w*|anxi\w*|stress\w*|"
                     r"confiden\w*|fear\w*|worr\w*|buy|sell|stock|shares?|invest\w*|z-?scores?|standard deviations?|sigma)\b", re.I)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_lock = threading.Lock()

SYSTEM = (
    "You write very short notes for a busy stock trader. Each note says how one measure of an executive's answer "
    "compared with that executive's usual answers on earlier earnings calls.\n"
    "Rules: one plain sentence per item, at most 12 words. Lead with the change, for example 'Spoke 18% faster than usual.' "
    "Use only the numbers given in the item; you may round them. If the size is small, say it was about usual. "
    "Never guess at feelings, honesty, motives or the stock price. Do not mention statistics."
)
SCHEMA = {"type": "object", "properties": {"notes": {"type": "array", "items": {
    "type": "object", "properties": {"id": {"type": "string"}, "note": {"type": "string"}}, "required": ["id", "note"]}}},
    "required": ["notes"]}


def _change(c: dict) -> str:
    if c.get("usual") is None or c.get("value") is None:
        return "no earlier answers"
    if c["value"] == c["usual"]:
        return "same as usual"
    word = c.get("word") or ("higher" if c["value"] > c["usual"] else "lower")
    if c["metric"].endswith("_share") or c["metric"] == "deflection_rate":
        return f"{abs(c['value'] - c['usual']) * 100:.0f} percentage points {word}"
    if c.get("pct") is None:
        return word
    return f"{abs(c['pct']) * 100:.0f}% {word}"


def items_for(comparisons: list[dict]) -> list[dict]:
    return [{"id": c["metric"], "measure": c["name"].lower(), "this_answer": c["value_text"], "usual": c["usual_text"],
             "change": _change(c), "size": SIZE[c["flag"]]}
            for c in comparisons if c.get("flag") in SIZE]


def _allowed_numbers(item: dict) -> list[float]:
    found = _NUMBER.findall(" ".join(str(item[key]) for key in ("this_answer", "usual", "change")))
    return [float(n) for n in found]


def check(note: str, item: dict) -> bool:
    text = (note or "").strip()
    if not text or len(text.split()) > MAX_WORDS or _BANNED.search(text):
        return False
    allowed = _allowed_numbers(item)
    for raw in _NUMBER.findall(text):
        value = float(raw)
        if not any(abs(value - a) <= max(1.0, 0.03 * abs(a)) for a in allowed):
            return False
    return True


def _key(model: str, speaker: str, items: list[dict]) -> str:
    blob = json.dumps({"model": model, "prompt": PROMPT_VERSION, "speaker": speaker, "items": items}, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> dict | None:
    if not CACHE.exists():
        return None
    with _lock:
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("key") == key:
                return row.get("notes")
    return None


def _cache_put(key: str, notes: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with _lock, CACHE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"key": key, "notes": notes}) + "\n")


def notes_for(comparisons: list[dict], speaker: str, llm: OllamaChat | None = None, model: str = NOTE_MODEL,
              use_model: bool = True) -> dict:
    """{"status": "llm" | "cached" | "template", "model": str, "notes": {metric: note}}."""
    items = items_for(comparisons)
    templates = {c["metric"]: c.get("note") for c in comparisons}
    if not items:
        return {"status": "template", "model": None, "notes": templates}
    key = _key(model, speaker, items)
    cached = _cache_get(key)
    if cached:
        return {"status": "cached", "model": model, "notes": {**templates, **cached}}
    if not use_model:
        return {"status": "template", "model": None, "notes": templates}
    if llm is None:
        status = ollama_status(model)
        if not (status["running"] and status["model_available"]):
            return {"status": "template", "model": None, "notes": templates, "reason": "model not running"}
        llm = OllamaChat(model, num_ctx=4096, timeout=120.0, temperature=0.0)
    try:
        raw = llm.chat_json([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": json.dumps({"executive": speaker, "items": items})}], SCHEMA)
        produced = {row.get("id"): row.get("note", "").strip() for row in json.loads(raw).get("notes") or []}
    except (OllamaError, ValueError, TypeError, AttributeError) as error:
        return {"status": "template", "model": None, "notes": templates, "reason": str(error)[:200]}
    good = {item["id"]: produced[item["id"]] for item in items if check(produced.get(item["id"], ""), item)}
    if good:
        _cache_put(key, good)
    return {"status": "llm", "model": model, "notes": {**templates, **good},
            "checked": {"kept": len(good), "replaced_by_template": len(items) - len(good)}}
