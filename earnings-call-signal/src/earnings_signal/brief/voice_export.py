"""Bring the audio pipeline's per-answer voice measures into the trader brief.

The audio pipeline (Prabhav's Callroom builder) stores management answers as transcript segments
with aligned acoustic features in SQLite. The brief's Q&A comes from the Review Copilot reviews.
Both describe the same answers, so each review exchange is matched to the database answer segment
whose words overlap most with it. Matches below ``MIN_SIMILARITY`` are left out rather than guessed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from earnings_signal.brief.catalog import VOICE
from earnings_signal.brief.measures import VOICE_DIR, answer_text

MIN_SIMILARITY = 0.3
_WORD = re.compile(r"[a-z0-9]+")
VOICE_IDS = {measure.id for measure in VOICE}


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2}


def similarity(a: str, b: str) -> float:
    left, right = _tokens(a), _tokens(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def match_answers(exchanges: list[dict], report: dict) -> dict[str, dict]:
    """{exchange_id: {"metrics", "audio_url", "segment_id", "similarity"}} from a Callroom report."""
    segments = (report.get("call") or {}).get("segments") or {}
    turns = {turn["segment_id"]: turn for turn in ((report.get("call") or {}).get("audio") or {}).get("turns") or []
             if turn.get("section") == "management_answer" and turn.get("metrics")}
    used: set[str] = set()
    matches = {}
    for exchange in exchanges:
        _, text = answer_text(exchange)
        scored = sorted(((similarity(text, (segments.get(sid) or {}).get("text", "")), sid) for sid in turns if sid not in used),
                        reverse=True)
        if not scored or scored[0][0] < MIN_SIMILARITY:
            continue
        score, sid = scored[0]
        used.add(sid)
        metrics = {name: row.get("value") for name, row in turns[sid]["metrics"].items()
                   if name in VOICE_IDS and isinstance(row, dict) and row.get("value") is not None}
        matches[exchange["exchange_id"]] = {"metrics": metrics, "audio_url": turns[sid].get("audio_url"),
                                            "segment_id": sid, "similarity": round(score, 3)}
    return matches


def write_export(call_id: str, matches: dict[str, dict], out_dir: Path | None = None) -> Path:
    folder = out_dir or VOICE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{call_id}.json"
    path.write_text(json.dumps({"call_id": call_id, "source": "audio pipeline database via build_callroom_report",
                                "exchanges": matches}, indent=1), encoding="utf-8")
    return path
