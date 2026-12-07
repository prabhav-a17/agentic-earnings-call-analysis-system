"""Per-answer values for every measure, and how each answer compares with the speaker's usual.

Word measures are computed from the transcript text. Voice measures come from the call's recording
(``data/processed/brief_voice/<call_id>.json``, written by ``scripts/export_brief_voice.py`` for the
audio pipeline database and by ``brief.analyze`` for podcast-sourced calls). When a call has no
measured recording its voice measures are simply absent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev

from earnings_signal.agents.linguistic import NUMBER
from earnings_signal.brief.catalog import ANSWER_MEASURES, BY_ID, WORDS, Measure, display, meaning
from earnings_signal.features import answer_insights, qa_language
from earnings_signal.review.deviation import _FORWARD_RE, _HEDGE_RE

MIN_ANSWERS = 5  # earlier answers needed before a comparison is scored
MIN_CALLS = 2  # ...spread over at least this many earlier calls
UNUSUAL, NOTABLE = 2.0, 1.5


# ---------- word measures (real, from the transcript) ----------

def word_values(question: str, answer: str) -> dict[str, float | None]:
    words = len(answer.split())
    if not words:
        return {measure.id: None for measure in WORDS}
    per_100 = lambda count: 100.0 * count / words  # noqa: E731
    shift = answer_insights.topic_shift(question, answer)
    certainty = answer_insights.certainty_statements(answer)
    sentences = certainty["sentences"]
    share = lambda name: certainty["counts"][name] / sentences if sentences else None  # noqa: E731
    return {
        "answer_words": float(words),
        "hedges_per_100": per_100(len(_HEDGE_RE.findall(answer))),
        "numbers_per_100": per_100(len(NUMBER.findall(answer))),
        "forward_per_100": per_100(len(_FORWARD_RE.findall(answer))),
        "on_topic_share": shift["on_topic_share"] if shift else None,
        "question_overlap": qa_language.overlap(question, answer),
        "committed_share": share("committed"),
        "conditional_share": share("conditional"),
        "hedged_share": share("hedged"),
    }


# ---------- real voice values exported from the audio pipeline ----------

VOICE_DIR = Path(__file__).resolve().parents[3] / "data/processed/brief_voice"


def real_voice(call_id: str, voice_dir: Path | None = None) -> dict | None:
    """{exchange_id: {"metrics": {...}, "audio_url": str | None}} or None when not exported yet."""
    path = (voice_dir or VOICE_DIR) / f"{call_id}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data.get("exchanges") or None


# ---------- comparisons ----------

@dataclass
class History:
    values: dict[str, list[float]] = field(default_factory=dict)
    calls: dict[str, set[str]] = field(default_factory=dict)

    def add(self, measure_id: str, value: float | None, call_id: str) -> None:
        if value is None:
            return
        self.values.setdefault(measure_id, []).append(float(value))
        self.calls.setdefault(measure_id, set()).add(call_id)


def compare(measure: Measure, value: float | None, history: History | None, source: str) -> dict | None:
    if value is None:
        return None
    past = (history.values.get(measure.id) if history else None) or []
    n_calls = len(history.calls.get(measure.id, ())) if history else 0
    usual = mean(past) if past else None
    sd = stdev(past) if len(past) >= 2 else None
    z = flag = None
    if len(past) >= MIN_ANSWERS and n_calls >= MIN_CALLS and usual is not None:
        z = (value - usual) / max(sd or 0.0, measure.floor)
        flag = "unusual" if abs(z) >= UNUSUAL else "notable" if abs(z) >= NOTABLE else "typical"
    else:
        flag = "too_new"
    pct = (value - usual) / abs(usual) if usual else None
    low = high = None
    if usual is not None and sd is not None:
        spread = NOTABLE * max(sd, measure.floor)  # outside this range = flagged notable or unusual
        low, high = max(usual - spread, 0.0), usual + spread  # every measure is zero or more
    direction = None if usual is None or value == usual else ("up" if value > usual else "down")
    return {
        "measured": measure.help, "meaning": meaning(measure.id, flag, direction),
        "low_text": display(measure, low), "high_text": display(measure, high),
        "metric": measure.id, "name": measure.name, "group": measure.group, "help": measure.help,
        "origin": measure.origin, "source": source, "headline": measure.headline,
        "value": value, "usual": usual, "low": low, "high": high,
        "min": min(past) if past else None, "max": max(past) if past else None,
        "value_text": display(measure, value), "usual_text": display(measure, usual),
        "n_prior": len(past), "calls_prior": n_calls,
        "pct": pct, "z": round(z, 2) if z is not None else None, "flag": flag,
        "direction": None if usual is None or value == usual else ("up" if value > usual else "down"),
        "word": None if usual is None or value == usual else (measure.up if value > usual else measure.down),
    }


def rank(comparisons: list[dict]) -> list[dict]:
    """Biggest difference first; measures without enough history go last."""
    return sorted(comparisons, key=lambda c: (c["z"] is None, -abs(c["z"] or 0.0), c["group"] != "voice"))


def template_note(c: dict) -> str:
    """The plain fallback sentence when the local model is off or its note fails the checks."""
    measure = BY_ID[c["metric"]]
    if c["flag"] == "too_new":
        return f"{measure.name}: too few earlier answers to compare ({c['n_prior']} so far)."
    if c.get("usual") is None or c.get("word") is None:
        return f"{measure.name}: same as usual ({c['value_text']})."
    pair = f"{display(measure, c['value'], unit=False)} vs {c['usual_text']}"
    if abs(c.get("z") or 0) < 0.5:
        return f"{measure.name}: about usual ({pair})."
    if measure.kind == "share":
        change = f"{abs(c['value'] - c['usual']) * 100:.0f} points {c['word']}"
    elif c.get("pct") is not None:
        change = f"{abs(c['pct']) * 100:.0f}% {c['word']}"
    else:
        change = c["word"]
    return f"{measure.name}: {change} than usual ({pair})."


def answer_text(exchange: dict) -> tuple[str, str]:
    """(speaker, text) for an exchange: the primary executive's turns, else all answer turns."""
    turns = exchange.get("answer_turns") or []
    primary = exchange.get("primary_executive")
    own = [t for t in turns if primary and t.get("speaker") == primary]
    chosen = own or turns
    speaker = primary if own else (chosen[0].get("speaker") if chosen else primary) or "Management"
    return speaker, " ".join(t.get("text", "") for t in chosen).strip()


ALL_IDS = [measure.id for measure in ANSWER_MEASURES]
