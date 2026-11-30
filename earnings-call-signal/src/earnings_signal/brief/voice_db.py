"""Export real per-answer voice measures from the audio pipeline's SQLite database.

For every reviewed call the database has aligned Q&A audio for, each Review Copilot exchange is
matched to the database's management-answer segment with the most words in common. The export
keeps, per answer:

- the 11 aligned acoustic measures stored by the audio pipeline (Prabhav);
- Rahil's volume-normalized pause rate, pitch movement and loudness swings, computed from the
  standardized recording over the same answer window (``features.answer_voice``);
- the same measures for that speaker's earlier Q&A answers in the database (the history);
- the answer's audio window, so the brief can play the clip.

Only plain ``sqlite3`` is used, so the export runs on any machine with the database file.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from earnings_signal.brief.measures import VOICE_DIR, answer_text

ALIGNED = ("text_audio_aligned", "human_alignment_reviewed")
DB_MEASURES = ("speaking_rate", "words_per_minute", "pause_count", "long_pause_count", "average_pause_duration",
               "pitch_mean", "pitch_range", "pitch_variance", "rms_energy", "vocal_energy", "segment_duration")
RAHIL_MEASURES = ("pause_rate", "pitch_variability_st", "energy_variability_db")
MIN_SIMILARITY = 0.3
_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2}


def similarity(a: str, b: str) -> float:
    left, right = _tokens(a), _tokens(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def _name(text: str | None) -> str:
    return " ".join((text or "").casefold().split())


class VoiceDatabase:
    """Read-only view of the audio pipeline database: aligned Q&A answers and their measures."""

    def __init__(self, db_path: Path, audio_dir: Path):
        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.audio_dir = audio_dir
        self._answers: dict[str, list[dict]] = {}
        self._rahil: dict[str, dict] = {}

    def calls(self) -> list[tuple[str, str]]:
        return self.db.execute("select id, date(call_date) from earnings_calls order by call_date").fetchall()

    def _audio_choice(self, call_id: str) -> tuple[str | None, str | None]:
        row = self.db.execute(
            f"""select a.audio_file_id, count(*) from acoustic_features a join transcript_segments s on s.id = a.segment_id
                where a.call_id = ? and s.segment_type = 'management_answer' and a.quality_flag in {ALIGNED}
                group by a.audio_file_id order by count(*) desc, a.audio_file_id limit 1""", (call_id,)).fetchone()
        if not row:
            return None, None
        metrics = self.db.execute("select quality_metrics from audio_files where id = ?", (row[0],)).fetchone()
        path = (json.loads(metrics[0]) if metrics and metrics[0] else {}).get("standardized_path")
        return row[0], os.path.basename(path) if path else None

    def answers(self, call_id: str) -> list[dict]:
        """Aligned management answers for one call, with their 11 stored measures and audio window."""
        if call_id in self._answers:
            return self._answers[call_id]
        audio_id, audio_name = self._audio_choice(call_id)
        out = []
        if audio_id:
            rows = self.db.execute(
                f"""select s.id, s.speaker_name, s.text, s.sequence_number, a.name, a.value, a.start_time, a.end_time
                    from transcript_segments s join acoustic_features a on a.segment_id = s.id
                    where s.call_id = ? and s.segment_type = 'management_answer' and a.audio_file_id = ?
                      and a.quality_flag in {ALIGNED} and a.value is not null
                    order by s.sequence_number""", (call_id, audio_id)).fetchall()
            by_segment: dict[str, dict] = {}
            for sid, speaker, text, seq, name, value, start, end in rows:
                seg = by_segment.setdefault(sid, {"segment_id": sid, "speaker": speaker, "text": text or "", "sequence": seq,
                                                  "metrics": {}, "start": start, "end": end, "audio_file": audio_name})
                if name in DB_MEASURES:
                    seg["metrics"][name] = float(value)
                if start is not None and (seg["start"] is None or start < seg["start"]):
                    seg["start"] = start
                if end is not None and (seg["end"] is None or end > seg["end"]):
                    seg["end"] = end
            out = sorted(by_segment.values(), key=lambda s: s["sequence"])
        self._answers[call_id] = out
        return out

    def rahil(self, segment: dict) -> dict:
        """Rahil's volume-normalized measures over the answer window (empty if the recording is missing)."""
        if segment["segment_id"] in self._rahil:
            return self._rahil[segment["segment_id"]]
        values: dict = {}
        path = self.audio_dir / (segment.get("audio_file") or "")
        if segment.get("audio_file") and path.is_file() and segment["start"] is not None and segment["end"] is not None:
            try:
                from earnings_signal.features.answer_voice import interval_voice, word_count

                raw = interval_voice(path, [{"start_time": segment["start"], "end_time": segment["end"],
                                             "words": word_count(segment["text"])}])
                values = {name: raw.get(name) for name in RAHIL_MEASURES if raw.get(name) is not None}
            except Exception:  # noqa: BLE001 - a bad window leaves these three measures out
                values = {}
        self._rahil[segment["segment_id"]] = values
        return values

    def measures(self, segment: dict) -> dict:
        return {**segment["metrics"], **self.rahil(segment)}

    def history(self, call_id: str, call_date: str, speaker: str) -> dict[str, dict]:
        """The same speaker's earlier aligned Q&A answers in the database: {measure: {values, calls}}."""
        wanted = _name(speaker)
        out: dict[str, dict] = defaultdict(lambda: {"values": [], "calls": []})
        for prior_id, prior_date in self.calls():
            if prior_id == call_id or not prior_date or prior_date >= call_date:
                continue
            for segment in self.answers(prior_id):
                if _name(segment["speaker"]) != wanted:
                    continue
                for measure, value in self.measures(segment).items():
                    out[measure]["values"].append(value)
                    out[measure]["calls"].append(prior_id)
        return dict(out)


def export_call(vdb: VoiceDatabase, review: dict) -> dict | None:
    """Match one review's exchanges to database answers; None when the database has no aligned Q&A for it."""
    call_id, call_date = review["call_id"], review["call_date"]
    candidates = vdb.answers(call_id)
    if not candidates:
        return None
    used: set[str] = set()
    exchanges = {}
    for exchange in review["exchanges"]:
        speaker, text = answer_text(exchange)
        pool = [c for c in candidates if c["segment_id"] not in used]
        same = [c for c in pool if _name(c["speaker"]) == _name(speaker)]
        scored = sorted(((similarity(text, c["text"]), c["segment_id"]) for c in (same or pool)), reverse=True)
        if not scored or scored[0][0] < MIN_SIMILARITY:
            continue
        score, sid = scored[0]
        used.add(sid)
        segment = next(c for c in candidates if c["segment_id"] == sid)
        exchanges[exchange["exchange_id"]] = {
            "segment_id": sid, "speaker": segment["speaker"], "similarity": round(score, 3),
            "metrics": vdb.measures(segment),
            "history": vdb.history(call_id, call_date, segment["speaker"]),
            "window": {"start": segment["start"], "end": segment["end"]},
            "audio_file": segment["audio_file"],
            "audio_url": f"/api/brief/audio/{call_id}/{exchange['exchange_id']}",
        }
    return {"call_id": call_id, "source": "audio pipeline database (aligned Q&A answers)", "exchanges": exchanges}


def write_exports(reviews: list[dict], db_path: Path, audio_dir: Path, out_dir: Path | None = None) -> list[tuple[str, int, int]]:
    vdb = VoiceDatabase(db_path, audio_dir)
    folder = out_dir or VOICE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for review in sorted(reviews, key=lambda r: r["call_date"]):
        exported = export_call(vdb, review)
        if exported is None:
            continue
        (folder / f"{review['call_id']}.json").write_text(json.dumps(exported, indent=1), encoding="utf-8")
        results.append((review["call_id"], len(exported["exchanges"]), len(review["exchanges"])))
    return results
