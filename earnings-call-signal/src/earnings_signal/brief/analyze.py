"""Build trader-brief data for any company from its podcast-sourced earnings calls.

The repo's agents do the retrieval: Rahil's sourcing agent finds and downloads the call replays from
public podcast feeds and Whisper transcribes them (``scripts/source_earnings_calls.py``); the Q&A
labeling agent finds where the Q&A starts and tags each line (``scripts/label_qa_speakers.py``).
This module takes it from there, for every labeled call of one ticker:

1. cut the Q&A into analyst questions and executive answers (``sourced``), with analyst names and
   firms from the operator's introductions and the publisher's episode notes (``people``);
2. name the executive giving each answer from hand-offs and voice samples (``speakers``);
3. score every exchange with the same Qwen judge and quote check as the FactSet library;
4. assemble reviews with history from the company's earlier sourced calls;
5. measure each answer's voice from the call's own recording (the same acoustic code as the audio
   pipeline, plus Rahil's normalized pause, pitch and loudness measures);
6. add the stock's move around each call from daily closing prices.

Nothing here is simulated: a step that cannot run leaves its part of the page empty.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from earnings_signal.brief import labels as speaker_labels
from earnings_signal.brief.measures import VOICE_DIR
from earnings_signal.brief.people import Roster, chapter_speakers, listed_executives
from earnings_signal.brief.sourced import parsed_transcript, qa_spans
from earnings_signal.brief.speakers import (MANAGEMENT, call_candidates, call_samples, finalize_names, name_executives,
                                            voice_check)
from earnings_signal.review.evasiveness import ExchangeScorer
from earnings_signal.review.library import (MARKET_CSV, REVIEW_DIR, PairedCall, ScoredCall, assemble, score_paired,
                                            write_reports)
from earnings_signal.review.pairing import pair_exchanges, short_role
from earnings_signal.review.schema import MarketContext

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data/processed"
SOURCED_DIR = REVIEW_DIR / "sourced"
LABELS_SUFFIX = "_qa_labels_v1.json"
DB_MEASURES = ("speaking_rate", "words_per_minute", "pause_count", "long_pause_count", "average_pause_duration",
               "pitch_mean", "pitch_range", "pitch_variance", "rms_energy", "vocal_energy", "segment_duration")
RAHIL_MEASURES = ("pause_rate", "pitch_variability_st", "energy_variability_db")
_CALL_ID = re.compile(r"^(?P<ticker>.+?)-(?:fy(?P<year>\d{4})q(?P<q>\d)|unknownq)-(?P<date>\d{8})$")
Progress = Callable[[str, dict], None]


def _local(path: str | None, folder: Path) -> Path | None:
    """A path written on another computer, found again in this computer's data folder."""
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    local = folder / candidate.name
    return local if local.is_file() else None


def labeled_calls(ticker: str, processed: Path = PROCESSED) -> list[dict]:
    """Every labeled sourced call of a ticker, oldest first, with its transcript loaded."""
    calls = []
    for path in sorted(processed.glob(f"{ticker.lower()}-*{LABELS_SUFFIX}")):
        try:
            label = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if label.get("status") not in (None, "completed", "labeled") and not label.get("segments"):
            continue
        transcript = _local(label.get("transcript_path"), processed)
        qa = (label.get("qa_start") or {}).get("segment_index")
        if transcript is None or qa is None or not label.get("segments"):
            continue
        whisper = json.loads(transcript.read_text(encoding="utf-8")).get("segments") or []
        call_id = label.get("call_id") or path.name.removesuffix(LABELS_SUFFIX)
        calls.append({"label": label, "call_id": call_id, "meta": call_meta(call_id, label),
                      "prepared": whisper[:qa], "audio": _local(label.get("audio_path"), processed)})
    return sorted(calls, key=lambda c: c["meta"]["call_date"])


def call_meta(call_id: str, label: dict) -> dict:
    match = _CALL_ID.match(call_id)
    raw_date = match.group("date") if match else "00000000"
    call_date = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
    if match and match.group("year"):
        fiscal, period = f"FY{match.group('year')}Q{match.group('q')}", f"Q{match.group('q')} FY{match.group('year')}"
    else:
        fiscal, period = f"Call {call_date}", f"Call on {call_date}"
    ticker = (label.get("ticker") or call_id.split("-")[0]).upper()
    try:  # the podcast title names the quarter; the company's own 10-Q / 10-K decides it when available
        from earnings_signal.brief import sec

        found = sec.call_period(ticker, call_date)
    except Exception:  # noqa: BLE001 - offline: keep the title's quarter
        found = None
    if found:
        fiscal, period = found["fiscal_quarter"], found["months"]
    return {"call_id": call_id, "company": label.get("company") or (label.get("ticker") or "").upper(),
            "ticker": ticker, "fiscal_quarter": fiscal,
            "period_label": period, "call_date": call_date, "source_url": label.get("source_url")}


def pair_calls(calls: list[dict], labeled: dict[str, dict[str, str]] | None = None) -> tuple[list[PairedCall], dict[str, dict], dict]:
    """Q&A pairs for each call, plus each answer turn's time window and a naming report.

    ``labeled``: speaker names typed in on the page, {call_id: {start of turn text: name}}."""
    roster = Roster.from_labels([c["label"] for c in calls])
    order = [c["call_id"] for c in calls]
    spans, samples = {}, {}
    for call in calls:
        label = call["label"]
        spans[call["call_id"]] = qa_spans(label["segments"], roster, label.get("chapters"))
        samples[call["call_id"]] = call_samples(
            spans[call["call_id"]], call["prepared"], call["audio"], roster,
            chapter_speakers(label.get("chapters"), (label.get("qa_start") or {}).get("time")),
            (labeled or {}).get(call["call_id"]))
    pooled: dict[str, list[float]] = {}
    for found in samples.values():
        for name, values in found.items():
            pooled.setdefault(name, []).extend(values)
    paired, windows, naming, candidates = [], {}, {}, {}
    for index, call in enumerate(calls):
        call_id = call["call_id"]
        candidates[call_id] = call_candidates(order, index, samples, listed_executives(call["label"]), roster)
        name_executives(spans[call_id], call["audio"], roster, pooled, candidates[call_id])
    check = voice_check([span for found in spans.values() for span in found])
    for call in calls:
        call_id = call["call_id"]
        naming[call_id] = {**finalize_names(spans[call_id], candidates[call_id], check["trusted"]), "voice_check": check}
        participants = {}
        for span in spans[call_id]:
            if span.kind == "analyst" and span.analyst:
                participants[span.analyst] = {"role": "analyst", "title": "Analyst", "firm": span.firm}
            elif span.kind == "executive" and span.speaker and span.speaker != MANAGEMENT:
                participants[span.speaker] = {"role": "management", "title": roster.executives.get(span.speaker), "firm": None}
        windows[call_id] = {span.text: {"start": span.start, "end": span.end, "basis": span.how, "note": span.note}
                            for span in spans[call_id] if span.kind == "executive"}
        parsed = parsed_transcript(call_id, spans[call_id])
        raws = pair_exchanges(parsed, participants)
        paired.append(PairedCall(meta=call["meta"], raws=raws, participants=participants,
                                 transcript_format="podcast_whisper", segments=len(parsed.segments)))
    return paired, windows, naming


def answer_voice(audio: Path, start: float, end: float, text: str) -> dict:
    """The 11 audio-pipeline measures plus Rahil's 3, for one answer window of a recording."""
    from earnings_signal.features.acoustic import extract_turn_features
    from earnings_signal.features.answer_voice import interval_voice, word_count
    from earnings_signal.schemas import TranscriptSegmentSchema

    segment = TranscriptSegmentSchema(id="answer", call_id="answer", segment_type="management_answer",
                                      start_time=start, end_time=end, text=text or "-", source="whisper")
    values = {}
    for name, feature in extract_turn_features(audio, segment).items():
        if name in DB_MEASURES and feature.value is not None:
            values[name] = float(feature.value)
    try:
        rahil = interval_voice(audio, [{"start_time": start, "end_time": end, "words": word_count(text)}])
        values.update({name: float(rahil[name]) for name in RAHIL_MEASURES if rahil.get(name) is not None})
    except Exception:  # noqa: BLE001 - a bad window leaves these three out
        pass
    return values


def export_voice(reviews: dict, calls: list[dict], windows: dict[str, dict], voice_dir: Path = VOICE_DIR,
                 progress: Progress | None = None) -> dict[str, int]:
    """Write ``brief_voice/<call_id>.json`` for each sourced call with a recording.

    No history is stored: the page compares each answer with the same person's earlier answers when
    it builds the brief, so a speaker labeled on the page, or a best guess, is handled there."""
    voice_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    by_id = {c["call_id"]: c for c in calls}
    for call_id in sorted(reviews, key=lambda cid: by_id[cid]["meta"]["call_date"]):
        audio, review = by_id[call_id]["audio"], reviews[call_id]
        if audio is None:
            continue
        exchanges = {}
        for n, exchange in enumerate(review.exchanges, start=1):
            speaker = exchange.primary_executive or MANAGEMENT
            turns = [t for t in exchange.answer_turns if t.speaker == speaker and t.text in windows.get(call_id, {})]
            if not turns:
                continue
            turn = max(turns, key=lambda t: windows[call_id][t.text]["end"] - windows[call_id][t.text]["start"])
            window = windows[call_id][turn.text]
            try:
                metrics = answer_voice(audio, window["start"], window["end"], turn.text)
            except Exception:  # noqa: BLE001 - an unreadable window leaves this answer without voice measures
                metrics = {}
            if not metrics:
                continue
            exchanges[exchange.exchange_id] = {
                "segment_id": None, "speaker": speaker, "text": turn.text[:160], "similarity": None, "metrics": metrics,
                "history": None,  # built on the page from earlier calls, so labels and guesses are respected
                "window": window, "audio_file": audio.name,
                "audio_url": f"/api/brief/audio/{call_id}/{exchange.exchange_id}",
            }
            if progress:
                progress("voice", {"call_id": call_id, "done": n, "total": len(review.exchanges)})
        (voice_dir / f"{call_id}.json").write_text(json.dumps(
            {"call_id": call_id, "source": "podcast replay recording (answer windows from the Whisper transcript)",
             "exchanges": exchanges}, indent=1), encoding="utf-8")
        counts[call_id] = len(exchanges)
    return counts


def build_company(ticker: str, llm=None, processed: Path = PROCESSED, out_dir: Path = REVIEW_DIR,
                  voice_dir: Path = VOICE_DIR, progress: Progress | None = None, prices: bool = True) -> dict:
    """Score, assemble and write every labeled sourced call of ``ticker``. Returns a summary."""
    from earnings_signal.brief import prices as price_data

    calls = labeled_calls(ticker, processed)
    if not calls:
        raise LookupError(f"No labeled podcast calls for {ticker.upper()} yet.")
    paired, windows, naming = pair_calls(calls, speaker_labels.by_text(ticker))
    scored = []
    for item in paired:
        if progress:
            progress("pairs", {"call_id": item.meta["call_id"], "exchanges": len(item.raws)})
        scorer = ExchangeScorer(llm, item.meta["company"], item.meta["ticker"])
        scored_now = score_paired(item, scorer, out_dir / "sourced", progress=progress)
        # A cached verdict is reused for an unchanged exchange, but who asked and who answered always
        # come from this run (speaker naming may have changed since the verdict was cached).
        raws = {raw.exchange_id: raw for raw in item.raws}
        named = windows.get(item.meta["call_id"], {})

        def with_basis(turns):
            return [t.model_copy(update={"speaker_basis": (named.get(t.text) or {}).get("basis"),
                                         "speaker_note": (named.get(t.text) or {}).get("note")}) for t in turns]

        exchanges = [x.model_copy(update={
            "order": raw.order, "analyst": raw.analyst, "firm": raw.firm, "executives": raw.executives,
            "primary_executive": raw.primary_executive, "question_turns": raw.question_turns,
            "answer_turns": with_basis(raw.answer_turns)}) for x in scored_now if (raw := raws.get(x.exchange_id))]
        scored.append(ScoredCall(item.meta, exchanges, item.participants, item.transcript_format))
    reports = assemble(scored, MARKET_CSV if MARKET_CSV.exists() else None, origin="sourced", root=ROOT)
    for call_id, review in reports.items():
        executives = []
        for person in review.executives:
            executives.append(person if person.role or not person.title else person.model_copy(update={"role": short_role(person.title)}))
        update = {"executives": [person for person in executives if person.name != MANAGEMENT]}
        if prices and not review.market.available:
            from earnings_signal.brief import sec

            moved = price_data.reaction(review.ticker, review.call_date, released=sec.release_time(review.ticker, review.call_date))
            update["market"] = MarketContext(**{k: v for k, v in moved.items() if k in MarketContext.model_fields})
        reports[call_id] = review.model_copy(update=update)
    write_reports(reports, out_dir, subdir="sourced")
    voice = export_voice(reports, calls, windows, voice_dir, progress)
    return {
        "ticker": ticker.upper(), "calls": len(reports),
        "exchanges": {cid: len(r.exchanges) for cid, r in reports.items()},
        "named_answers": {cid: f"{n['named']}/{n['answers']}" for cid, n in naming.items()},
        "guessed_answers": {cid: f"{n['guessed']}/{n['answers']}" for cid, n in naming.items()},
        "voice_check": next(iter(naming.values()))["voice_check"] if naming else None,
        "voice_answers": voice,
        "scorer": "llm" if llm else "rules",
    }
