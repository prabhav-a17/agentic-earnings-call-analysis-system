"""Assemble the trader brief for one company and call.

Analyzed companies (NVIDIA in the demo library, plus any uploaded transcript) use their saved
CallReview files: real questions, verdicts, quotes and word measures. Voice measures are real when
the audio pipeline's export exists for the call, otherwise sample values. Every other ticker gets a
labeled sample call. SEC facts come from the bundled S&P 500 snapshot for every listed company.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

from earnings_signal.brief import snapshot as snap
from earnings_signal.brief.catalog import ANSWER_MEASURES, BY_ID, DEFLECTION, VOICE, WORDS, display, meaning
from earnings_signal.brief.measures import (History, answer_text, compare, rank, real_voice, sample_voice,
                                            sample_words, template_note, word_values)
from earnings_signal.brief.sample import sample_review
from earnings_signal.review.library import REVIEW_DIR

TICKER = re.compile(r"^[A-Za-z][A-Za-z.]{0,9}$")
VERDICT_WEIGHT = {"deflected": 2.0, "partial": 1.0, "answered": 0.0}
VOICE_IDS = [m.id for m in VOICE]


# ---------- loading saved reviews ----------

def _review_files(review_dir: Path) -> list[tuple[Path, str]]:
    files = []
    for folder, origin in ((review_dir, "library"), (review_dir / "uploads", "upload")):
        if folder.exists():
            files += [(path, origin) for path in sorted(folder.glob("*.json")) if path.name != "index.json"]
    return files


@lru_cache(maxsize=64)
def _read(path: str, mtime: float) -> dict | None:  # noqa: ARG001 - mtime is part of the cache key
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and "exchanges" in data and "call_id" in data else None


def load_reviews(review_dir: Path = REVIEW_DIR) -> list[dict]:
    reviews = []
    for path, origin in _review_files(review_dir):
        data = _read(str(path), path.stat().st_mtime)
        if data:
            reviews.append({**data, "origin": data.get("origin") or origin})
    return reviews


def analyzed_tickers(review_dir: Path = REVIEW_DIR) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for review in load_reviews(review_dir):
        ticker = review["ticker"].upper()
        row = out.setdefault(ticker, {"ticker": ticker, "company": review["company"], "calls": 0, "latest": None})
        row["calls"] += 1
        if not row["latest"] or review["call_date"] > row["latest"]:
            row["latest"], row["company"] = review["call_date"], review["company"]
    return out


# ---------- per-answer measures ----------

def _measure(ticker: str, review: dict, exchange: dict, voice_export: dict | None) -> tuple[str, dict, dict, str | None, dict | None]:
    """(speaker, values, sources per group, audio url, exported voice history) for one exchange."""
    speaker, text = answer_text(exchange)
    key = exchange["exchange_id"]
    if review.get("origin") == "sample":
        words = sample_words(ticker, speaker, key)
        return speaker, {**sample_voice(ticker, speaker, key, words["answer_words"]), **words}, \
            {"voice": "sample", "words": "sample"}, None, None
    words = word_values(exchange.get("question", ""), text)
    exported = (voice_export or {}).get(key) or {}
    if exported.get("metrics"):
        voice = {measure_id: exported["metrics"].get(measure_id) for measure_id in VOICE_IDS}
        return speaker, {**voice, **words}, {"voice": "real", "words": "real"}, exported.get("audio_url"), exported.get("history")
    return speaker, {**sample_voice(ticker, speaker, key, words["answer_words"]), **words}, \
        {"voice": "sample", "words": "real"}, None, None


def _histories(ticker: str, earlier: list[dict]) -> dict[tuple[str, str, str], History]:
    """History per (speaker, group, source) from earlier calls, so real and sample values never mix."""
    histories: dict[tuple[str, str, str], History] = {}
    for review in earlier:
        export = real_voice(review["call_id"]) if review.get("origin") != "sample" else None
        for exchange in review["exchanges"]:
            speaker, values, sources, _, _ = _measure(ticker, review, exchange, export)
            for measure in ANSWER_MEASURES:
                key = (speaker, measure.group, sources[measure.group])
                histories.setdefault(key, History()).add(measure.id, values.get(measure.id), review["call_id"])
    return histories


def _sample_earlier(ticker: str, review: dict) -> list[dict]:
    """Three placeholder earlier calls with the same executives, for sample companies."""
    calls = []
    for k in (3, 2, 1):
        exchanges = [{**x, "exchange_id": f"{x['exchange_id']}-prior{k}"} for x in review["exchanges"]]
        calls.append({"call_id": f"{review['call_id']}-prior{k}", "origin": "sample", "exchanges": exchanges})
    return calls


def _exported_history(voice_history: dict) -> History:
    history = History()
    for measure_id, row in voice_history.items():
        for value, call_id in zip(row.get("values") or [], row.get("calls") or []):
            history.add(measure_id, value, call_id)
    return history


def _comparisons(values: dict, sources: dict, speaker: str, histories: dict, voice_history: dict | None = None) -> list[dict]:
    out = []
    exported = _exported_history(voice_history) if voice_history is not None else None
    for measure in ANSWER_MEASURES:
        source = sources[measure.group]
        history = histories.get((speaker, measure.group, source))
        if measure.group == "voice" and source == "real" and exported is not None:
            history = exported
        c = compare(measure, values.get(measure.id), history, source)
        if c:
            c["note"], c["note_source"] = template_note(c), "template"
            out.append(c)
    return rank(out)


# ---------- the brief ----------

def _calls_for(reviews: list[dict], ticker: str) -> list[dict]:
    return sorted((r for r in reviews if r["ticker"].upper() == ticker), key=lambda r: r["call_date"])


def _counts(review: dict) -> dict:
    s = review["summary"]
    return {"call_id": review["call_id"], "fiscal_quarter": review["fiscal_quarter"], "call_date": review.get("call_date"),
            "period_label": review.get("period_label"), "origin": review.get("origin"), "questions": s["questions"],
            "answered": s["answered"], "partial": s["partial"], "deflected": s["deflected"]}


def _guidance(review: dict) -> tuple[list[dict], list[dict], str]:
    if review.get("origin") == "sample":
        g = review["sample_guidance"]
        return [{**g, "prior_quote": None, "current_quote": None}], [], "sample"
    report = snap.curated_report(review["call_id"])
    if not report:
        return [], [], "none"
    guidance = []
    for item in (report.get("additional_features") or {}).get("prior_quarter_guidance") or []:
        now, prior = item.get("current") or {}, (item.get("prior_candidates") or [{}])[0]
        quote = lambda claim: next(({"speaker": e.get("speaker"), "call_id": e.get("call_id"), "text": e.get("quote")}  # noqa: E731
                                    for e in claim.get("evidence") or []), None)
        guidance.append({"metric": now.get("metric") or now.get("topic"), "period": now.get("period"), "unit": now.get("unit"),
                         "prior": "–".join(prior.get("figure_literals") or []) or None,
                         "current": "–".join(now.get("figure_literals") or []) or None,
                         "status": item.get("status"), "statement": now.get("statement"),
                         "prior_quote": quote(prior), "current_quote": quote(now)})
    takeaways = [{"topic": c.get("topic"), "statement": c.get("statement"), "kind": c.get("kind"),
                  "quote": (c.get("evidence") or [{}])[0].get("quote"), "speaker": (c.get("evidence") or [{}])[0].get("speaker"),
                  "section": (c.get("evidence") or [{}])[0].get("section")}
                 for c in (report.get("transcript_analysis") or {}).get("claims") or [] if c.get("evidence")]
    return guidance, takeaways, "real"


def _executive_cards(review: dict, answers: list[dict], histories: dict) -> list[dict]:
    roles = {e["name"]: e for e in review.get("executives") or []}
    by_speaker: dict[str, list[dict]] = {}
    for answer in answers:
        by_speaker.setdefault(answer["speaker"], []).append(answer)
    cards = []
    for speaker, rows in by_speaker.items():
        sources = rows[0]["sources"]
        averaged = {}
        for measure in ANSWER_MEASURES:
            values = [r["values"].get(measure.id) for r in rows if r["values"].get(measure.id) is not None]
            averaged[measure.id] = mean(values) if values else None
        voice_history = next((r["voice_history"] for r in rows if r.get("voice_history") is not None), None)
        comparisons = _comparisons(averaged, sources, speaker, histories, voice_history)
        own = [x for x in review["exchanges"] if x.get("primary_executive") == speaker]
        dodge = next((m for m in review.get("exec_metrics") or [] if m["executive"] == speaker and m["metric"] == "deflection_rate"), None)
        if dodge and dodge.get("value") is not None:
            flag = {"unusual": "unusual", "notable": "notable", "none": "typical"}.get(dodge["flag"], "too_new")
            c = {"metric": DEFLECTION.id, "name": DEFLECTION.name, "group": "words", "help": DEFLECTION.help,
                 "origin": DEFLECTION.origin, "source": "real", "value": dodge["value"], "usual": dodge.get("baseline_mean"),
                 "low": None, "high": None, "min": None, "max": None, "value_text": display(DEFLECTION, dodge["value"]),
                 "usual_text": display(DEFLECTION, dodge.get("baseline_mean")), "n_prior": len(dodge.get("history") or []),
                 "calls_prior": len([h for h in dodge.get("history") or [] if h.get("value") is not None]),
                 "pct": None, "z": dodge.get("z") if flag != "too_new" else None, "flag": flag,
                 "direction": None, "word": None}
            if c["usual"] is not None and c["value"] != c["usual"]:
                c["direction"] = "up" if c["value"] > c["usual"] else "down"
                c["word"] = DEFLECTION.up if c["value"] > c["usual"] else DEFLECTION.down
            c.update({"measured": DEFLECTION.help, "meaning": meaning(DEFLECTION.id, c["flag"], c["direction"]),
                      "low_text": "–", "high_text": "–", "headline": True})
            c["note"], c["note_source"] = template_note(c), "template"
            comparisons = rank(comparisons + [c])
        role = roles.get(speaker) or {}
        cards.append({"name": speaker, "role": role.get("role"), "title": role.get("title"), "answers": len(rows),
                      "questions_led": len(own), "dodged": sum(x["verdict"] == "deflected" for x in own),
                      "measures": comparisons})
    cards.sort(key=lambda card: -card["answers"])
    return cards


def build_brief(ticker: str, call_id: str | None = None, review_dir: Path = REVIEW_DIR) -> dict:
    ticker = ticker.upper()
    if not TICKER.match(ticker):
        raise LookupError(ticker)
    listed = snap.company(ticker)
    reviews = load_reviews(review_dir)
    calls = _calls_for(reviews, ticker)
    analyzed = bool(calls)
    financials = snap.financials(ticker)
    if analyzed:
        review = next((r for r in calls if r["call_id"] == call_id), None) if call_id else calls[-1]
        if review is None:
            raise LookupError(call_id)
        earlier = [r for r in calls if r["call_date"] < review["call_date"]]
        history_counts = [_counts(r) for r in earlier]
    else:
        name = (listed or {}).get("name") or ticker
        review = sample_review(ticker, name, financials.get("latest_period_end"))
        if call_id and call_id != review["call_id"]:
            raise LookupError(call_id)
        earlier = _sample_earlier(ticker, review)
        history_counts = review["sample_history"]

    histories = _histories(ticker, earlier)
    export = real_voice(review["call_id"]) if analyzed else None
    answers, exchanges = [], []
    for exchange in review["exchanges"]:
        speaker, values, sources, audio_url, voice_history = _measure(ticker, review, exchange, export)
        measures = _comparisons(values, sources, speaker, histories, voice_history)
        answers.append({"speaker": speaker, "values": values, "sources": sources, "voice_history": voice_history})
        voice_z = max((abs(c["z"]) for c in measures if c["group"] == "voice" and c["z"] is not None
                       and BY_ID[c["metric"]].headline), default=0.0)
        exchanges.append({**exchange, "speaker": speaker, "audio_url": audio_url, "measures": measures,
                          "listen_score": round(VERDICT_WEIGHT.get(exchange["verdict"], 0) + 0.6 * voice_z, 3)})

    top = []
    for x in exchanges:
        for c in x["measures"]:
            if c["z"] is not None and c["flag"] in ("unusual", "notable") and BY_ID[c["metric"]].headline:
                top.append({**c, "exchange_id": x["exchange_id"], "order": x["order"], "speaker": x["speaker"]})
    top.sort(key=lambda c: -abs(c["z"]))

    listen = sorted(exchanges, key=lambda x: (-x["listen_score"], x["order"]))[:3]
    open_questions = [{"exchange_id": x["exchange_id"], "order": x["order"], "analyst": x.get("analyst"), "firm": x.get("firm"),
                       "speaker": x["speaker"], "question": sub["question"], "topics": x.get("topics") or []}
                      for x in exchanges for sub in (x.get("sub_questions") or []) if sub.get("verdict") == "deflected"][:6]
    guidance, takeaways, guidance_source = _guidance(review)
    voice_sources = {a["sources"]["voice"] for a in answers}
    market = review.get("market") or {"available": False}
    stock_source = "sample" if review.get("origin") == "sample" else ("real" if market.get("available") else "none")

    return {
        "schema": "trader-brief-v1",
        "ticker": ticker,
        "company": {"ticker": ticker, "name": review["company"] if analyzed else (listed or {}).get("name") or review["company"],
                    "sector": (listed or {}).get("sector"), "industry": (listed or {}).get("industry"),
                    "in_sp500": bool(listed)},
        "analyzed": analyzed,
        "calls": [_counts(r) for r in calls] if analyzed else [_counts(review)],
        "call": {"call_id": review["call_id"], "fiscal_quarter": review["fiscal_quarter"], "call_date": review.get("call_date"),
                 "period_label": review.get("period_label"), "origin": review.get("origin"),
                 "source_url": review.get("source_url")},
        "data": {"qa": "sample" if not analyzed else "real",
                 "words": "sample" if not analyzed else "real",
                 "voice": voice_sources.pop() if len(voice_sources) == 1 else "mixed",
                 "financials": "real" if financials["available"] else "none",
                 "stock": stock_source, "guidance": guidance_source},
        "summary": review["summary"],
        "history": history_counts,
        "executives": review.get("executives") or [],
        "warnings": review.get("warnings") or [],
        "scorer": {"methods": (review.get("provenance") or {}).get("scorer_methods") or {},
                   "model": (review.get("provenance") or {}).get("model")},
        "exchanges": exchanges,
        "listen_first": [{"exchange_id": x["exchange_id"], "order": x["order"], "score": x["listen_score"]} for x in listen],
        "top_changes": top[:6],
        "open_questions": open_questions,
        "guidance": guidance,
        "takeaways": takeaways,
        "executive_cards": _executive_cards(review, answers, histories),
        "financials": financials,
        "market": market,
        "measures": [{"id": m.id, "name": m.name, "group": m.group, "help": m.help, "origin": m.origin}
                     for m in ANSWER_MEASURES + (DEFLECTION,)],
    }


def search(query: str, limit: int = 12, review_dir: Path = REVIEW_DIR) -> list[dict]:
    q = query.strip().upper()
    analyzed = analyzed_tickers(review_dir)
    rows = {c["ticker"].upper(): {"ticker": c["ticker"].upper(), "name": c["name"], "sector": c.get("sector"),
                                  "analyzed": False, "calls": 0} for c in snap.companies()}
    for ticker, info in analyzed.items():
        row = rows.setdefault(ticker, {"ticker": ticker, "name": info["company"], "sector": None, "analyzed": False, "calls": 0})
        row.update({"analyzed": True, "calls": info["calls"]})
    hits = [r for r in rows.values() if not q or r["ticker"].startswith(q) or q in r["name"].upper()]
    hits.sort(key=lambda r: (r["ticker"] != q, not r["analyzed"], not r["ticker"].startswith(q), r["ticker"]))
    return hits[:limit]


WORD_IDS = [m.id for m in WORDS]
