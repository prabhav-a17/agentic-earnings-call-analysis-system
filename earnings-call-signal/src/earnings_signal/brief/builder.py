"""Assemble the trader brief for one company and call.

Every number on the page is real. A company's calls come from its saved CallReview files: the
FactSet transcript library, uploaded transcripts, and calls found and transcribed by the sourcing
agents (``brief.analyze``). Voice measures appear only where a call's recording was measured
(``data/processed/brief_voice``). A company with no analyzed call yet gets its SEC figures and an
"analyze" status instead of a call. SEC figures come from the bundled S&P 500 snapshot or live from
SEC EDGAR, and the stock's move from saved market data or daily closing prices.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

from earnings_signal.brief import jobs
from earnings_signal.brief import labels as speaker_labels
from earnings_signal.brief import snapshot as snap
from earnings_signal.brief.catalog import ANSWER_MEASURES, BY_ID, DEFLECTION, VOICE, WORDS, display, meaning
from earnings_signal.brief.measures import History, answer_text, compare, rank, real_voice, template_note, word_values
from earnings_signal.brief.speakers import MANAGEMENT
from earnings_signal.review.deviation import call_stats, compare_with_history, largest_change
from earnings_signal.review.library import REVIEW_DIR
from earnings_signal.review.schema import Exchange

TICKER = re.compile(r"^[A-Za-z][A-Za-z.]{0,9}$")
VERDICT_WEIGHT = {"deflected": 2.0, "partial": 1.0, "answered": 0.0}
VOICE_IDS = [m.id for m in VOICE]


# ---------- loading saved reviews ----------

def _review_files(review_dir: Path) -> list[tuple[Path, str]]:
    files = []
    for folder, origin in ((review_dir, "library"), (review_dir / "uploads", "upload"), (review_dir / "sourced", "sourced")):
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
    """Every saved review. A call found by the sourcing agents is dropped when the transcript library
    already has the same company and quarter (the published transcript is the better source)."""
    reviews = []
    for path, origin in _review_files(review_dir):
        data = _read(str(path), path.stat().st_mtime)
        if data:
            reviews.append({**data, "origin": data.get("origin") or origin})
    library = {(r["ticker"].upper(), r["fiscal_quarter"]) for r in reviews if r["origin"] == "library"}
    return [r for r in reviews if r["origin"] != "sourced" or (r["ticker"].upper(), r["fiscal_quarter"]) not in library]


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

def _voice_is_theirs(review: dict, exchange: dict, exported: dict, speaker: str) -> bool:
    """Was the measured stretch of a podcast-sourced call spoken by ``speaker`` (after any labels)?
    Voice of unnamed answers is not compared with anything: they may be different people."""
    if review.get("origin") != "sourced":
        return True
    if speaker == MANAGEMENT:
        return False
    if exported.get("text"):
        return any(t.get("speaker") == speaker and t.get("text", "").startswith(exported["text"])
                   for t in exchange.get("answer_turns") or [])
    return exported.get("speaker") == speaker


def _measure(ticker: str, review: dict, exchange: dict, voice_export: dict | None) -> tuple[str, dict, dict, str | None, dict | None]:
    """(speaker, values, sources per group, audio url, exported voice history) for one exchange.

    Word measures come from the answer text. Voice measures exist only when the call's recording was
    measured; otherwise they are left out (source "none"). Podcast-sourced calls store no voice
    history: it is built here from the same person's earlier named answers."""
    speaker, text = answer_text(exchange)
    words = word_values(exchange.get("question", ""), text)
    exported = (voice_export or {}).get(exchange["exchange_id"]) or {}
    if exported.get("metrics") and _voice_is_theirs(review, exchange, exported, speaker):
        voice = {measure_id: exported["metrics"].get(measure_id) for measure_id in VOICE_IDS}
        history = exported.get("history") if review.get("origin") != "sourced" else None
        return speaker, {**voice, **words}, {"voice": "real", "words": "real"}, exported.get("audio_url"), history
    return (speaker, {**{measure_id: None for measure_id in VOICE_IDS}, **words}, {"voice": "none", "words": "real"},
            exported.get("audio_url"), None)


def _histories(ticker: str, earlier: list[dict]) -> dict[tuple[str, str, str], History]:
    """History per (speaker, group, source) from earlier calls. Only answers whose speaker is known
    (named in the transcript or the call, or labeled on the page) count toward a person's usual; a
    best guess does not."""
    histories: dict[tuple[str, str, str], History] = {}
    for review in earlier:
        export = real_voice(review["call_id"])
        for exchange in review["exchanges"]:
            speaker, values, sources, _, _ = _measure(ticker, review, speaker_labels.confirmed_only(exchange), export)
            for measure in ANSWER_MEASURES:
                key = (speaker, measure.group, sources[measure.group])
                histories.setdefault(key, History()).add(measure.id, values.get(measure.id), review["call_id"])
    return histories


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


def _period(review: dict, periods: list[dict]) -> dict:
    """The fiscal quarter a call reported and the months it spans, from the company's SEC filings.

    A transcript or podcast title can name the quarter loosely (calendar instead of fiscal year), so
    the company's 10-Q / 10-K filings decide the label when they are known (``sec.period_for_call``)."""
    from earnings_signal.brief import sec

    found = sec.period_for_call(periods, review.get("call_date"))
    stated = review["fiscal_quarter"]
    if found:
        source = ("the quarter after the last SEC filing; its own isn't filed yet" if found.get("inferred")
                  else f"SEC {found['form']}")
        return {"fiscal_quarter": found["fiscal_quarter"], "label": found["label"], "months": found["months"],
                "end": found["end"], "source": source, "stated": stated,
                "corrected": found["fiscal_quarter"] != stated}
    months = review.get("period_label") if re.match(r"^[A-Z][a-z]{2}", review.get("period_label") or "") else None
    match = re.match(r"^FY(\d{4})Q(\d)$", stated or "")
    return {"fiscal_quarter": stated, "label": f"Q{match.group(2)} FY{match.group(1)}" if match else stated,
            "months": months.replace("-", "\u2013") if months else None, "end": None, "source": None,
            "stated": stated, "corrected": False}


def _counts(review: dict, periods: list[dict] | None = None) -> dict:
    s = review["summary"]
    period = _period(review, periods or [])
    return {"call_id": review["call_id"], "fiscal_quarter": period["fiscal_quarter"], "call_date": review.get("call_date"),
            "period_label": review.get("period_label"), "origin": review.get("origin"), "questions": s["questions"],
            "answered": s["answered"], "partial": s["partial"], "deflected": s["deflected"], "period": period}


def _guidance(review: dict) -> tuple[list[dict], list[dict], str]:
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
                      "guessed": sum(r.get("status") == "guess" for r in rows),
                      "questions_led": len(own), "dodged": sum(x["verdict"] == "deflected" for x in own),
                      "measures": comparisons})
    cards.sort(key=lambda card: -card["answers"])
    return cards


def _market(review: dict) -> dict:
    """The stock's move around the call.

    WRDS CRSP data saved with the review (computed from the call's own start time) is kept. Anything
    else is measured from daily closing prices, starting from the last close before the earnings
    release went out (its SEC filing time) when that is known."""
    market = review.get("market") or {}
    if market.get("available") and str(market.get("source") or "").startswith("WRDS"):
        return market
    from earnings_signal.brief import prices, sec

    try:
        released = sec.release_time(review["ticker"], review.get("call_date"))
        found = prices.reaction(review["ticker"], review.get("call_date"), released=released)
    except Exception:  # noqa: BLE001 - no prices is shown as "not available"
        found = {"available": False}
    return found if found.get("available") or not market.get("available") else market


def pending_brief(ticker: str) -> dict:
    """A company with no analyzed call yet: who it is, its SEC figures and the analysis status."""
    listed = snap.company(ticker)
    financials = snap.financials(ticker)
    name = (listed or {}).get("name")
    if not name:
        from earnings_signal.brief import sec

        name = (sec.lookup(ticker) or {}).get("name")
        if not name and not financials["available"] and sec.ticker_table() is not None:
            raise LookupError(ticker)  # the SEC's list was checked and has no such ticker
    return {
        "schema": "trader-brief-v1", "ticker": ticker, "analyzed": False,
        "company": {"ticker": ticker, "name": name or ticker, "sector": (listed or {}).get("sector"),
                    "industry": (listed or {}).get("industry"), "in_sp500": bool(listed)},
        "analysis": jobs.status(ticker), "requirements": jobs.requirements(),
        "financials": financials, "calls": [], "call": None,
        "data": {"qa": "none", "words": "none", "voice": "none",
                 "financials": "real" if financials["available"] else "none", "stock": "none", "guidance": "none"},
    }


def _people(calls: list[dict]) -> dict[str, dict]:
    """Everyone who answered on any of the company's calls, newest title first, for naming speakers."""
    people: dict[str, dict] = {}
    for review in sorted(calls, key=lambda r: r["call_date"], reverse=True):
        for person in review.get("executives") or []:
            name = person.get("name")
            if not name or name == MANAGEMENT:
                continue
            row = people.setdefault(name, {"title": person.get("title"), "role": person.get("role"), "calls": 0})
            row["calls"] += 1
            row["title"] = row["title"] or person.get("title")
            row["role"] = row["role"] or person.get("role")
    return people


def _restated(review: dict, earlier: list[dict]) -> dict:
    """Recompute each person's dodge rate against their earlier calls after labels and best guesses:
    the earlier calls count only answers whose speaker is known."""
    def stats(r: dict, confirmed: bool):
        exchanges = [Exchange.model_validate(speaker_labels.confirmed_only(x) if confirmed else x) for x in r["exchanges"]]
        return call_stats(r["call_id"], r.get("fiscal_quarter") or "", r["call_date"], exchanges)

    try:
        rows = compare_with_history(stats(review, False), [stats(r, True) for r in earlier])
    except Exception:  # noqa: BLE001 - keep the saved figures if a review doesn't fit the schema
        return review
    metrics = [row.model_dump() for row in rows if row.executive != MANAGEMENT]
    top = largest_change([row for row in rows if row.executive != MANAGEMENT])
    summary = {**review["summary"], "largest_change": top.model_dump() if top else None}
    return {**review, "exec_metrics": metrics, "summary": summary}


def build_brief(ticker: str, call_id: str | None = None, review_dir: Path = REVIEW_DIR) -> dict:
    ticker = ticker.upper()
    if not TICKER.match(ticker):
        raise LookupError(ticker)
    calls = _calls_for(load_reviews(review_dir), ticker)
    if not calls:
        if call_id:
            raise LookupError(call_id)
        return pending_brief(ticker)
    people = _people(calls)
    labels = speaker_labels.load(ticker)
    calls = [speaker_labels.apply(r, labels, people) for r in calls]
    listed = snap.company(ticker)
    review = next((r for r in calls if r["call_id"] == call_id), None) if call_id else calls[-1]
    if review is None:
        raise LookupError(call_id)
    financials = snap.financials(ticker, before=review.get("call_date"))
    from earnings_signal.brief import sec

    raw_facts, _ = sec.company_facts(ticker)
    periods = sec.reported_periods(raw_facts) if raw_facts else []
    earlier = [r for r in calls if r["call_date"] < review["call_date"]]
    history_counts = [_counts(r, periods) for r in earlier]
    if review.get("origin") == "sourced" or labels:
        review = _restated(review, earlier)

    histories = _histories(ticker, earlier)
    export = real_voice(review["call_id"])
    answers, exchanges = [], []
    for exchange in review["exchanges"]:
        speaker, values, sources, audio_url, voice_history = _measure(ticker, review, exchange, export)
        measures = _comparisons(values, sources, speaker, histories, voice_history)
        status, note = speaker_labels.status(exchange.get("answer_turns") or [], speaker)
        answers.append({"speaker": speaker, "values": values, "sources": sources, "voice_history": voice_history,
                        "status": status})
        voice_z = max((abs(c["z"]) for c in measures if c["group"] == "voice" and c["z"] is not None
                       and BY_ID[c["metric"]].headline), default=0.0)
        exchanges.append({**exchange, "speaker": speaker, "speaker_status": status, "speaker_note": note,
                          "audio_url": audio_url, "measures": measures,
                          "listen_score": round(VERDICT_WEIGHT.get(exchange["verdict"], 0) + 0.6 * voice_z, 3)})

    top = []
    for x in exchanges:
        for c in x["measures"]:
            if c["z"] is not None and c["flag"] in ("unusual", "notable") and BY_ID[c["metric"]].headline:
                top.append({**c, "exchange_id": x["exchange_id"], "order": x["order"], "speaker": x["speaker"],
                            "speaker_status": x["speaker_status"]})
    top.sort(key=lambda c: -abs(c["z"]))

    listen = sorted(exchanges, key=lambda x: (-x["listen_score"], x["order"]))[:3]
    open_questions = [{"exchange_id": x["exchange_id"], "order": x["order"], "analyst": x.get("analyst"), "firm": x.get("firm"),
                       "speaker": x["speaker"], "speaker_status": x["speaker_status"], "question": sub["question"],
                       "topics": x.get("topics") or []}
                      for x in exchanges for sub in (x.get("sub_questions") or []) if sub.get("verdict") == "deflected"][:6]
    guidance, takeaways, guidance_source = _guidance(review)
    voice_sources = {a["sources"]["voice"] for a in answers}
    market = _market(review)

    return {
        "schema": "trader-brief-v1",
        "ticker": ticker,
        "company": {"ticker": ticker, "name": review["company"], "sector": (listed or {}).get("sector"),
                    "industry": (listed or {}).get("industry"), "in_sp500": bool(listed)},
        "analyzed": True,
        "analysis": jobs.status(ticker),
        "calls": [_counts(r, periods) for r in calls],
        "call": {"call_id": review["call_id"], "fiscal_quarter": _period(review, periods)["fiscal_quarter"],
                 "call_date": review.get("call_date"), "period": _period(review, periods),
                 "period_label": review.get("period_label"), "origin": review.get("origin"),
                 "source_url": review.get("source_url"),
                 "transcript": (review.get("provenance") or {}).get("transcript_format")},
        "data": {"qa": "real", "words": "real",
                 "voice": voice_sources.pop() if len(voice_sources) == 1 else "mixed",
                 "financials": "real" if financials["available"] else "none",
                 "stock": "real" if market.get("available") else "none", "guidance": guidance_source},
        "summary": review["summary"],
        "history": history_counts,
        "executives": review.get("executives") or [],
        "people": sorted(({"name": n, **p} for n, p in people.items()), key=lambda p: (-p["calls"], p["name"])),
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
