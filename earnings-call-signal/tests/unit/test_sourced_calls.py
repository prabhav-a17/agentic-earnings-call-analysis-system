"""Podcast-sourced calls: turn cutting, names, voice naming, prices, SEC figures and the analyze flow.

The transcript rows below are written in the shape Whisper and the Q&A labeling agent produce
(rows that ignore speaker changes, dropped question marks, misheard names); the recordings are
synthetic tones, so the tests run anywhere without audio files or network access.
"""

import json
import math
from pathlib import Path
import struct
import wave

from fastapi.testclient import TestClient

from earnings_signal.api import brief_routes
from earnings_signal.api.review_app import app
from earnings_signal.brief import analyze, builder, jobs, measures, prices, sec
from earnings_signal.brief.people import Roster, chapter_analyst, normalize_firm
from earnings_signal.brief.sourced import handoff_name, parsed_transcript, qa_spans, sentences
from earnings_signal.brief.speakers import MANAGEMENT, call_samples, name_executives, semitones, voice_check, withdraw_voice_names
from earnings_signal.review.pairing import pair_exchanges

LABEL = {
    "participants": [
        {"name": "Dana Whitfield", "title": "Chief Executive Officer", "role": "executive"},
        {"name": "Priya Raman", "title": "Chief Financial Officer", "role": "executive"},
        {"name": "Tom Hale", "title": "VP Investor Relations", "role": "investor_relations"},
        {"name": "Stacy Rasgon", "title": "Analyst, Bernstein Research", "role": "analyst"},
    ],
    "chapters": [{"seconds": 14, "title": "Dana Whitfield, Chief Executive Officer"},
                 {"seconds": 100, "title": "Q&A: Joseph Moore (Morgan Stanley)"}],
}


def _rows():
    """Q&A rows from t=100 s: two exchanges, a hand-off inside the first answer, the operator's close."""
    rows = [
        ("operator", "Your first question comes from Joseph Moore with Morgan Stanley. Your line is open.", 100, 106),
        ("analyst", "Great, thank you. Can you talk about demand next year and how supply keeps up?", 106, 112),
        ("analyst", "And is the 70 percent target still right? Yes. Thank you, Joe, for the question.", 112, 118),
        ("executive", "Demand remains strong across every region and we expect supply to improve through the year.", 118, 140),
        ("executive", "We are comfortable with the target. Priya, anything to add on margins?", 140, 160),
        ("executive", "Gross margin should be about 72 percent next quarter on better mix and lower costs.", 160, 220),
        ("mixed", "Your next question comes from Stacey Raskand with Bernstein Research. Your line is open.", 220, 226),
        ("mixed", "Hi guys, thanks for taking my question. I wanted to ask about capital returns and buybacks this year", 226, 236),
        ("mixed", "and whether the pace changes. Thank you. We look at capital returns very carefully every quarter.", 236, 250),
        ("mixed", "We will keep buying back shares while investing in the roadmap and our partners.", 250, 270),
        ("operator", "There are no further questions at this time. I will now turn the call back over to Dana.", 270, 276),
    ]
    return [{"index": i, "role": role, "text": text, "start_time": float(a), "end_time": float(b), "speaker": None}
            for i, (role, text, a, b) in enumerate(rows)]


def _prepared():
    return [{"text": "Thanks, operator. With me today are Dana Whitfield and Priya Raman.", "start_time": 0.0, "end_time": 10.0},
            {"text": "I will now turn the call over to Dana.", "start_time": 10.0, "end_time": 14.0},
            {"text": "Thank you, Tom. We had a strong quarter with record revenue.", "start_time": 14.0, "end_time": 30.0},
            {"text": "Our results reflect demand across every region.", "start_time": 30.0, "end_time": 95.0}]


def _tone_wav(path: Path, pieces: list[tuple[float, float, float]], rate: int = 16000) -> Path:
    """A mono 16-bit recording: (start, end, pitch Hz) voiced stretches with harmonics; silence elsewhere."""
    total = max(end for _, end, _ in pieces) + 1.0
    samples = [0.0] * int(total * rate)
    for start, end, f0 in pieces:
        for n in range(int(start * rate), int(end * rate)):
            t = n / rate
            envelope = 0.6 + 0.4 * math.sin(2 * math.pi * 3 * t) ** 2  # syllable-like loudness changes
            samples[n] = 0.25 * envelope * sum(math.sin(2 * math.pi * f0 * k * t) / k for k in (1, 2, 3))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples))
    return path


def test_sentences_keep_whisper_text_and_interpolate_times():
    found = sentences(_rows()[:3])
    assert found[0].text == "Your first question comes from Joseph Moore with Morgan Stanley." and found[0].label == "operator"
    assert all(a.end <= b.start + 0.5 for a, b in zip(found, found[1:]))
    assert any(s.text == "Yes." and 112 <= s.start <= 118 for s in found)


def test_qa_turns_names_and_pairs():
    roster = Roster.from_labels([LABEL])
    spans = qa_spans(_rows(), roster, LABEL["chapters"])
    kinds = [(s.kind, s.analyst) for s in spans]
    assert kinds[0] == ("operator", None) and kinds[1] == ("analyst", "Joseph Moore")
    first_answer = spans[2]
    assert first_answer.kind == "executive" and first_answer.text.startswith("Yes. Thank you, Joe, for the question.")
    assert first_answer.text.endswith("Priya, anything to add on margins?")
    assert spans[3].kind == "executive" and spans[3].handoff == "Priya"
    second_q = next(s for s in spans if s.kind == "analyst" and s.analyst != "Joseph Moore")
    assert second_q.analyst == "Stacy Rasgon" and second_q.firm == "Bernstein Research"  # heard as "Stacey Raskand"
    assert second_q.text.endswith("Thank you.")  # no question mark: the analyst's closing thanks ends the question
    assert spans[-1].kind == "operator" and "no further questions" in spans[-1].text
    for span in spans:
        if span.kind == "executive":
            span.speaker = roster.executive(span.handoff) or MANAGEMENT
    raws = pair_exchanges(parsed_transcript("acme-fy2026q3-20260801", spans), {
        "Joseph Moore": {"role": "analyst", "firm": "Morgan Stanley"}, "Stacy Rasgon": {"role": "analyst", "firm": "Bernstein Research"}})
    assert [(r.analyst, r.firm) for r in raws] == [("Joseph Moore", "Morgan Stanley"), ("Stacy Rasgon", "Bernstein Research")]
    assert raws[0].executives == [MANAGEMENT, "Priya Raman"]


def test_roster_matches_only_close_unambiguous_names():
    roster = Roster.from_labels([LABEL])
    assert roster.executive("Pria") == "Priya Raman" and roster.executive("Jensen") is None
    assert roster.analyst("Stacey Raskand", "Bernstein") == ("Stacy Rasgon", "Bernstein Research")
    assert roster.analyst("Atis Malik", "City") == ("Atis Malik", "Citi")  # not in the roster: kept as heard
    assert roster.analyst(None, "Bernstein Research") == ("Stacy Rasgon", "Bernstein Research")
    assert normalize_firm("Cancer Fitzgerald") == "Cantor Fitzgerald" and normalize_firm("Acme Capital") == "Acme Capital"
    assert chapter_analyst(LABEL["chapters"], 104) == ("Joseph Moore", "Morgan Stanley") and chapter_analyst(LABEL["chapters"], 400) is None
    assert "Tom Hale" in roster.relations
    assert handoff_name("I'll turn it over to Colette.") == "Colette" and handoff_name("Thank you for the question.") is None


def test_voice_pitch_names_answers_only_when_clear(tmp_path):
    # Dana (low voice) reads the prepared remarks; Priya (high voice) is named by a hand-off in the Q&A.
    audio = _tone_wav(tmp_path / "call.wav", [(14, 95, 115.0), (118, 160, 118.0), (160, 220, 215.0), (236, 270, 120.0)])
    roster = Roster.from_labels([LABEL])
    spans = qa_spans(_rows(), roster, LABEL["chapters"])
    samples = call_samples(spans, _prepared(), audio, roster, [])
    assert set(samples) == {"Dana Whitfield", "Priya Raman"}
    assert semitones(sorted(samples["Dana Whitfield"])[0], 115.0) < 0.5
    report = name_executives(spans, audio, roster, samples, ["Dana Whitfield", "Priya Raman"])
    answers = [s for s in spans if s.kind == "executive"]
    assert [s.speaker for s in answers] == ["Dana Whitfield", "Priya Raman", "Dana Whitfield"]
    assert report["by_method"]["hand-off"] == 1 and report["by_method"]["voice"] == 2
    # A third listed executive with no voice samples: voice alone may not name anyone.
    spans = qa_spans(_rows(), roster, LABEL["chapters"])
    call_samples(spans, _prepared(), audio, roster, [])
    name_executives(spans, audio, roster, samples, ["Dana Whitfield", "Priya Raman", "Sam Ortiz"])
    assert [s.speaker for s in spans if s.kind == "executive"] == [MANAGEMENT, "Priya Raman", MANAGEMENT]


def test_prices_window_brackets_the_call_and_compares_with_the_market(tmp_path):
    stock = [("2026-07-30", 100.0), ("2026-07-31", 102.0), ("2026-08-03", 110.0)]
    market = [("2026-07-30", 500.0), ("2026-07-31", 505.0), ("2026-08-03", 510.0)]
    fetchers = (("test closes", lambda ticker: market if ticker == "SPY" else stock),)
    move = prices.reaction("acme", "2026-08-01", fetchers=fetchers, cache_dir=tmp_path)
    assert move["available"] and move["anchor_close_date"] == "2026-07-31" and move["reaction_end_date"] == "2026-08-03"
    assert abs(move["reaction_return"] - (110 / 102 - 1)) < 1e-9 and abs(move["benchmark_return"] - (510 / 505 - 1)) < 1e-9
    assert move["source"] == "test closes" and "exact call time is not known" in move["note"]
    later = prices.reaction("acme", "2026-08-05", fetchers=fetchers, cache_dir=tmp_path)
    assert later["available"] is False and "not in the price data yet" in later["note"]
    dead = prices.reaction("none", "2026-08-01", fetchers=(("down", lambda t: (_ for _ in ()).throw(OSError())),), cache_dir=tmp_path)
    assert dead["available"] is False


def test_sec_companyfacts_become_quarterly_rows():
    facts = {"cik": 320193, "facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            {"start": "2026-03-29", "end": "2026-06-27", "val": 100, "form": "10-Q", "filed": "2026-08-01", "accn": "0000320193-26-000001"},
            {"start": "2025-09-28", "end": "2026-06-27", "val": 300, "form": "10-Q", "filed": "2026-08-01", "accn": "x"},
            {"start": "2025-12-28", "end": "2026-03-28", "val": 90, "form": "10-Q", "filed": "2026-05-01", "accn": "y"}]}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": [
            {"start": "2026-03-29", "end": "2026-06-27", "val": 1.5, "form": "10-Q", "filed": "2026-08-01", "accn": "z"}]}}}}}
    rows = sec.quarterly_facts(facts)
    revenue = sorted((r for r in rows if r["metric"] == "Revenue"), key=lambda r: r["end"])
    assert [r["value"] for r in revenue] == [90, 100]  # the nine-month figure is left out
    assert revenue[-1]["filing"].endswith("000032019326000001/0000320193-26-000001-index.htm")
    assert next(r for r in rows if r["metric"] == "Diluted EPS")["unit"] == "USD-per-shares"


def test_analyze_endpoint_reports_missing_tools_and_status(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(jobs, "requirements", lambda judge_model=None: {"ready": False, "missing": ["Whisper is not installed: pip install"]})
    client = TestClient(app)
    reply = client.post("/api/brief/acme/analyze").json()
    assert reply["state"] == "blocked" and "Whisper" in reply["error"]
    assert client.get("/api/brief/acme/analyze").json()["state"] == "none"
    assert client.post("/api/brief/bad!/analyze").status_code == 404
    (tmp_path / "ACME.json").write_text(json.dumps({"ticker": "ACME", "state": "running", "steps": []}))
    assert client.get("/api/brief/ACME/analyze").json()["state"] == "failed"  # no thread: the app was restarted


def test_build_company_end_to_end(tmp_path, monkeypatch):
    """Labeled podcast calls on disk -> scored reviews, executive names, voice measures and the brief."""
    processed, out, voice = tmp_path / "processed", tmp_path / "review", tmp_path / "voice"
    processed.mkdir()
    for n, day in enumerate(("20260201", "20260501", "20260801"), start=1):
        call_id = f"acme-fy2026q{n}-{day}"
        whisper = processed / f"{call_id}_abc_whisper_full.json"
        whisper.write_text(json.dumps({"segments": _prepared() + _rows()}))
        audio = _tone_wav(processed / f"{call_id}_abc_16000hz_mono.wav",
                          [(14, 95, 115.0), (118, 160, 118.0), (160, 220, 215.0), (236, 270, 120.0)])
        label = {**LABEL, "status": "completed", "call_id": call_id, "company": "Acme Devices", "ticker": "ACME",
                 "qa_start": {"segment_index": len(_prepared()), "time": 100.0},
                 "segments": _rows(), "transcript_path": f"/elsewhere/{whisper.name}", "audio_path": str(audio)}
        (processed / f"{call_id}_qa_labels_v1.json").write_text(json.dumps(label))
    summary = analyze.build_company("ACME", None, processed, out, voice, prices=False)
    assert summary["calls"] == 3 and set(summary["exchanges"].values()) == {2}
    assert set(summary["named_answers"].values()) == {"3/3"} and set(summary["voice_answers"].values()) == {2}
    review = json.loads((out / "sourced" / "acme-fy2026q3-20260801.json").read_text())
    assert review["origin"] == "sourced" and review["fiscal_quarter"] == "FY2026Q3" and review["call_date"] == "2026-08-01"
    assert {e["name"] for e in review["executives"]} == {"Dana Whitfield", "Priya Raman"}
    export = json.loads((voice / "acme-fy2026q3-20260801.json").read_text())["exchanges"]
    first = next(iter(export.values()))
    assert first["speaker"] == "Dana Whitfield" and first["metrics"]["pitch_mean"] > 0
    assert len(first["history"]["pitch_mean"]["values"]) == 4  # two answers on each of the two earlier calls

    monkeypatch.setattr(measures, "VOICE_DIR", voice)
    monkeypatch.setattr(prices, "_get", lambda url, timeout=8.0: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(prices, "CACHE_DIR", tmp_path / "prices")
    monkeypatch.setattr(sec, "_get_json", lambda url, timeout=10.0: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(sec, "CACHE_DIR", tmp_path / "sec")
    brief = builder.build_brief("ACME", review_dir=out)
    assert brief["call"]["origin"] == "sourced" and brief["data"]["voice"] == "real" and len(brief["calls"]) == 3
    assert brief["exchanges"][0]["audio_url"].startswith("/api/brief/audio/acme-fy2026q3-20260801/")
    monkeypatch.setattr(brief_routes, "build_brief", lambda t, c=None: builder.build_brief(t, c, review_dir=out))
    assert TestClient(app).get("/api/brief/ACME").json()["call"]["origin"] == "sourced"

    # The podcast titled the Aug 1 call "Q3 2026"; the 10-K that ended June 30 says it reported Q4 FY2026.
    monkeypatch.setattr(sec, "company_facts", lambda ticker, cache_dir=None: (_companyfacts(), {"cik": 789019}))
    labeled = builder.build_brief("ACME", review_dir=out)
    assert labeled["call"]["fiscal_quarter"] == "FY2026Q4"
    assert labeled["call"]["period"] == {"fiscal_quarter": "FY2026Q4", "label": "Q4 FY2026", "months": "Apr\u2013Jun 2026",
                                         "end": "2026-06-30", "source": "SEC 10-K", "stated": "FY2026Q3", "corrected": True}
    assert [c["period"]["months"] for c in labeled["calls"]] == ["Oct\u2013Dec 2025", "Jan\u2013Mar 2026", "Apr\u2013Jun 2026"]


def _rows_from(lines, start=100.0, step=6.0):
    return [{"index": i, "role": role, "text": text, "start_time": start + i * step, "end_time": start + (i + 1) * step,
             "speaker": None} for i, (role, text) in enumerate(lines)]


def test_executive_opening_beats_a_rhetorical_question_and_host_wrap_up_is_dropped():
    rows = _rows_from([
        ("operator", "The next question comes from the line of Karl Keirstead with UBS. Please proceed."),
        ("analyst", "Okay, thank you. Can you hear me? I'm wondering if you could unpack the guidance for Azure growth"),
        ("analyst", "of 49 to 50 percent, and what the key drivers are given how good that number seems. Thank you."),
        ("analyst", "Thanks, Carl, for the question. Maybe I'll start by talking about efficiency in the fleet."),
        ("executive", "Where is the leverage going to come from? It comes from every layer of the platform working together."),
        ("executive", "I hope that's helpful on the levers, Carl. Yes, it is. Thanks Amy. Thanks, Carl."),
        ("mixed", "Operator, next question please."),
    ])
    spans = qa_spans(rows)
    question = next(s for s in spans if s.kind == "analyst")
    answer = next(s for s in spans if s.kind == "executive")
    assert question.text.endswith("seems. Thank you.") and answer.text.startswith("Thanks, Carl, for the question.")
    assert answer.text.endswith("helpful on the levers, Carl.")
    assert spans[-1].kind == "operator" and "next question" in spans[-1].text
    assert question.analyst == "Karl Keirstead" and question.firm == "UBS"


def test_voice_names_are_withdrawn_when_they_disagree_with_whom_analysts_addressed():
    spans = []
    for addressed, voiced in (("Satya Nadella", "Amy Hood"), ("Satya Nadella", "Amy Hood"), ("Amy Hood", "Amy Hood")):
        span = qa_spans(_rows())[2]
        span.addressed_to, span.speaker, span.how = addressed, voiced, "voice"
        spans.append(span)
    check = voice_check(spans)
    assert check == {"checked": 3, "agreed": 1, "trusted": False}
    assert withdraw_voice_names(spans) == 3 and {s.speaker for s in spans} == {MANAGEMENT}
    for span in spans:
        span.speaker, span.how, span.addressed_to = "Amy Hood", "voice", "Amy Hood"
    assert voice_check(spans)["trusted"] is True


def test_whisper_loops_and_closing_remarks_are_not_quoted():
    rows = _rows_from([
        ("operator", "Your first question comes from Adam Wood with Morgan Stanley. Please proceed."),
        ("analyst", "Thank you. Thank you. Thank you. Thank you. What drives returns over the next few years, utilization or pricing?"),
        ("executive", "Thanks for the question, Adam. It will come from every layer of the stack working together over time."),
        ("executive", "That wraps up the Q&A portion of today's earnings call. Thank you for joining us today. Thank you."),
        ("operator", "This concludes today's conference."),
    ])
    spans = qa_spans(rows)
    question = next(s for s in spans if s.kind == "analyst")
    answer = next(s for s in spans if s.kind == "executive")
    assert question.text.count("Thank you.") == 1
    assert answer.text.endswith("working together over time.")


def test_rebuild_takes_speakers_from_this_run_not_the_verdict_cache(tmp_path):
    processed, out, voice = tmp_path / "processed", tmp_path / "review", tmp_path / "voice"
    processed.mkdir()
    call_id = "acme-fy2026q3-20260801"
    (processed / f"{call_id}_abc_whisper_full.json").write_text(json.dumps({"segments": _prepared() + _rows()}))
    label = {**LABEL, "status": "completed", "call_id": call_id, "company": "Acme Devices", "ticker": "ACME",
             "qa_start": {"segment_index": len(_prepared()), "time": 100.0}, "segments": _rows(),
             "transcript_path": f"{call_id}_abc_whisper_full.json", "audio_path": None}
    (processed / f"{call_id}_qa_labels_v1.json").write_text(json.dumps(label))
    analyze.build_company("ACME", None, processed, out, voice, prices=False)
    cache = next((out / "sourced" / "cache").glob("*.jsonl"))
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    for row in rows:  # pretend an earlier run named every answer differently
        row["primary_executive"] = "Someone Else"
        for turn in row["answer_turns"]:
            turn["speaker"] = "Someone Else"
    cache.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    analyze.build_company("ACME", None, processed, out, voice, prices=False)
    review = json.loads((out / "sourced" / f"{call_id}.json").read_text())
    assert all("Someone Else" not in (x["executives"] + [x["primary_executive"]]) for x in review["exchanges"])


def _companyfacts():
    """A Microsoft-like fiscal year (ends June 30): the 10-K reports only the full year, not Q4."""
    def row(start, end, val, fy, fp, form, accn, filed):
        return {"start": start, "end": end, "val": val, "fy": fy, "fp": fp, "form": form, "accn": accn, "filed": filed}
    revenue = [
        row("2024-07-01", "2024-09-30", 65, 2025, "Q1", "10-Q", "a1", "2024-10-30"),
        row("2025-07-01", "2025-09-30", 77, 2026, "Q1", "10-Q", "b1", "2025-10-29"),
        row("2024-07-01", "2024-09-30", 65, 2026, "Q1", "10-Q", "b1", "2025-10-29"),
        row("2025-10-01", "2025-12-31", 81, 2026, "Q2", "10-Q", "b2", "2026-01-28"),
        row("2026-01-01", "2026-03-31", 82, 2026, "Q3", "10-Q", "b3", "2026-04-29"),
        row("2025-07-01", "2026-03-31", 240, 2026, "Q3", "10-Q", "b3", "2026-04-29"),
        row("2025-07-01", "2026-06-30", 330, 2026, "FY", "10-K", "b4", "2026-07-29"),
        row("2026-07-01", "2026-09-30", 92, 2027, "Q1", "10-Q", "c1", "2026-10-28"),
        row("2025-07-01", "2025-09-30", 77, 2027, "Q1", "10-Q", "c1", "2026-10-28"),
    ]
    old_tag = [row("2009-07-01", "2009-09-30", 12, 2010, "Q1", "10-Q", "z1", "2009-10-23")]
    return {"cik": 789019, "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": old_tag}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": revenue}}}}}


def test_sec_periods_label_each_call_with_its_fiscal_quarter_and_months():
    data = _companyfacts()
    periods = sec.reported_periods(data)
    assert [(p["end"], p["fy"], p["fp"]) for p in periods][-3:] == [("2026-03-31", 2026, "Q3"), ("2026-06-30", 2026, "FY"), ("2026-09-30", 2027, "Q1")]
    october = sec.period_for_call(periods, "2026-10-28")
    assert october["label"] == "Q1 FY2027" and october["months"] == "Jul–Sep 2026" and october["form"] == "10-Q"
    july = sec.period_for_call(periods, "2026-07-29")
    assert july["label"] == "Q4 FY2026" and july["months"] == "Apr–Jun 2026"
    assert sec.period_for_call(periods, "2027-06-01") is None
    assert sec.quarter_months("2026-10-26") == "Aug–Oct 2026" and sec.quarter_months("2026-02-01") == "Nov 2025–Jan 2026"


def test_sec_quarters_pool_renamed_tags_and_derive_the_fourth_quarter():
    rows = [r for r in sec.quarterly_facts(_companyfacts()) if r["metric"] == "Revenue"]
    by_end = {r["end"]: r for r in rows}
    assert by_end["2009-09-30"]["value"] == 12 and by_end["2026-09-30"]["value"] == 92
    assert by_end["2026-06-30"]["value"] == 330 - 240 and by_end["2026-06-30"]["derived"] is True
    assert by_end["2026-06-30"]["start"] == "2026-04-01"


def test_financials_compare_with_the_adjacent_quarter_and_a_year_earlier(monkeypatch):
    from earnings_signal.brief import snapshot

    monkeypatch.setattr(sec, "facts", lambda ticker, cache_dir=None: (sec.quarterly_facts(_companyfacts()), {"cik": 789019}))
    monkeypatch.setattr(snapshot, "company", lambda ticker: None)
    latest = snapshot.financials("ACME")
    revenue = latest["headline"][0]
    assert latest["latest_period_end"] == "2026-09-30" and revenue["value"] == 92
    assert revenue["prior_end"] == "2026-06-30" and abs(revenue["change"] - (92 / 90 - 1)) < 1e-9
    assert revenue["year_ago_end"] == "2025-09-30" and abs(revenue["change_yoy"] - (92 / 77 - 1)) < 1e-9
    july = snapshot.financials("ACME", before="2026-07-29")
    assert july["latest_period_end"] == "2026-06-30" and july["headline"][0]["derived"] and july["stale"] is False
    late = snapshot.financials("ACME", before="2027-01-28")
    assert late["stale"] is True  # the Dec 2026 quarter isn't in the data
    # A missing quarter gives no comparison rather than an older one.
    gap = [f for f in sec.quarterly_facts(_companyfacts()) if f["end"] != "2026-06-30"]
    assert snapshot.comparable(next(f for f in gap if f["end"] == "2026-09-30"), gap) is None


def test_stock_window_starts_at_the_last_close_before_the_earnings_release(tmp_path):
    from datetime import datetime

    closes = [("2026-07-28", 100.0), ("2026-07-29", 99.0), ("2026-07-30", 114.0), ("2026-07-31", 115.0)]
    fetchers = (("test closes", lambda ticker: closes),)
    after = prices.reaction("acme", "2026-07-29", fetchers=fetchers, cache_dir=tmp_path, released=datetime(2026, 7, 29, 16, 5))
    assert (after["anchor_close_date"], after["reaction_end_date"]) == ("2026-07-29", "2026-07-30")
    assert abs(after["reaction_return"] - (114 / 99 - 1)) < 1e-9 and "after the close" in after["note"]
    before = prices.reaction("acme", "2026-07-30", fetchers=fetchers, cache_dir=tmp_path, released=datetime(2026, 7, 30, 7, 0))
    assert (before["anchor_close_date"], before["reaction_end_date"]) == ("2026-07-29", "2026-07-30")
    assert "before the open" in before["note"]
    unknown = prices.reaction("acme", "2026-07-29", fetchers=fetchers, cache_dir=tmp_path)
    assert (unknown["anchor_close_date"], unknown["reaction_end_date"]) == ("2026-07-28", "2026-07-30")


def test_release_time_comes_from_the_earnings_8k(tmp_path, monkeypatch):
    table = {"0": {"cik_str": 789019, "ticker": "ACME", "title": "Acme"}}
    submissions = {"filings": {"recent": {
        "form": ["10-Q", "8-K", "8-K", "4"],
        "items": ["", "2.02,9.01", "5.07", ""],
        "acceptanceDateTime": ["2026-10-28T16:30:00.000Z", "2026-10-28T16:04:12.000Z", "2026-10-20T09:00:00.000Z", "2026-10-28T18:00:00.000Z"]}}}

    def fake(url, timeout=10.0):
        return table if "company_tickers" in url else submissions
    monkeypatch.setattr(sec, "_get_json", fake)
    when = sec.release_time("acme", "2026-10-28", cache_dir=tmp_path)
    assert when is not None and (when.hour, when.minute) == (16, 4)
    assert sec.release_time("acme", "2026-10-25", cache_dir=tmp_path) is None
