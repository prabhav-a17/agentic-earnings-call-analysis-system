import json
from pathlib import Path

from fastapi.testclient import TestClient

from earnings_signal.api import brief_routes
from earnings_signal.api.review_app import app
from earnings_signal.brief import builder, measures, notes
from earnings_signal.brief.catalog import ANSWER_MEASURES
from earnings_signal.review.evasiveness import ExchangeScorer
from earnings_signal.review.library import ScoredCall, assemble, pair_call_text, score_paired, write_reports

SAMPLE = (Path(__file__).resolve().parents[1] / "fixtures/factset_style_sample.txt").read_text(encoding="utf-8")


def _library(folder: Path, dates=("2026-02-01", "2026-05-01", "2026-08-01")) -> list[str]:
    calls = []
    for i, day in enumerate(dates, start=1):
        meta = {"call_id": f"acme-q{i}", "company": "Acme Devices", "ticker": "ACME", "fiscal_quarter": f"FY2026Q{i}",
                "call_date": day, "period_label": None, "source_url": None}
        paired = pair_call_text(meta, SAMPLE, "application/pdf")
        exchanges = score_paired(paired, ExchangeScorer(None, "Acme Devices", "ACME"), folder / "cache")
        calls.append(ScoredCall(meta, exchanges, paired.participants, paired.transcript_format))
    write_reports(assemble(calls, None), folder)
    return [c.meta["call_id"] for c in calls]


def _offline(monkeypatch, tmp_path):
    """No network in tests: SEC EDGAR and price sources are unreachable."""
    from earnings_signal.brief import prices, sec

    monkeypatch.setattr(sec, "_get_json", lambda url, timeout=10.0: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(sec, "CACHE_DIR", tmp_path / "sec")
    monkeypatch.setattr(prices, "_get", lambda url, timeout=8.0: (_ for _ in ()).throw(OSError("offline")))
    monkeypatch.setattr(prices, "CACHE_DIR", tmp_path / "prices")


def test_unanalyzed_company_shows_only_real_facts_and_the_analyze_status(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    brief = builder.build_brief("zzzz", review_dir=tmp_path)
    assert brief["analyzed"] is False and brief["company"]["name"] == "ZZZZ"
    assert "exchanges" not in brief and brief["call"] is None and brief["calls"] == []
    assert {brief["data"][k] for k in ("qa", "words", "voice", "stock", "guidance")} == {"none"}
    assert brief["analysis"]["state"] == "none" and "ready" in brief["requirements"]


def test_unknown_ticker_is_not_found_when_the_sec_list_is_available(tmp_path, monkeypatch):
    from earnings_signal.brief import sec

    _offline(monkeypatch, tmp_path)
    monkeypatch.setattr(sec, "ticker_table", lambda cache_dir=None: {"0": {"cik_str": 1, "ticker": "ACME", "title": "Acme"}})
    try:
        builder.build_brief("ZZZZ", review_dir=tmp_path)
    except LookupError:
        pass
    else:
        raise AssertionError("expected LookupError")


def test_analyzed_company_without_recordings_has_no_voice_measures(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    ids = _library(tmp_path)
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    assert brief["analyzed"] and brief["call"]["call_id"] == ids[-1]
    assert brief["data"]["qa"] == "real" and brief["data"]["words"] == "real" and brief["data"]["voice"] == "none"
    assert brief["data"]["stock"] == "none" and brief["market"]["available"] is False
    assert [h["call_id"] for h in brief["history"]] == ids[:2]
    first = brief["exchanges"][0]["measures"]
    assert {c["source"] for c in first} == {"real"} and {c["group"] for c in first} == {"words"}
    ranked = [c["z"] is None for c in first]
    assert ranked == sorted(ranked)  # comparisons without history come last
    earlier = builder.build_brief("ACME", call_id=ids[0], review_dir=tmp_path)
    assert earlier["history"] == [] and all(c["flag"] == "too_new" for c in earlier["exchanges"][0]["measures"])


def test_real_voice_export_adds_voice_measures(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    ids = _library(tmp_path)
    voice_dir = tmp_path / "brief_voice"
    voice_dir.mkdir()
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    first_id = brief["exchanges"][0]["exchange_id"]
    history = {"speaking_rate": {"values": [140.0, 142.0, 139.0, 141.0, 143.0, 140.0], "calls": ["a", "a", "a", "b", "b", "b"]}}
    (voice_dir / f"{ids[-1]}.json").write_text(json.dumps({"exchanges": {first_id: {
        "metrics": {"speaking_rate": 151.0, "pause_rate": 12.0}, "history": history,
        "audio_url": "/api/brief/audio/acme-q3/x"}}}))
    monkeypatch.setattr(measures, "VOICE_DIR", voice_dir)
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    row = brief["exchanges"][0]
    voice = [c for c in row["measures"] if c["group"] == "voice"]
    assert {c["source"] for c in voice} == {"real"} and {c["metric"] for c in voice} == {"speaking_rate", "pause_rate"}
    pace = next(c for c in voice if c["metric"] == "speaking_rate")
    assert pace["n_prior"] == 6 and abs(pace["usual"] - 140.8333) < 1e-3
    assert pace["z"] == 1.69 and pace["flag"] == "notable"  # (151 - 140.8) / the 6 words/min minimum spread
    assert row["audio_url"].startswith("/api/brief/audio/") and brief["data"]["voice"] == "mixed"


def test_note_checks_reject_invented_numbers_feelings_and_long_notes():
    item = {"id": "speaking_rate", "measure": "speaking pace", "this_answer": "172 words/min", "usual": "146 words/min",
            "change": "18% faster", "size": "moderate"}
    assert notes.check("Spoke 18% faster than usual.", item)
    assert notes.check("Spoke about 17% faster than usual (172 vs 146).", item)
    assert not notes.check("Spoke 40% faster than usual.", item)
    assert not notes.check("Sounded nervous and spoke faster.", item)
    assert not notes.check("Spoke faster than usual which " + "really " * 15 + "matters.", item)
    assert not notes.check("", item)


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def chat_json(self, messages, schema):
        self.calls += 1
        return json.dumps(self.reply)


def test_notes_come_from_the_model_are_checked_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(notes, "CACHE", tmp_path / "notes.jsonl")
    _offline(monkeypatch, tmp_path)
    _library(tmp_path, dates=("2026-02-01", "2026-03-01", "2026-04-01", "2026-05-01"))
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    row = next(x for x in brief["exchanges"] if sum(c["flag"] != "too_new" for c in x["measures"]) >= 2)
    scored = [c for c in row["measures"] if c["flag"] != "too_new"]
    good, bad = scored[0], scored[1]
    reply = {"notes": [{"id": good["metric"], "note": "Noticeably different from usual on this one."},
                       {"id": bad["metric"], "note": "Sounded worried, 999% off."}]}
    llm = FakeLLM(reply)
    first = notes.notes_for(row["measures"], row["speaker"], llm=llm)
    assert first["status"] == "llm" and first["notes"][good["metric"]].startswith("Noticeably")
    assert first["notes"][bad["metric"]] == bad["note"]  # failed the checks, template kept
    second = notes.notes_for(row["measures"], row["speaker"], llm=llm)
    assert second["status"] == "cached" and llm.calls == 1
    offline = notes.notes_for(row["measures"], "someone else", use_model=False)
    assert offline["status"] == "template"


def test_brief_api(tmp_path, monkeypatch):
    _offline(monkeypatch, tmp_path)
    _library(tmp_path)
    monkeypatch.setattr(builder, "REVIEW_DIR", tmp_path)
    monkeypatch.setattr(brief_routes, "build_brief", lambda t, c=None: builder.build_brief(t, c, review_dir=tmp_path))
    monkeypatch.setattr(brief_routes, "search", lambda q, n: builder.search(q, n, review_dir=tmp_path))
    monkeypatch.setattr(brief_routes, "notes_for", lambda comparisons, speaker: notes.notes_for(comparisons, speaker, use_model=False))
    client = TestClient(app)
    found = client.get("/api/brief/companies", params={"q": "acm"}).json()["companies"]
    assert found[0]["ticker"] == "ACME" and found[0]["analyzed"]
    brief = client.get("/api/brief/acme").json()
    assert brief["ticker"] == "ACME" and brief["analyzed"]
    assert client.get("/api/brief/ACME", params={"call_id": "nope"}).status_code == 404
    assert client.get("/api/brief/bad!ticker").status_code == 404
    answer = brief["exchanges"][0]["exchange_id"]
    reply = client.get("/api/brief/ACME/notes", params={"scope": f"answer:{answer}"}).json()
    assert reply["status"] == "template" and set(reply["notes"]) == {c["metric"] for c in brief["exchanges"][0]["measures"]}
    assert client.get("/api/brief/ACME/notes", params={"scope": "answer:missing"}).status_code == 404
    assert client.get("/api/brief/ACME/notes", params={"scope": "nonsense"}).status_code == 400


def _voice_db(path):
    import sqlite3
    db = sqlite3.connect(path)
    db.executescript("""
        create table earnings_calls (id text, call_date text);
        create table audio_files (id text, call_id text, quality_metrics text);
        create table transcript_segments (id text, call_id text, speaker_name text, text text, sequence_number int, segment_type text);
        create table acoustic_features (call_id text, segment_id text, audio_file_id text, name text, value real,
                                        start_time real, end_time real, quality_flag text);
    """)
    db.executemany("insert into earnings_calls values (?, ?)", [("old", "2026-01-01"), ("acme-now", "2026-08-01")])
    for call, n in (("old", 6), ("acme-now", 1)):
        db.execute("insert into audio_files values (?, ?, ?)", (f"a-{call}", call, '{"standardized_path": "/elsewhere/x.wav"}'))
        for i in range(n):
            sid = f"{call}-s{i}"
            text = "Gross margin should be about 72 percent next quarter on better mix." if call == "acme-now" else f"Earlier answer {i} about demand."
            db.execute("insert into transcript_segments values (?, ?, ?, ?, ?, ?)", (sid, call, "CFO", text, i, "management_answer"))
            for name, value in (("speaking_rate", 150.0 + i), ("pitch_mean", 180.0)):
                db.execute("insert into acoustic_features values (?, ?, ?, ?, ?, ?, ?, ?)",
                           (call, sid, f"a-{call}", name, value, 10.0 * i, 10.0 * i + 8, "text_audio_aligned"))
    db.commit()


def test_database_export_matches_answers_and_carries_their_history(tmp_path):
    from earnings_signal.brief.voice_db import VoiceDatabase, export_call
    _voice_db(tmp_path / "db.sqlite")
    review = {"call_id": "acme-now", "call_date": "2026-08-01", "exchanges": [
        {"exchange_id": "x1", "primary_executive": "CFO", "answer_turns": [
            {"speaker": "CFO", "text": "Gross margin should be about 72 percent next quarter on better mix."}]},
        {"exchange_id": "x2", "primary_executive": "CEO", "answer_turns": [{"speaker": "CEO", "text": "Unrelated words entirely."}]}]}
    exported = export_call(VoiceDatabase(tmp_path / "db.sqlite", tmp_path), review)
    assert set(exported["exchanges"]) == {"x1"}
    row = exported["exchanges"]["x1"]
    assert row["metrics"] == {"speaking_rate": 150.0, "pitch_mean": 180.0}  # no recording here, so no Rahil measures
    assert len(row["history"]["speaking_rate"]["values"]) == 6 and set(row["history"]["speaking_rate"]["calls"]) == {"old"}
    assert row["window"] == {"start": 0.0, "end": 8.0} and row["audio_url"] == "/api/brief/audio/acme-now/x1"
    assert export_call(VoiceDatabase(tmp_path / "db.sqlite", tmp_path), {**review, "call_id": "missing"}) is None
