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


def test_any_ticker_gets_a_labeled_deterministic_sample(tmp_path):
    first = builder.build_brief("zzzz", review_dir=tmp_path)
    again = builder.build_brief("ZZZZ", review_dir=tmp_path)
    assert first == again
    assert first["analyzed"] is False and first["data"]["qa"] == "sample" and first["data"]["voice"] == "sample"
    assert first["company"]["name"] == "ZZZZ" and first["financials"]["available"] is False
    measures_ = first["exchanges"][0]["measures"]
    assert len(measures_) == len(ANSWER_MEASURES)
    scored = [abs(c["z"]) for c in measures_ if c["z"] is not None]
    assert scored == sorted(scored, reverse=True)
    assert all("Analyst" in x["analyst"] and x["speaker"] in {"The CEO", "The CFO"} for x in first["exchanges"])


def test_analyzed_company_uses_real_words_and_labels_sample_voice(tmp_path):
    ids = _library(tmp_path)
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    assert brief["analyzed"] and brief["call"]["call_id"] == ids[-1]
    assert brief["data"]["qa"] == "real" and brief["data"]["words"] == "real" and brief["data"]["voice"] == "sample"
    assert [h["call_id"] for h in brief["history"]] == ids[:2]
    first = brief["exchanges"][0]["measures"]
    assert {c["source"] for c in first if c["group"] == "words"} == {"real"}
    assert {c["source"] for c in first if c["group"] == "voice"} == {"sample"}
    ranked = [c["z"] is None for c in first]
    assert ranked == sorted(ranked)  # comparisons without history come last
    earlier = builder.build_brief("ACME", call_id=ids[0], review_dir=tmp_path)
    assert earlier["history"] == [] and all(c["flag"] == "too_new" for c in earlier["exchanges"][0]["measures"])


def test_real_voice_export_replaces_the_sample_values(tmp_path, monkeypatch):
    ids = _library(tmp_path)
    voice_dir = tmp_path / "brief_voice"
    voice_dir.mkdir()
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    first_id = brief["exchanges"][0]["exchange_id"]
    (voice_dir / f"{ids[-1]}.json").write_text(json.dumps({"exchanges": {first_id: {
        "metrics": {"speaking_rate": 151.0, "pause_rate": 12.0}, "audio_url": "/api/calls/x/segments/y/review-audio"}}}))
    monkeypatch.setattr(measures, "VOICE_DIR", voice_dir)
    brief = builder.build_brief("ACME", review_dir=tmp_path)
    row = brief["exchanges"][0]
    voice = [c for c in row["measures"] if c["group"] == "voice"]
    assert {c["source"] for c in voice} == {"real"} and {c["metric"] for c in voice} == {"speaking_rate", "pause_rate"}
    assert row["audio_url"].endswith("review-audio") and brief["data"]["voice"] == "mixed"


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
    brief = builder.build_brief("ZZZZ", review_dir=tmp_path)
    row = brief["exchanges"][0]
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


def test_voice_export_matches_database_answers_by_their_words():
    from earnings_signal.brief.voice_export import match_answers
    exchanges = [{"exchange_id": "x1", "primary_executive": "CFO", "answer_turns": [
                     {"speaker": "CFO", "text": "Gross margin should be about 72 percent next quarter on better mix."}]},
                 {"exchange_id": "x2", "primary_executive": "CEO", "answer_turns": [
                     {"speaker": "CEO", "text": "We do not guide beyond the current quarter."}]}]
    report = {"call": {"segments": {"s1": {"text": "gross margin should be about 72 percent next quarter on better mix"},
                                    "s2": {"text": "completely unrelated words about weather"}},
                       "audio": {"turns": [
                           {"segment_id": "s1", "section": "management_answer", "audio_url": "/clip/s1",
                            "metrics": {"speaking_rate": {"value": 150.0}, "made_up": {"value": 1.0}}},
                           {"segment_id": "s2", "section": "management_answer", "metrics": {"speaking_rate": {"value": 99.0}}}]}}}
    matches = match_answers(exchanges, report)
    assert set(matches) == {"x1"} and matches["x1"]["metrics"] == {"speaking_rate": 150.0}
    assert matches["x1"]["audio_url"] == "/clip/s1"
