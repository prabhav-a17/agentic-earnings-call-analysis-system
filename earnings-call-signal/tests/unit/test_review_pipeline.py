import io
import json
from pathlib import Path

import pytest

from earnings_signal.providers import ollama as ollama_module
from earnings_signal.providers.ollama import OllamaChat
from earnings_signal.review.deviation import CallStats, compare_with_history, largest_change
from earnings_signal.review.evasiveness import ExchangeScorer, overall_verdict
from earnings_signal.review.labeling import fleiss_kappa, labeling_page, majority, stratified_sample
from earnings_signal.review.library import ScoredCall, assemble, pair_call_text, score_paired
from earnings_signal.review.pairing import canonical_name, short_role
from earnings_signal.review.quotes import locate_quote
from earnings_signal.review.schema import Turn
from earnings_signal.review.topics import tag_topics


SAMPLE = (Path(__file__).resolve().parents[1] / "fixtures/factset_style_sample.txt").read_text(encoding="utf-8")


def meta(call_id="acme-fy2026q3", date="2026-11-01", quarter="FY2026Q3"):
    return {"call_id": call_id, "company": "Acme Devices", "ticker": "ACME", "fiscal_quarter": quarter,
            "call_date": date, "period_label": "Aug-Oct 2026", "source_url": None}


def paired(call_id="acme-fy2026q3", date="2026-11-01", quarter="FY2026Q3"):
    return pair_call_text(meta(call_id, date, quarter), SAMPLE, "application/pdf")


class FakeLLM:
    model_version = "fake:model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def chat_json(self, messages, schema):
        self.calls += 1
        assert messages[0]["role"] == "system" and schema["type"] == "object"
        response = self.responses.pop(0) if self.responses else self.default
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response)

    default = json.dumps({"sub_questions": [{"question": "q", "verdict": "answered"}],
                          "evidence": ["We expect gross margin of about 71% next quarter"],
                          "deflection_types": [], "asks_number": True, "gives_number": True,
                          "reason": "Gives the number."})


def test_pairing_splits_follow_ups_drops_pleasantries_and_closing_remarks():
    result = paired()
    assert result.transcript_format == "factset_pdf"
    assert [raw.analyst for raw in result.raws] == ["Sam Rivera", "Pat Chen", "Pat Chen", "Dana Smith"]
    assert result.raws[0].firm == "Example Securities LLC"
    assert result.raws[2].executives == ["Jordan Lee", "Alex Morgan"]
    assert result.raws[2].primary_executive == "Jordan Lee"
    assert all("Thank you all for joining" not in raw.answer_text() for raw in result.raws)
    assert len({raw.exchange_id for raw in result.raws}) == 4
    assert result.participants["Alex Morgan"]["title"] == "Founder, President & Chief Executive Officer"


def test_names_and_roles_are_canonical():
    assert canonical_name("Jen-Hsun  Huang") == "Jensen Huang"
    assert canonical_name("Colette M. Kress") == "Colette Kress"
    assert short_role("Executive Vice President & Chief Financial Officer") == "CFO"
    assert short_role("Vice President-Investor Relations & Strategic Finance") == "IR"


def test_quotes_are_located_despite_typography_and_rejected_when_invented():
    turns = [Turn(speaker="A", role="management", text="We don’t   guide beyond the current quarter. Demand is strong.")]
    found = locate_quote('"we don\'t guide beyond the current quarter"', turns)
    assert found.verified and turns[0].text[found.char_start:found.char_end].startswith("We don’t")
    assert locate_quote("We never give guidance about anything", turns).verified is False
    assert locate_quote("guide beyond the current quarter ... totally made up words here", turns).verified


def test_overall_verdict_rule():
    assert overall_verdict(["answered", "answered"]) == "answered"
    assert overall_verdict(["deflected"]) == "deflected"
    assert overall_verdict(["answered", "deflected"]) == "partial"


def test_rules_fallback_without_model():
    exchange = ExchangeScorer(None, "Acme", "ACME").score(paired().raws[0], "acme-fy2026q3", "FY2026Q3")
    assert exchange.scorer.method == "rules_fallback"
    assert exchange.evidence and all(e.verified for e in exchange.evidence)


def test_llm_verdict_quotes_and_retry_on_unverified_quote():
    raw = paired().raws[1]
    paraphrase = {"sub_questions": [{"question": "China revenue next year?", "verdict": "deflected"}],
                  "evidence": ["We will not discuss China at all"], "deflection_types": ["policy_refusal", "pivot"],
                  "asks_number": True, "gives_number": False, "reason": "Refuses."}
    exact = dict(paraphrase, evidence=["We don't guide beyond the current quarter."])
    llm = FakeLLM([paraphrase, exact])
    exchange = ExchangeScorer(llm, "Acme", "ACME").score(raw, "acme-fy2026q3", "FY2026Q3")
    assert exchange.scorer.method == "llm" and exchange.verdict == "deflected"
    assert exchange.scorer.attempts == 2 and exchange.scorer.first_pass_quotes_verified is False
    assert all(e.verified for e in exchange.evidence)
    assert exchange.deflection_types == ["policy_refusal", "pivot"]


def test_invalid_json_and_model_errors_fall_back_to_rules():
    raw = paired().raws[0]
    bad = ExchangeScorer(FakeLLM(["not json", "still not json"]), "Acme", "ACME").score(raw, "c", "Q")
    assert bad.scorer.method == "rules_fallback" and "invalid JSON" in bad.scorer.note
    down = ExchangeScorer(FakeLLM([ConnectionError("refused")]), "Acme", "ACME").score(raw, "c", "Q")
    assert down.scorer.method == "rules_fallback" and "failed" in down.scorer.note


def test_answered_exchange_clears_deflection_types():
    response = json.loads(FakeLLM.default)
    response["deflection_types"] = ["generic"]
    exchange = ExchangeScorer(FakeLLM([response]), "Acme", "ACME").score(paired().raws[0], "c", "Q")
    assert exchange.verdict == "answered" and exchange.deflection_types == []


def test_cache_resumes_without_calling_the_model_again(tmp_path):
    llm = FakeLLM([])
    first = score_paired(paired(), ExchangeScorer(llm, "Acme", "ACME"), tmp_path)
    calls_after_first = llm.calls
    second = score_paired(paired(), ExchangeScorer(llm, "Acme", "ACME"), tmp_path)
    assert llm.calls == calls_after_first
    assert [e.exchange_id for e in first] == [e.exchange_id for e in second]


def test_topics_come_from_the_question():
    assert tag_topics("What is the gross margin outlook given input costs?")[0] == "gross_margin"
    assert "china_export" in tag_topics("Any update on H20 licenses for China?")
    assert tag_topics("Thanks, congrats on the quarter.") == ["other"]


def test_history_uses_only_earlier_calls_and_flags_large_changes():
    def stats(call_id, date, value):
        return CallStats(call_id, call_id.upper(), date, {"CFO": {"hedges_per_100": value}}, {"CFO": 5}, {"CFO": "CFO"})
    earlier = [stats("a", "2025-01-01", 1.0), stats("b", "2025-04-01", 2.0), stats("c", "2025-07-01", 3.0),
               stats("later", "2026-12-01", 999.0)]
    rows = compare_with_history(stats("now", "2025-10-01", 5.0), earlier)
    hedging = next(row for row in rows if row.metric == "hedges_per_100")
    assert [point.call_id for point in hedging.history] == ["a", "b", "c"]
    assert hedging.baseline_mean == 2.0 and hedging.z == 3.0 and hedging.flag == "unusual"
    assert largest_change(rows).metric == "hedges_per_100"
    short = compare_with_history(stats("now", "2025-10-01", 5.0), earlier[:2])
    assert next(r for r in short if r.metric == "hedges_per_100").flag == "insufficient_history"


def test_identical_history_still_flags_a_change():
    def stats(call_id, date, rate):
        return CallStats(call_id, call_id.upper(), date, {"CFO": {"deflection_rate": rate}}, {"CFO": 8}, {"CFO": "CFO"})
    earlier = [stats("a", "2025-01-01", 0.0), stats("b", "2025-04-01", 0.0), stats("c", "2025-07-01", 0.0)]
    dodged = next(r for r in compare_with_history(stats("now", "2025-10-01", 0.375), earlier) if r.metric == "deflection_rate")
    assert dodged.baseline_sd == 0.0 and dodged.z == 3.75 and dodged.flag == "unusual"
    same = next(r for r in compare_with_history(stats("now", "2025-10-01", 0.0), earlier) if r.metric == "deflection_rate")
    assert same.z == 0.0 and same.flag == "none"


def test_assemble_builds_history_and_pressure_without_look_ahead(tmp_path):
    calls = []
    for call_id, date in (("acme-1", "2026-02-01"), ("acme-2", "2026-05-01")):
        p = paired(call_id, date, call_id.upper())
        exchanges = score_paired(p, ExchangeScorer(None, "Acme", "ACME"), tmp_path)
        calls.append(ScoredCall(meta(call_id, date, call_id.upper()), exchanges, p.participants, p.transcript_format))
    reports = assemble(calls, None)
    assert [c["call_id"] for c in reports["acme-1"].pressure_calls] == ["acme-1"]
    assert [c["call_id"] for c in reports["acme-2"].pressure_calls] == ["acme-1", "acme-2"]
    assert reports["acme-2"].provenance.library_calls_used_for_history == ["acme-1"]
    assert reports["acme-2"].summary.questions == 4
    assert reports["acme-2"].market.available is False


def test_fleiss_kappa_and_majority():
    assert fleiss_kappa([["answered"] * 3, ["deflected"] * 3, ["partial"] * 3]) == 1.0
    mixed = [["answered", "answered", "partial"], ["deflected", "partial", "deflected"], ["answered", "deflected", "partial"]]
    assert -1 <= fleiss_kappa(mixed) < 1
    assert majority(["answered", "answered", "partial"]) == "answered"
    assert majority(["answered", "deflected", "partial"]) is None


def test_stratified_sample_is_reproducible_and_disjoint():
    items = [{"exchange_id": f"e{i}", "call_id": f"c{i % 4}", "rules_evasion": i / 100} for i in range(90)]
    practice, gold = stratified_sample(items, 10, 60, seed=1)
    again = stratified_sample(items, 10, 60, seed=1)
    assert [i["exchange_id"] for i in gold] == [i["exchange_id"] for i in again[1]]
    assert len(practice) == 10 and len(gold) == 60
    assert not {i["exchange_id"] for i in practice} & {i["exchange_id"] for i in gold}
    assert sorted({i["stratum"] for i in gold}) == ["high", "low", "middle"]


def test_labeling_page_cannot_break_out_of_its_data_block():
    page = labeling_page("t", "gold", [{"item_id": "G01", "fiscal_quarter": "Q", "analyst": "A", "firm": None,
                                        "question": "</script><script>alert(1)</script>",
                                        "answer_turns": [{"speaker": "B", "title": None, "text": "ok"}]}])
    assert "</script><script>alert(1)" not in page
    assert page.count('<script type="application/json" id="data">') == 1


def test_ollama_request_uses_schema_context_and_no_thinking(monkeypatch):
    sent = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=0):
        payload = json.loads(request.data.decode("utf-8"))
        sent.append(payload)
        if "think" in payload:
            raise ollama_module.urllib.error.HTTPError(request.full_url, 400, "bad", {},
                                                       io.BytesIO(b'{"error":"think value not supported"}'))
        return Response(json.dumps({"message": {"content": "<think>x</think>{\"ok\": true}"}}).encode())

    monkeypatch.setattr(ollama_module.urllib.request, "urlopen", fake_urlopen)
    chat = OllamaChat("qwen3:8b", host="localhost:11434")
    assert chat.chat_json([{"role": "user", "content": "hi"}], {"type": "object"}) == '{"ok": true}'
    assert sent[0]["think"] is False and "think" not in sent[1]
    assert sent[1]["format"] == {"type": "object"}
    assert sent[1]["options"]["temperature"] == 0 and sent[1]["options"]["num_ctx"] == 8192


def test_missing_titles_and_firms_are_borrowed_from_other_calls(tmp_path):
    with_header = paired("acme-1", "2026-02-01", "Q1")
    bare = pair_call_text(meta("acme-2", "2026-05-01", "Q2"), SAMPLE, "application/pdf")
    bare.participants = {}
    for raw in bare.raws:
        raw.firm = None
        raw.answer_turns = [turn.model_copy(update={"title": None}) for turn in raw.answer_turns]
    calls = []
    for p in (with_header, bare):
        exchanges = score_paired(p, ExchangeScorer(None, "Acme", "ACME"), tmp_path)
        calls.append(ScoredCall(p.meta, exchanges, p.participants, p.transcript_format))
    report = assemble(calls, None)["acme-2"]
    assert report.exchanges[0].firm == "Example Securities LLC"
    assert report.exchanges[0].answer_turns[0].title == "Executive Vice President & Chief Financial Officer"
    assert {e.name: e.role for e in report.executives}["Jordan Lee"] == "CFO"


def test_short_interjection_does_not_split_or_drop_an_exchange():
    text = SAMPLE.replace(
        "Supply will stay tight through the first half of next year while we bring on new capacity. "
        "Our backlog is substantial and it keeps growing.",
        "Great question...\nDana Smith\nAnalyst, Model Partners & Co. Q\nOr 2028. Sorry.\nJordan Lee\n"
        "Executive Vice President & Chief Financial Officer, Acme Devices Corp. A\n"
        "Supply will stay tight through the first half of next year. Our backlog is substantial.")
    raws = pair_call_text(meta(), text, "application/pdf").raws
    last = raws[-1]
    assert len(raws) == 4 and last.analyst == "Dana Smith"
    assert last.question.endswith("Or 2028. Sorry.")
    assert [t.text for t in last.answer_turns][0] == "Great question..."
    assert "Our backlog is substantial." in last.answer_text()


def test_role_labels():
    assert short_role("Interim Chief Executive Officer, and Executive Vice President and Chief Financial Officer") == "Interim CEO & CFO"
    assert short_role("Co-Founder, President, Chief Executive Officer & Director") == "CEO"
    assert short_role("Chairman of the Board of Directors") == "Chair"


def test_placebo_pairs_cross_calls_and_prefer_unrelated_topics():
    from earnings_signal.review.evaluation import placebo_pairs
    a = paired("acme-1", "2026-02-01", "Q1")
    b = paired("acme-2", "2026-05-01", "Q2")
    items = [(a.meta, raw) for raw in a.raws] + [(b.meta, raw) for raw in b.raws]
    pairs = placebo_pairs(items, seed=1)
    assert len(pairs) == len(items)
    by_id = {raw.exchange_id: (meta, raw) for meta, raw in items}
    for meta, placebo, donor_id in pairs:
        donor_meta, donor = by_id[donor_id]
        assert donor_meta["call_id"] != meta["call_id"]
        assert placebo.answer_turns == donor.answer_turns and placebo.exchange_id.startswith("placebo-")
        assert placebo.question == by_id[placebo.exchange_id.removeprefix("placebo-")][1].question
    assert [p[2] for p in pairs] == [p[2] for p in placebo_pairs(items, seed=1)]


def test_evaluation_metrics_from_model_judges(tmp_path):
    from earnings_signal.review.evaluation import evaluation_metrics, summary_table

    class Judge(FakeLLM):
        def __init__(self, name, verdict_for_china):
            super().__init__([])
            self.model_version = name
            self.verdict_for_china = verdict_for_china

        def chat_json(self, messages, schema):
            self.calls += 1
            text = messages[-1]["content"]
            question = text.split("<question>")[1].split("</question>")[0]
            answer = text.split("<answer>")[1]
            quote = answer.split(": ", 1)[1].split(".")[0].strip()
            verdict = self.verdict_for_china if "China" in question else "answered"
            return json.dumps({"sub_questions": [{"question": "q", "verdict": verdict}], "evidence": [quote],
                               "deflection_types": [] if verdict == "answered" else ["pivot"],
                               "asks_number": False, "gives_number": False, "reason": "r"})

    p = paired()
    judges = {}
    for name, china in (("m1", "deflected"), ("m2", "deflected"), ("m3", "partial")):
        judges[name] = {x.exchange_id: x for x in score_paired(p, ExchangeScorer(Judge(name, china), "Acme", "ACME"), tmp_path)}
    placebo = {f"placebo-{k}": v.model_copy(update={"verdict": "deflected"}) for k, v in judges["m1"].items()}
    result = evaluation_metrics(judges, "m1", placebo, judges["m2"], "temperature 0.7")
    assert result["items_all_judges"] == 4
    assert result["agreement"]["all_agree_share"] == 0.75
    assert result["leave_one_out"]["m1"]["accuracy"] == 1.0
    assert result["placebo"]["verdict_shares"]["deflected"] == 1.0
    assert result["stability"]["same_verdict_share"] == 1.0
    assert "Fleiss kappa" in summary_table(result)
