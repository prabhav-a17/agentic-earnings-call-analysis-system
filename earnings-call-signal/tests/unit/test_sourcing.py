import json
import subprocess
from urllib.parse import parse_qs, urlparse

import pytest

from earnings_signal.agents.sourcing import (
    MAX_TOOL_CALLS, read_feed_card, rule_check, search_company, validate_selection,
)


def feed(title, publisher, description, items):
    body = "".join(
        f"<item><title>{name}</title><description>{text}</description>"
        f"<pubDate>{date}</pubDate><itunes:duration>{duration}</itunes:duration>"
        f'<enclosure url="{url}" length="{length}" type="audio/mpeg"/></item>'
        for name, text, date, duration, url, length in items)
    return (f'<?xml version="1.0"?><rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">'
            f"<channel><title>{title}</title><itunes:author>{publisher}</itunes:author>"
            f"<description>{description}</description>{body}</channel></rss>").encode()


GENUINE_URL = "https://casti.fyi/rss/ko.xml"
SUMMARY_URL = "https://feeds.example.com/beta-finch.xml"
WRONG_URL = "https://casti.fyi/rss/pep.xml"
GENUINE = feed("Coca-Cola Co Earnings Call Podcast ($KO)", "Castify",
               "Listen to Coca-Cola Co quarterly earnings call audio.", [
                   ("Coca-Cola Co ($KO) Q3 2026 Earnings Call", "Call audio", "Tue, 21 Oct 2026 13:00:00 +0000",
                    "0", "https://casti.fyi/audio/ko/q3.mp3", "0"),
                   ("Coca-Cola Co ($KO) Q2 2026 Earnings Call", "Call audio", "Tue, 22 Jul 2026 13:00:00 +0000",
                    "0", "https://casti.fyi/audio/ko/q2.mp3", "0"),
                   ("Coca-Cola Co ($KO) Q1 2026 Earnings Call", "Call audio", "Tue, 29 Apr 2026 13:00:00 +0000",
                    "0", "https://casti.fyi/audio/ko/q1.mp3", "0"),
               ])
SUMMARY = feed("Coca-Cola Earnings Recap by Beta Finch", "Beta Finch",
               "Two AI hosts give you a quick summary of every KO earnings call.", [
                   ("KO Q3 2026 Earnings Call Recap", "AI summary", "Wed, 22 Oct 2026 10:00:00 +0000",
                    "00:06:30", "https://feeds.example.com/ko-q3.mp3", "5000000"),
                   ("KO Q2 2026 Earnings Call Recap", "AI summary", "Wed, 23 Jul 2026 10:00:00 +0000",
                    "00:07:10", "https://feeds.example.com/ko-q2.mp3", "5000000"),
               ])
WRONG = feed("PepsiCo Inc Earnings Call Podcast ($PEP)", "Castify", "PepsiCo quarterly earnings call audio.", [
    ("PepsiCo Inc ($PEP) Q3 2026 Earnings Call", "Call audio", "Thu, 09 Oct 2026 12:00:00 +0000",
     "01:02:00", "https://casti.fyi/audio/pep/q3.mp3", "60000000"),
    ("PepsiCo Inc ($PEP) Q2 2026 Earnings Call", "Call audio", "Thu, 17 Jul 2026 12:00:00 +0000",
     "00:58:00", "https://casti.fyi/audio/pep/q2.mp3", "55000000"),
])


def show(title, url):
    return {"collectionName": title, "artistName": "x", "feedUrl": url, "trackCount": 8}


SEARCHES = {
    "coca-cola earnings call": [show("Coca-Cola Earnings Recap by Beta Finch", SUMMARY_URL),
                                show("PepsiCo Inc Earnings Call Podcast ($PEP)", WRONG_URL),
                                show("Old feed", "http://insecure.example.com/rss")],
    "ko earnings call": [show("Coca-Cola Co Earnings Call Podcast ($KO)", GENUINE_URL)],
}


class FakeFetcher:
    def __init__(self, responses=None):
        self.urls = []
        self.responses = responses or {GENUINE_URL: GENUINE, SUMMARY_URL: SUMMARY, WRONG_URL: WRONG}

    def download(self, url, path, maximum_bytes):
        self.urls.append(url)
        if url.startswith("https://itunes.apple.com/search"):
            term = parse_qs(urlparse(url).query)["term"][0].lower()
            path.write_text(json.dumps({"results": SEARCHES.get(term, [])}))
        elif url in self.responses:
            path.write_bytes(self.responses[url])
        else:
            raise OSError(f"unexpected URL {url}")


class ScriptedLLM:
    model_version = "fake-llm"

    def __init__(self, calls):
        self.calls = calls
        self.system = None

    def run_tools(self, system, goal, tools, execute, max_turns=12):
        self.system = system
        assert "Coca-Cola" in system and {tool["name"] for tool in tools} == {
            "search_podcasts", "read_feed", "accept_feed", "finish"}
        for name, payload in self.calls:
            _, done = execute(name, payload)
            if done:
                return


def test_rules_accept_genuine_replay_and_reject_summary_and_wrong_company():
    assert rule_check(read_feed_card(GENUINE, GENUINE_URL), "Coca-Cola", "KO")["accept"] is True
    summary = rule_check(read_feed_card(SUMMARY, SUMMARY_URL), "Coca-Cola", "KO")
    assert summary["accept"] is False and "beta finch" in summary["reasons"][0]
    wrong = rule_check(read_feed_card(WRONG, WRONG_URL), "Coca-Cola", "KO")
    assert wrong["accept"] is False
    assert "does not name the company" in " ".join(wrong["reasons"])


def test_feed_card_exposes_newest_episodes_and_treats_zero_as_unknown():
    card = read_feed_card(GENUINE, GENUINE_URL)
    assert [episode["url"][-6:] for episode in card["episodes"]] == ["q3.mp3", "q2.mp3", "q1.mp3"]
    assert card["episodes"][0]["duration_minutes"] is None and card["episodes"][0]["bytes"] is None
    with pytest.raises(ValueError, match="XML entities"):
        read_feed_card(b'<!DOCTYPE x [<!ENTITY a "b">]><rss/>', GENUINE_URL)


def test_rule_search_retries_with_ticker_and_logs_every_step(tmp_path):
    result = search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=2)
    assert result["decided_by"] == "rules"
    assert [step["tool"] for step in result["steps"]][:2] == ["search_podcasts", "search_podcasts"]
    assert result["tool_calls"] <= MAX_TOOL_CALLS
    assert [row["feed_url"] for row in result["accepted_feeds"]] == [GENUINE_URL]
    assert [episode["fiscal_quarter"] for episode in result["selected_episodes"]] == ["FY2026Q3", "FY2026Q2"]
    reasons = {row["feed_url"]: row["reason"] for row in result["rejected_feeds"]}
    assert "beta finch" in reasons[SUMMARY_URL]
    assert WRONG_URL not in reasons
    assert result["skipped_unread_feeds"] == [
        {"feed_url": WRONG_URL, "title": "PepsiCo Inc Earnings Call Podcast ($PEP)", "status": "skipped_unread"}]
    assert result["llm_notes"] is None
    assert all(step["result"] for step in result["steps"])
    assert "http://insecure.example.com/rss" not in {row["feed_url"] for row in result["feeds_found"]}
    assert list(tmp_path.iterdir()) == []


def test_llm_agent_selection_is_validated_and_shortfall_noted(tmp_path):
    llm = ScriptedLLM([
        ("search_podcasts", {"query": "Coca-Cola earnings call"}),
        ("read_feed", {"url": "https://attacker.example.com/rss"}),
        ("search_podcasts", {"query": "KO earnings call"}),
        ("read_feed", {"url": GENUINE_URL}),
        ("accept_feed", {"url": GENUINE_URL, "reasoning": "Castify replays of KO calls", "episodes": [
            {"url": "https://casti.fyi/audio/ko/q3.mp3", "fiscal_quarter": "FY2026Q3", "reason": "newest"},
            {"url": "https://evil.example.com/x.mp3", "fiscal_quarter": "FY2026Q2", "reason": "invented"},
            {"url": "https://casti.fyi/audio/ko/q2.mp3", "fiscal_quarter": "Q2 FY26", "reason": "second"}]}),
        ("finish", {"notes": "done", "rejected": []}),
    ])
    result = search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=6, llm=llm)
    assert result["decided_by"] == "llm:fake-llm"
    assert "only accepts feed URLs returned by search" in result["steps"][1]["result"]
    accepted = result["accepted_feeds"][0]
    assert accepted["reasoning"] == "Castify replays of KO calls"
    assert [row["reason"] for row in accepted["rejected_episodes"]] == ["URL is not one of this feed's newest episodes"]
    assert [episode["fiscal_quarter"] for episode in result["selected_episodes"]] == ["FY2026Q3", "FY2026Q2"]
    assert result["shortfall"] == "2 usable episodes found; 6 requested"


def test_llm_tool_budget_is_capped(tmp_path):
    llm = ScriptedLLM([("search_podcasts", {"query": f"try {index}"}) for index in range(12)])
    result = search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=2, llm=llm)
    assert result["tool_calls"] == MAX_TOOL_CALLS == len(result["steps"])


def test_llm_failure_falls_back_to_rules(tmp_path):
    class BrokenLLM(ScriptedLLM):
        def run_tools(self, *args, **kwargs):
            raise RuntimeError("API unavailable")

    result = search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=2, llm=BrokenLLM([]))
    assert result["decided_by"] == "rules"
    assert result["llm_error"] == "API unavailable"
    assert result["accepted_feeds"][0]["feed_url"] == GENUINE_URL


def test_selection_validation_rejects_unsafe_or_oversized_episodes():
    card = read_feed_card(GENUINE, GENUINE_URL)
    card["episodes"][1]["bytes"] = 300_000_000
    card["episodes"].append({**card["episodes"][2], "url": "http://casti.fyi/audio/ko/q0.mp3"})
    accepted, rejected = validate_selection(card, [
        {"url": "https://casti.fyi/audio/ko/q3.mp3", "fiscal_quarter": "FY2026Q3", "reason": "a"},
        {"url": "https://casti.fyi/audio/ko/q3.mp3", "fiscal_quarter": "FY2026Q3", "reason": "dup"},
        {"url": "https://casti.fyi/audio/ko/q2.mp3", "fiscal_quarter": "FY2026Q2", "reason": "big"},
        {"url": "http://casti.fyi/audio/ko/q0.mp3", "fiscal_quarter": "FY2025Q4", "reason": "http"},
        {"url": "https://casti.fyi/audio/ko/q1.mp3", "fiscal_quarter": "FY2026Q1", "reason": "over"},
    ], max_calls=1)
    assert [episode["url"] for episode in accepted] == ["https://casti.fyi/audio/ko/q3.mp3"]
    assert [row["reason"] for row in rejected] == [
        "duplicate episode", "feed lists the file as larger than 250 MB",
        "media URL must be HTTPS without credentials", "more than 1 episodes selected"]


def test_flags_episode_whose_date_contradicts_quarter_order():
    card = read_feed_card(GENUINE, GENUINE_URL)
    card["episodes"][1]["published"] = "2025-11-17T13:00:00+00:00"
    accepted, _ = validate_selection(card, [
        {"url": episode["url"], "fiscal_quarter": "", "reason": "x"} for episode in card["episodes"]], max_calls=3)
    assert [(episode["fiscal_quarter"], episode["date_anomaly"]) for episode in accepted] == [
        ("FY2026Q3", False), ("FY2026Q2", True), ("FY2026Q1", False)]


def test_curl_failure_is_reported_briefly(tmp_path):
    class FailingFeed(FakeFetcher):
        def download(self, url, path, maximum_bytes):
            if url == GENUINE_URL:
                raise subprocess.CalledProcessError(56, ["curl", "--long", "command"])
            super().download(url, path, maximum_bytes)

    result = search_company("Coca-Cola", "KO", FailingFeed(), tmp_path, max_calls=2)
    reasons = {row["feed_url"]: row["reason"] for row in result["rejected_feeds"]}
    assert reasons[GENUINE_URL] == "download failed (curl exit 56)"


def network_failure(failing_url):
    class Offline(FakeFetcher):
        def download(self, url, path, maximum_bytes):
            if url.startswith(failing_url):
                self.urls.append(url)
                raise subprocess.CalledProcessError(6, ["curl"])
            super().download(url, path, maximum_bytes)

    return Offline()


def test_dns_failure_stops_rule_search_immediately(tmp_path):
    fetcher = network_failure("https://itunes.apple.com/search")
    result = search_company("Coca-Cola", "KO", fetcher, tmp_path, max_calls=2)
    assert result["status"] == "network_unreachable"
    assert result["tool_calls"] == 1 and len(fetcher.urls) == 1
    assert result["steps"][0]["result"] == "error: network_unreachable (curl exit 6)"
    assert result["accepted_feeds"] == [] and result["selected_episodes"] == []


def test_dns_failure_ends_llm_loop_without_more_tool_calls(tmp_path):
    llm = ScriptedLLM([
        ("search_podcasts", {"query": "KO earnings call"}),
        ("read_feed", {"url": GENUINE_URL}),
        ("search_podcasts", {"query": "Coca-Cola conference call"}),
        ("finish", {"notes": "done", "rejected": []}),
    ])
    result = search_company("Coca-Cola", "KO", network_failure(GENUINE_URL), tmp_path, max_calls=2, llm=llm)
    assert result["status"] == "network_unreachable"
    assert result["decided_by"] == "llm:fake-llm"
    assert result["tool_calls"] == 2 and [step["tool"] for step in result["steps"]] == ["search_podcasts", "read_feed"]
    assert result["rejected_feeds"][0]["reason"] == "network_unreachable (curl exit 6)"


def test_counts_come_from_code_and_unread_feeds_are_skipped_not_rejected(tmp_path):
    llm = ScriptedLLM([
        ("search_podcasts", {"query": "Coca-Cola earnings call"}),
        ("search_podcasts", {"query": "KO earnings call"}),
        ("read_feed", {"url": SUMMARY_URL}),
        ("read_feed", {"url": GENUINE_URL}),
        ("accept_feed", {"url": GENUINE_URL, "reasoning": "replays", "episodes": [
            {"url": "https://casti.fyi/audio/ko/q3.mp3", "fiscal_quarter": "FY2026Q3", "reason": "newest"}]}),
        ("finish", {"notes": "Used 3 tool calls and downloaded 1 episode.", "rejected": [
            {"url": SUMMARY_URL, "reason": "AI summary show"},
            {"url": WRONG_URL, "reason": "PepsiCo, wrong company"}]}),
    ])
    result = search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=2, llm=llm, dry_run=True)
    assert "nothing will be downloaded" in llm.system
    assert result["tool_calls"] == 6
    assert result["tool_call_counts"] == {"search_podcasts": 2, "read_feed": 2, "accept_feed": 1, "finish": 1}
    assert result["feeds_read"] == 2
    assert result["llm_notes"] == "Used 3 tool calls and downloaded 1 episode."
    assert [(row["feed_url"], row["reason"]) for row in result["rejected_feeds"]] == [(SUMMARY_URL, "AI summary show")]
    assert result["skipped_unread_feeds"] == [{"feed_url": WRONG_URL, "title": "PepsiCo Inc Earnings Call Podcast ($PEP)",
                                               "status": "skipped_unread", "unverified_note": "PepsiCo, wrong company"}]


def test_download_mode_prompt_says_code_downloads_later(tmp_path):
    llm = ScriptedLLM([("finish", {"notes": "", "rejected": []})])
    search_company("Coca-Cola", "KO", FakeFetcher(), tmp_path, max_calls=2, llm=llm)
    assert "Code downloads and checks the accepted episodes" in llm.system
    assert "nothing will be downloaded" not in llm.system
