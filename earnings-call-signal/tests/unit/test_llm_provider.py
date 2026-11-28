from types import SimpleNamespace

from earnings_signal.providers.llm import AnthropicLLMProvider, get_llm_provider


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def tool_use(call_id, name, payload):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=payload)


def test_no_api_key_means_rules_fallback(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert get_llm_provider("anthropic", "claude-haiku-5-5") is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert get_llm_provider("none", "claude-haiku-5-5") is None


def test_tool_loop_returns_results_and_stops_when_done():
    messages = FakeMessages([
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("a", "search_podcasts", {"query": "KO"})]),
        SimpleNamespace(stop_reason="tool_use", content=[tool_use("b", "finish", {})]),
        SimpleNamespace(stop_reason="end_turn", content=[]),
    ])
    provider = AnthropicLLMProvider("claude-haiku-5-5", client=SimpleNamespace(messages=messages))
    seen = []

    def execute(name, payload):
        seen.append(name)
        return {"ok": True}, name == "finish"

    provider.run_tools("system", "goal", [{"name": "finish"}], execute)
    assert seen == ["search_podcasts", "finish"]
    assert len(messages.requests) == 2
    assert messages.requests[0]["model"] == "claude-haiku-5-5"
    first_result = messages.requests[1]["messages"][2]["content"][0]
    assert first_result["tool_use_id"] == "a" and first_result["type"] == "tool_result"
