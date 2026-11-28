"""Optional LLM provider; returns None when no API key is configured so keyless runs use rules."""

import json
import os

from earnings_signal.providers.interfaces import LLMProvider


class AnthropicLLMProvider(LLMProvider):
    def __init__(self, model: str, client=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model_version = model

    def run_tools(self, system, goal, tools, execute, max_turns=12):
        messages = [{"role": "user", "content": goal}]
        for _ in range(max_turns):
            response = self.client.messages.create(
                model=self.model_version, max_tokens=16000, system=system,
                tools=tools, messages=messages, output_config={"effort": "low"})
            messages.append({"role": "assistant", "content": response.content})
            calls = [block for block in response.content if block.type == "tool_use"]
            if response.stop_reason != "tool_use" or not calls:
                return
            results, done = [], False
            for call in calls:
                result, finished = execute(call.name, dict(call.input))
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": json.dumps(result)})
                done = done or finished
            messages.append({"role": "user", "content": results})
            if done:
                return


def get_llm_provider(provider: str, model: str, api_key_env: str = "ANTHROPIC_API_KEY") -> LLMProvider | None:
    if provider == "none" or not os.environ.get(api_key_env):
        return None
    if provider == "anthropic":
        return AnthropicLLMProvider(model)
    raise ValueError(f"unknown LLM provider: {provider}")
