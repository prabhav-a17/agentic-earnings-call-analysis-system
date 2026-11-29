"""Shared bookkeeping for capped LLM tool loops: budget, dispatch, error capture, and step logs."""

from collections import Counter
import json


def as_list(value, name: str) -> list:
    if isinstance(value, str):
        try:
            value = json.JSONDecoder().raw_decode(value.strip())[0]
        except ValueError:
            raise ValueError(f"{name} must be an array of objects, not text") from None
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array of objects")
    return value


class ToolSession:
    def __init__(self, budget: int):
        self.budget = budget
        self.calls = 0
        self.steps = []
        self.finished = False
        self.status = "completed"

    def handlers(self) -> dict:
        raise NotImplementedError

    def describe_error(self, name: str, payload: dict, exc: Exception) -> str:
        return str(exc)[:300]

    def execute(self, name: str, payload: dict) -> tuple[dict, bool]:
        if self.status != "completed":
            return {"error": f"{self.status}; no further tools will run"}, True
        if self.calls >= self.budget:
            return {"error": "tool-call budget exhausted"}, True
        self.calls += 1
        handler = self.handlers().get(name)
        try:
            if handler is None:
                raise ValueError(f"unknown tool {name}")
            result, summary = handler(payload)
        except Exception as exc:
            message = self.describe_error(name, payload, exc)
            result, summary = {"error": message}, f"error: {message}"
        self.steps.append({"step": self.calls, "tool": name, "input": payload, "result": summary})
        return result, self.finished or self.status != "completed" or self.calls >= self.budget

    def tool_counts(self) -> dict:
        return dict(Counter(step["tool"] for step in self.steps))
