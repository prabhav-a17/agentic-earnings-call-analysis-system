"""Minimal client for a local Ollama server (open-source models, no API key).

Uses only the standard library so the review app needs no extra dependency. The model is
constrained to the caller's JSON schema through Ollama's ``format`` field.
"""

import json
import os
import re
import urllib.error
import urllib.request


DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
_THINK = re.compile(r"<think>.*?</think>", re.S)


class OllamaError(RuntimeError):
    pass


class OllamaChat:
    """Chat with a local model and get back JSON text that matches a schema."""

    def __init__(self, model: str = DEFAULT_MODEL, host: str | None = None, num_ctx: int = 8192,
                 timeout: float = 600.0, think: bool = False, seed: int = 8803):
        self.model = model
        self.model_version = f"ollama:{model}"
        self.host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.think = think
        self.seed = seed
        self._send_think = True

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(self.host + path, data=json.dumps(payload).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise OllamaError(f"Ollama returned HTTP {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise OllamaError(f"Could not reach Ollama at {self.host}: {error}") from error

    def chat_json(self, messages: list[dict], schema: dict) -> str:
        payload = {"model": self.model, "messages": messages, "stream": False, "format": schema,
                   "keep_alive": "30m",
                   "options": {"temperature": 0, "num_ctx": self.num_ctx, "seed": self.seed}}
        if self._send_think:
            payload["think"] = self.think
        try:
            body = self._post("/api/chat", payload)
        except OllamaError as error:
            # Older Ollama versions, or models without a thinking mode, may reject "think".
            if self._send_think and "think" in str(error).casefold():
                self._send_think = False
                payload.pop("think", None)
                body = self._post("/api/chat", payload)
            else:
                raise
        content = (body.get("message") or {}).get("content") or ""
        return _THINK.sub("", content).strip()


def ollama_status(model: str = DEFAULT_MODEL, host: str | None = None) -> dict:
    """Report whether the server is up and the model is pulled, without raising."""
    base = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).rstrip("/")
    if not base.startswith("http"):
        base = "http://" + base
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=5) as response:
            tags = json.loads(response.read().decode("utf-8"))
    except Exception as error:  # noqa: BLE001 - any failure means "not available"
        return {"running": False, "model_available": False, "host": base, "error": str(error)}
    names = {item.get("name", "") for item in tags.get("models", [])}
    wanted = {model, model if ":" in model else model + ":latest"}
    return {"running": True, "model_available": bool(names & wanted), "host": base,
            "models": sorted(names)}
