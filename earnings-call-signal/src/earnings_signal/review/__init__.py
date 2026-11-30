"""Earnings Call Review Copilot: question-by-question answer review for earnings calls.

The review pipeline turns one parsed transcript into one ``CallReview`` JSON document:
pair analyst questions with management answers, judge each answer (local open-source
LLM through Ollama, or the rule-based fallback), check every evidence quote against the
transcript, compare each executive with their own earlier calls, and add descriptive
context. Nothing here predicts returns.
"""

PROMPT_VERSION = "evasion-v1"
SCHEMA_VERSION = "call-review-v1"
