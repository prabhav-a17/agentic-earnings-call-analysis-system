"""Provider boundaries. Providers return bytes and metadata; ingestion owns persistence."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import date
from pathlib import Path


class TranscriptProvider(ABC):
    @abstractmethod
    def load(self, location: str | Path) -> bytes:
        """Return original transcript bytes without modifying the source."""


class AudioProvider(ABC):
    @abstractmethod
    def load(self, location: str | Path) -> bytes:
        """Return original audio bytes without modifying the source."""


class MarketDataProvider(ABC):
    @abstractmethod
    def adjusted_close(self, ticker: str, on_date: date) -> float | None:
        """Return a value for offline research, or None when unavailable."""


class EarningsCalendarProvider(ABC):
    @abstractmethod
    def call_date(self, ticker: str, fiscal_quarter: str) -> date | None:
        """Return a call date, or None when unavailable."""


class LLMProvider(ABC):
    model_version: str

    @abstractmethod
    def run_tools(self, system: str, goal: str, tools: list[dict],
                  execute: Callable[[str, dict], tuple[dict, bool]], max_turns: int = 12) -> None:
        """Let the model call tools until it stops or execute reports that the task is done."""
