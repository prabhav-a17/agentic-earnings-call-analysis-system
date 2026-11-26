"""Offline providers used by the fixture-based pipeline."""

from datetime import date
from pathlib import Path

from earnings_signal.providers.interfaces import (
    AudioProvider, EarningsCalendarProvider, MarketDataProvider, TranscriptProvider,
)


class LocalFileTranscriptProvider(TranscriptProvider):
    def load(self, location: str | Path) -> bytes:
        return Path(location).read_bytes()


class LocalFileAudioProvider(AudioProvider):
    def load(self, location: str | Path) -> bytes:
        return Path(location).read_bytes()


class MockMarketDataProvider(MarketDataProvider):
    def __init__(self, prices: dict[tuple[str, date], float] | None = None):
        self.prices = prices or {}

    def adjusted_close(self, ticker: str, on_date: date) -> float | None:
        return self.prices.get((ticker, on_date))


class MockEarningsCalendarProvider(EarningsCalendarProvider):
    def __init__(self, dates: dict[tuple[str, str], date] | None = None):
        self.dates = dates or {}

    def call_date(self, ticker: str, fiscal_quarter: str) -> date | None:
        return self.dates.get((ticker, fiscal_quarter))
