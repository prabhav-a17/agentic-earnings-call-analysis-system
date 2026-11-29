"""Offline providers used by the fixture-based pipeline."""

import csv
from datetime import date
from math import isfinite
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


class LocalCSVMarketDataProvider(MarketDataProvider):
    """Validated read-only adjusted-close data loaded from a local CSV file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.prices: dict[str, list[tuple[date, float]]] = {}
        self._lookup: dict[tuple[str, date], float] = {}
        self.row_count = 0
        with self.path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"ticker", "date", "adjusted_close"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError("prices CSV must include ticker,date,adjusted_close columns")
            seen = set()
            for line, row in enumerate(reader, start=2):
                try:
                    ticker = row["ticker"].strip().upper()
                    day = date.fromisoformat(row["date"].strip()[:10])
                    close = float(row["adjusted_close"])
                    if not ticker or not isfinite(close) or close <= 0:
                        raise ValueError
                except (AttributeError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid ticker/date/adjusted_close on prices CSV line {line}"
                    ) from exc
                key = (ticker, day)
                if key in seen:
                    raise ValueError(f"duplicate adjusted-close date for {ticker} on line {line}")
                seen.add(key)
                self._lookup[key] = close
                self.prices.setdefault(ticker, []).append((day, close))
                self.row_count += 1
        if not self.row_count:
            raise ValueError("prices CSV contains no price rows")
        for rows in self.prices.values():
            rows.sort(key=lambda item: item[0])

    def adjusted_close(self, ticker: str, on_date: date) -> float | None:
        """Return an exact-date value; never interpolate or carry prices forward."""
        return self._lookup.get((str(ticker).upper(), on_date))


class MockEarningsCalendarProvider(EarningsCalendarProvider):
    def __init__(self, dates: dict[tuple[str, str], date] | None = None):
        self.dates = dates or {}

    def call_date(self, ticker: str, fiscal_quarter: str) -> date | None:
        return self.dates.get((ticker, fiscal_quarter))
