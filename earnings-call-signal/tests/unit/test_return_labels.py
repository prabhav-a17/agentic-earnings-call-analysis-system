from datetime import date
import importlib.util
from pathlib import Path

import pytest

from earnings_signal.validation.returns import build_forward_return_labels
from earnings_signal.providers.local import LocalCSVMarketDataProvider

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "build_returns_dataset_test", ROOT / "scripts/build_returns_dataset.py")
_returns_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_returns_builder)


def test_labels_begin_after_call_date_and_include_benchmark_excess():
    signals = [{"signal_id": "sig-1", "call_id": "call-1", "ticker": "ABC",
                "call_date": "2025-01-03"}]
    prices = {
        "ABC": [(date(2025, 1, 3), 95.0), (date(2025, 1, 6), 100.0),
                (date(2025, 2, 3), 110.0), (date(2025, 3, 5), 120.0)],
        "SPY": [(date(2025, 1, 6), 50.0), (date(2025, 2, 3), 52.0),
                (date(2025, 3, 5), 55.0)],
    }
    row = build_forward_return_labels(signals, prices, "SPY", allow_unverified_timing=True)[0]
    assert row["forward_return_30d"] == pytest.approx(0.1)
    assert row["forward_excess_return_30d"] == pytest.approx(0.06)
    assert row["return_window_start"] == "2025-01-06"
    assert row["return_window_end_30d"] == "2025-02-03"


def test_missing_price_windows_are_explicit_and_not_filled():
    signals = [{"signal_id": "sig-2", "call_id": "call-2", "ticker": "ABC",
                "call_date": "2025-01-03"}]
    prices = {"ABC": [(date(2025, 1, 6), 100.0)], "SPY": [(date(2025, 1, 6), 50.0)]}
    row = build_forward_return_labels(signals, prices, "SPY", allow_unverified_timing=True)[0]
    assert row["forward_return_30d"] is None
    assert row["forward_excess_return_30d"] is None
    assert "insufficient_forward_price_history:30d" in row["warnings"]


def test_price_source_manifest_records_license_and_warns_when_missing():
    source = _returns_builder.build_price_source_manifest(
        Path("prices.csv"), "approved_vendor", "https://example.test/prices",
        "Internal research use is authorized", "2026-11-28T10:00:00-05:00", 42,
        "2026-11-29T00:00:00+00:00",
    )
    assert source["metadata_complete"] is True
    assert source["provider_name"] == "approved_vendor"
    assert source["licensing_notes"] == "Internal research use is authorized"
    assert source["collected_at"] == "2026-11-28T15:00:00+00:00"
    assert _returns_builder.build_price_source_manifest(
        Path("prices.csv"), "", None, "", None, 42, "2026-11-29T00:00:00+00:00"
    )["metadata_complete"] is False
    with pytest.raises(ValueError, match="timezone"):
        _returns_builder.build_price_source_manifest(
            Path("prices.csv"), "vendor", None, "research use", "2026-11-28T10:00:00",
            42, "2026-11-29T00:00:00+00:00",
        )


def test_local_csv_market_provider_normalizes_tickers_and_never_interpolates(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("ticker,date,adjusted_close\nabc,2025-01-07,11.5\nABC,2025-01-06,10\n",
                    encoding="utf-8")
    provider = LocalCSVMarketDataProvider(path)
    assert provider.row_count == 2
    assert provider.adjusted_close("AbC", date(2025, 1, 6)) == 10
    assert provider.adjusted_close("ABC", date(2025, 1, 5)) is None
    assert provider.prices["ABC"] == [(date(2025, 1, 6), 10.0),
                                       (date(2025, 1, 7), 11.5)]


@pytest.mark.parametrize("rows, message", [
    ("ticker,date,adjusted_close\nABC,2025-01-06,10\nABC,2025-01-06,11\n", "duplicate"),
    ("ticker,date,adjusted_close\nABC,2025-01-06,nan\n", "invalid"),
    ("ticker,date,close\nABC,2025-01-06,10\n", "must include"),
])
def test_local_csv_market_provider_rejects_bad_price_files(tmp_path, rows, message):
    path = tmp_path / "prices.csv"
    path.write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        LocalCSVMarketDataProvider(path)
