import csv
import json
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_per_call_returns_from_review_and_prices(tmp_path):
    days, day = [], date(2023, 8, 1)
    while day <= date(2023, 12, 31):
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    prices = tmp_path / "prices.csv"
    with prices.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ticker", "date", "adjusted_close"])
        for i, d in enumerate(days):
            writer.writerow(["NVDA", d.isoformat(), 100 + i])
            writer.writerow(["SPY", d.isoformat(), 400 + i])
    review = tmp_path / "review.csv"
    review.write_text(
        "call_id,ticker,fiscal_quarter,status,verified_call_at_et,podcast_published_at_utc\n"
        "c-ok,NVDA,FY2024Q2,verified,2023-08-23T17:00:00-04:00,2023-08-23T21:00:00+00:00\n"
        "c-bad,NVDA,FY2020Q2,wrong_recording,2019-08-15T17:30:00-04:00,2020-06-16T10:00:00+00:00\n",
        encoding="utf-8")
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"provider": "test", "authorized_use_and_sharing_notes": "pending"}))
    out = tmp_path / "call_returns.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_call_returns.py"), "--prices-csv", str(prices),
                    "--source", str(source), "--call-review", str(review), "--output", str(out)],
                   check=True, capture_output=True)
    rows = {row["call_id"]: row for row in csv.DictReader(out.open())}
    ok = rows["c-ok"]
    assert ok["reaction_window_start"] == "2023-08-23" and ok["return_window_start"] == "2023-08-24"
    assert float(ok["forward_return_1d"]) == (100 + days.index(date(2023, 8, 24))) / (100 + days.index(date(2023, 8, 23))) - 1
    assert ok["forward_excess_return_5d"] != ""
    assert rows["c-bad"]["forward_return_1d"] == ""
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["excluded_calls"] == ["c-bad"] and manifest["license_note_complete"] is False
