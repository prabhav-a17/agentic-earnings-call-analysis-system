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
        "c-ok,NVDA,FY2024Q2,verified,2023-08-23T17:00:00-04:00,2023-08-24T03:12:00+00:00\n"
        "c-date,NVDA,FY2024Q3,verified,2023-11-21T17:00:00-05:00,2023-11-21T00:00:00+00:00\n"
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
    assert ok["timing_status"] == "eligible" and ok["availability_basis"] == "publisher_reported_replay"
    assert ok["anchor_close_date"] == "2023-08-23" and ok["entry_close_date"] == "2023-08-24"
    i = days.index(date(2023, 8, 24))
    assert float(ok["forward_return_1d"]) == (101 + i) / (100 + i) - 1
    assert ok["forward_excess_return_5d"] != "" and ok["signal_available_at"].startswith("2023-08-24T09:12")
    assert rows["c-date"]["timing_status"] == "ineligible" and rows["c-date"]["forward_return_1d"] == ""
    assert "date_only_publisher_timestamp" in rows["c-date"]["warnings"]
    assert rows["c-bad"]["timing_status"] == "excluded" and rows["c-bad"]["forward_return_1d"] == ""
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert manifest["timing_status_counts"] == {"eligible": 1, "excluded": 1, "ineligible": 1}
    assert manifest["license_note_complete"] is False

    evidence = tmp_path / "evidence.csv"
    evidence.write_text("call_id,recording_duration_seconds,recording_duration_source\nc-date,3900,audio_files\n")
    review.write_text(review.read_text().replace("verified_call_at_et,podcast_published_at_utc",
                                                 "verified_call_at_et,podcast_published_at_utc,public_webcast_source_url")
                      .replace("T00:00:00+00:00\n", "T00:00:00+00:00,https://example.test/webcast\n"))
    subprocess.run([sys.executable, str(ROOT / "scripts/build_call_returns.py"), "--prices-csv", str(prices),
                    "--source", str(source), "--call-review", str(review), "--output", str(out),
                    "--timing-evidence", str(evidence)], check=True, capture_output=True)
    rows = {row["call_id"]: row for row in csv.DictReader(out.open())}
    assert rows["c-date"]["timing_status"] == "eligible"
    assert rows["c-date"]["availability_basis"] == "public_live_webcast_ended"
