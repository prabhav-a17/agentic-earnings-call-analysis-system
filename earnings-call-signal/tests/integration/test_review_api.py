import time
from pathlib import Path

from fastapi.testclient import TestClient

from earnings_signal.api import review_routes
from earnings_signal.api.review_app import app
from earnings_signal.review.evasiveness import ExchangeScorer
from earnings_signal.review.library import ScoredCall, assemble, pair_call_text, score_paired, write_reports


SAMPLE = (Path(__file__).resolve().parents[1] / "fixtures/factset_style_sample.txt").read_text(encoding="utf-8")
UPLOAD_TXT = """Jordan Lee (CFO): Revenue was a record this quarter.
Operator: We will now begin the question and answer session.
Sam Rivera (Analyst): Can you quantify how much gross margin improves next quarter?
Jordan Lee (CFO): We expect gross margin of about 72% next quarter, up about 100 basis points.
Pat Chen (Analyst): What revenue do you expect from China next year?
Alex Morgan (CEO): We don't guide beyond the current quarter, but demand is strong everywhere.
"""


def _library(tmp_path):
    meta = {"call_id": "acme-fy2026q3", "company": "Acme Devices", "ticker": "ACME", "fiscal_quarter": "FY2026Q3",
            "call_date": "2026-08-01", "period_label": None, "source_url": None}
    paired = pair_call_text(meta, SAMPLE, "application/pdf")
    exchanges = score_paired(paired, ExchangeScorer(None, "Acme Devices", "ACME"), tmp_path)
    reports = assemble([ScoredCall(meta, exchanges, paired.participants, paired.transcript_format)], None)
    write_reports(reports, tmp_path)


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(review_routes, "REVIEW_DIR", tmp_path)
    monkeypatch.setattr(review_routes, "UPLOAD_DIR", tmp_path / "raw_uploads")
    monkeypatch.setattr(review_routes, "EVALUATION_JSON", tmp_path / "agreement.json")
    monkeypatch.setattr(review_routes, "MARKET_CSV", tmp_path / "none.csv")
    monkeypatch.setattr(review_routes, "ollama_status", lambda model="x": {"running": False, "model_available": False,
                                                                            "host": "test"})
    return TestClient(app)


def test_page_assets_and_library(tmp_path, monkeypatch):
    _library(tmp_path)
    client = _client(tmp_path, monkeypatch)
    assert client.get("/review").status_code == 200
    assert "Review Copilot" in client.get("/review").text
    assert client.get("/review/assets/review.js").status_code == 200
    assert client.get("/review/assets/secrets.env").status_code == 404
    assert client.get("/", follow_redirects=False).status_code in (302, 307)
    calls = client.get("/api/review/calls").json()["calls"]
    assert [c["call_id"] for c in calls] == ["acme-fy2026q3"]
    review = client.get("/api/review/calls/acme-fy2026q3").json()
    assert review["schema_version"] == "call-review-v1" and review["summary"]["questions"] == 4
    assert client.get("/api/review/calls/..%2Fsecret").status_code == 404
    assert client.get("/api/review/evaluation").json() == {"available": False}
    status = client.get("/api/review/status").json()
    assert status["library_calls"] == 1 and status["ollama"]["running"] is False


def test_upload_runs_in_the_background_and_uses_library_history(tmp_path, monkeypatch):
    _library(tmp_path)
    client = _client(tmp_path, monkeypatch)
    response = client.post("/api/review/analyze",
                           files={"file": ("call.txt", UPLOAD_TXT.encode(), "text/plain")},
                           data={"company": "Acme Devices", "ticker": "acme", "fiscal_quarter": "FY2026Q4",
                                 "call_date": "2026-11-01", "use_model": "true"})
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    for _ in range(100):
        job = client.get(f"/api/review/jobs/{job_id}").json()
        if job["status"] in {"done", "error"}:
            break
        time.sleep(0.05)
    assert job["status"] == "done", job
    assert "keyword rules" in (job["note"] or "")
    review = client.get(f"/api/review/calls/{job['call_id']}").json()
    assert review["origin"] == "upload" and review["summary"]["questions"] == 2
    assert review["provenance"]["library_calls_used_for_history"] == ["acme-fy2026q3"]
    assert [c["call_id"] for c in review["pressure_calls"]] == ["acme-fy2026q3", job["call_id"]]
    origins = {c["call_id"]: c["origin"] for c in client.get("/api/review/calls").json()["calls"]}
    assert origins[job["call_id"]] == "upload"


def _upload_and_wait(client, data):
    response = client.post("/api/review/analyze", files={"file": ("call.txt", UPLOAD_TXT.encode(), "text/plain")}, data=data)
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    for _ in range(100):
        job = client.get(f"/api/review/jobs/{job_id}").json()
        if job["status"] in {"done", "error"}:
            return job
        time.sleep(0.05)
    raise AssertionError("upload did not finish")


def test_a_second_upload_for_a_new_ticker_is_compared_with_the_first(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    base = {"company": "Widget Co", "ticker": "WDGT", "use_model": "false"}
    first = _upload_and_wait(client, {**base, "fiscal_quarter": "FY2026Q1", "call_date": "2026-02-01"})
    second = _upload_and_wait(client, {**base, "fiscal_quarter": "FY2026Q2", "call_date": "2026-05-01"})
    assert first["status"] == "done" and second["status"] == "done", (first, second)
    review = client.get(f"/api/review/calls/{second['call_id']}").json()
    assert review["provenance"]["library_calls_used_for_history"] == [first["call_id"]]
    assert [c["call_id"] for c in review["pressure_calls"]] == [first["call_id"], second["call_id"]]
    tickers = {c["ticker"] for c in client.get("/api/review/calls").json()["calls"]}
    assert tickers == {"WDGT"}


def test_upload_validation(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    base = {"company": "Acme", "ticker": "ACME", "fiscal_quarter": "FY2026Q4", "call_date": "2026-11-01"}
    bad_type = client.post("/api/review/analyze", files={"file": ("x.exe", b"MZ", "application/octet-stream")}, data=base)
    assert bad_type.status_code == 400
    fake_pdf = client.post("/api/review/analyze", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}, data=base)
    assert fake_pdf.status_code == 400
    bad_date = client.post("/api/review/analyze", files={"file": ("x.txt", b"a: b", "text/plain")},
                           data={**base, "call_date": "yesterday"})
    assert bad_date.status_code == 400
    assert client.get("/api/review/jobs/nope").status_code == 404


def test_react_front_end_is_served_with_deep_links_and_no_traversal(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    index = client.get("/app/")
    assert index.status_code == 200 and '<div id="root">' in index.text
    deep = client.get("/app/calls/nvda-fy2027q3-20261117")
    assert deep.status_code == 200 and '<div id="root">' in deep.text
    asset = next((review_routes.APP_DIR / "assets").glob("*.js")).name
    assert client.get(f"/app/assets/{asset}").status_code == 200
    assert client.get("/app/assets/missing.js").status_code == 404
    assert "[project]" not in client.get("/app/..%2F..%2F..%2F..%2Fpyproject.toml").text
    assert client.get("/", follow_redirects=False).headers["location"] == "/app/"
    calls = client.get("/api/review/calls").json()["calls"]
    assert calls == [] or {"answered", "partial", "deflected"} <= set(calls[0])
