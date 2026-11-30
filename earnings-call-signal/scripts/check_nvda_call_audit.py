"""Check NVIDIA call audit files and optionally reconcile five pilot SQLite records."""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
PILOT = {"FY2026Q3", "FY2026Q4", "FY2027Q1", "FY2027Q2", "FY2027Q3"}


def utc(value):
    # The older SQLite schema serializes UTC datetimes without an offset.
    stamp = datetime.fromisoformat(value)
    return stamp.replace(tzinfo=stamp.tzinfo or timezone.utc).astimezone(timezone.utc)


def normalize_hash(value):
    return (value or "").lower().removeprefix("sha256:")


def check_db(path, pilot):
    if not path.is_file():
        raise ValueError(f"SQLite file does not exist: {path}")
    reports = []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        for audit in pilot:
            call_id = audit["call_id"]
            call = conn.execute(
                "SELECT fiscal_quarter, call_date FROM earnings_calls WHERE id=?", (call_id,)
            ).fetchone()
            report = {"call_id": call_id, "issues": []}
            reports.append(report)
            if call is None:
                report["issues"].append("call_missing")
                continue
            actual, official = utc(call["call_date"]), utc(audit["verified_call_at_et"])
            report.update(database_call_at_utc=actual.isoformat(),
                          official_call_at_utc=official.isoformat())
            if call["fiscal_quarter"] != audit["fiscal_quarter"]:
                report["issues"].append("fiscal_quarter_mismatch")
            if actual != official:
                report["issues"].append("database_call_timestamp_differs")
            sources = conn.execute(
                "SELECT d.source_url, d.content_hash, d.collected_at "
                "FROM audio_files a JOIN data_sources d ON d.id=a.data_source_id "
                "WHERE a.call_id=? AND d.call_id=?", (call_id, call_id)
            ).fetchall()
            expected_hash = normalize_hash(audit.get("project_audio_sha256"))
            matched = [s for s in sources if
                       (normalize_hash(s["content_hash"]) == expected_hash if expected_hash
                        else s["source_url"] == audit["audio_url"])]
            if len(matched) != 1:
                report["issues"].append("audio_source_missing_or_ambiguous")
                continue
            source = matched[0]
            report["audio_match_basis"] = "project_manifest_sha256" if expected_hash else "source_url"
            report["database_audio_sha256"] = normalize_hash(source["content_hash"])
            if not source["collected_at"]:
                report["issues"].append("audio_collection_timestamp_missing")
                continue
            collected = utc(source["collected_at"])
            report["audio_collected_at_utc"] = collected.isoformat()
            report["source_import_postdates_call"] = collected > official
            recorded = audit.get("recorded_audio_collected_at_utc")
            if recorded and collected != utc(recorded):
                report["issues"].append("collection_timestamp_differs_from_audit")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="Optional populated project SQLite database (read-only)")
    args = parser.parse_args()
    required = ("data/reference/call_metadata_review.csv",
                "data/reference/market_data_source.template.json",
                "scripts/prepare_nvda_research_returns.py", "MARKET_DATA_HANDOFF.md")
    try:
        for filename in required:
            if not (ROOT / filename).is_file():
                raise ValueError(f"Missing package file: {filename}")
        with (ROOT / required[0]).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len({r["rss_guid"] for r in rows}) != len(rows):
            raise ValueError("Repeated RSS ID in the audit.")
        for r in rows:
            if not r["official_source_url"].startswith("https://"):
                raise ValueError(f"Missing source URL: {r['call_id']}")
            for field in ("verified_call_at_et", "podcast_published_at_utc",
                          "rss_snapshot_collected_at_utc"):
                if datetime.fromisoformat(r[field]).utcoffset() is None:
                    raise ValueError(f"Missing timezone for {field}: {r['call_id']}")
        pilot = [r for r in rows if r["fiscal_quarter"] in PILOT and r["status"] == "verified"]
        if len(pilot) != len(PILOT) or {r["fiscal_quarter"] for r in pilot} != PILOT:
            raise ValueError("Expected one verified record per pilot quarter.")
        wrong = [r for r in rows if r["fiscal_quarter"] == "FY2020Q2"]
        if len(wrong) != 1 or wrong[0]["status"] != "wrong_recording":
            raise ValueError("FY2020 Q2 is missing its wrong-recording flag.")
        report = {"package_files": "ok", "audit_rows": len(rows), "pilot_calls": len(pilot),
                  "audit_status_counts": dict(Counter(r["status"] for r in rows)),
                  "sqlite": "not_checked"}
        if args.db:
            results = check_db(args.db, pilot)
            report["sqlite"] = "issues_found" if any(r["issues"] for r in results) else "ok"
            report["database_pilot_calls"] = results
        print(json.dumps(report, indent=2))
        return int(report["sqlite"] == "issues_found")
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"Check failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
