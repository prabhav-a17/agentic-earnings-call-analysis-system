"""Ticker-in, reviewable earnings-call discovery and processing workflow.

Example: python scripts/run_ticker_agent.py NVDA --max-calls 6 --transcribe-all

The sourcing stage uses public podcast feeds and may download audio. Network access
is performed only when this command is run. Source coverage is incomplete by nature.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import Company, EarningsCall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", help="public company ticker, e.g. NVDA")
    parser.add_argument("--company-name", help="company name for source discovery; defaults to ticker")
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--transcribe-all", action="store_true",
                        help="run local Whisper on every downloaded call; requires the model file")
    parser.add_argument("--dry-run", action="store_true", help="discover likely feeds without downloading")
    parser.add_argument("--skip-processing", action="store_true",
                        help="stop after source discovery/download/transcription")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    ticker = args.ticker.strip().upper()
    if not ticker.replace(".", "").replace("-", "").isalnum() or len(ticker) > 10:
        parser.error("invalid ticker")
    if not 1 <= args.max_calls <= 20:
        parser.error("--max-calls must be between 1 and 20")
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ")
    record = {"agent": "ticker_earnings_research", "run_id": run_id, "ticker": ticker,
              "started_at": started.isoformat(), "status": "running", "steps": [],
              "outputs": [], "warnings": [
                  "source discovery uses public podcast feeds and may miss calls",
                  "speaker roles and transcript alignment require human review",
                  "factual claims are only verifiable against cited source material"]}
    sourcing = [args.python, "scripts/source_earnings_calls.py", f"{ticker}:{args.company_name or ticker}",
                "--max-calls", str(args.max_calls)]
    if args.dry_run:
        sourcing.append("--dry-run")
    elif args.transcribe_all:
        sourcing.append("--transcribe-all")
    result = subprocess.run(sourcing, cwd=ROOT, capture_output=True, text=True, check=False)
    record["steps"].append({"name": "discover_and_import_calls", "command": sourcing,
                            "return_code": result.returncode,
                            "stdout_tail": result.stdout[-8000:], "stderr_tail": result.stderr[-3000:] or None})
    if result.returncode != 0:
        record.update(status="failed", failure="source discovery/import failed")
    elif args.dry_run or args.skip_processing:
        record["status"] = "completed" if args.dry_run else "partially_completed"
    else:
        config = load_config(ROOT / "configs/signal_config.yaml")
        db_url = config.paths.database_url
        if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
            db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
        engine = create_db_engine(db_url)
        create_schema(engine)
        with session_factory(engine)() as db:
            calls = db.execute(select(EarningsCall.id).join(Company, EarningsCall.company_id == Company.id)
                               .where(Company.ticker == ticker).order_by(EarningsCall.call_date.desc())
                               .limit(args.max_calls)).scalars().all()
        if not calls:
            record.update(status="failed", failure="no calls were imported for this ticker")
        else:
            command = [args.python, "scripts/run_research_pipeline.py", "--process-calls"]
            for call_id in calls:
                command.extend(["--call-id", call_id])
            if args.transcribe_all:
                command.append("--transcribe")
            processed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            record["steps"].append({"name": "audio_transcript_features_and_review_artifacts",
                                    "command": command, "call_ids": calls,
                                    "return_code": processed.returncode,
                                    "stdout_tail": processed.stdout[-8000:],
                                    "stderr_tail": processed.stderr[-3000:] or None})
            record["status"] = "completed" if processed.returncode == 0 else "partially_completed"
            record["call_ids"] = calls
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    out = ROOT / "data/outputs" / f"ticker_agent_{ticker.lower()}_{run_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["run_manifest"] = str(out)
    print(json.dumps(record, indent=2))
    if record["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
