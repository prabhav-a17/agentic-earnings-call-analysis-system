"""Run local Whisper on downloaded calls that have no transcript yet, newest calls per company first."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.agents.sourcing import record_run
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AudioFile, Company, EarningsCall


def pending_calls(sessions, processed: Path, tickers: set[str], call_ids: set[str]) -> list[dict]:
    rows = []
    with sessions() as db:
        for audio in db.scalars(select(AudioFile)).all():
            call = db.get(EarningsCall, audio.call_id)
            company = db.get(Company, call.company_id)
            metrics = audio.quality_metrics or {}
            standard = Path(metrics.get("standardized_path", ""))
            if (tickers and company.ticker not in tickers) or (call_ids and call.id not in call_ids):
                continue
            if metrics.get("status") != "ok" or not standard.is_file():
                continue
            output = processed / f"{call.id}_{audio.id[:12]}_whisper_full.json"
            if not output.exists():
                rows.append({"call_id": call.id, "ticker": company.ticker, "call_date": call.call_date,
                             "standard": standard, "output": output,
                             "minutes": float(metrics.get("duration_seconds") or 0) / 60})
    by_company = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["call_date"], reverse=True):
        by_company[row["ticker"]].append(row)
    ordered = []
    while any(by_company.values()):
        for ticker in sorted(by_company):
            if by_company[ticker]:
                ordered.append(by_company[ticker].pop(0))
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", action="append", default=[], help="Limit to these tickers (repeatable)")
    parser.add_argument("--call-id", action="append", default=[], help="Limit to these calls (repeatable)")
    parser.add_argument("--limit", type=int, help="Transcribe at most N calls")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true", help="Only list the calls in the order they would run")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    calls = pending_calls(sessions, ROOT / "data/processed", {t.upper() for t in args.ticker}, set(args.call_id))
    calls = calls[:args.limit] if args.limit else calls
    if args.dry_run:
        for row in calls:
            print(f"{row['call_id']}  {row['minutes']:.1f} min")
        print(f"{len(calls)} calls, {sum(row['minutes'] for row in calls):.0f} audio minutes")
        return
    from earnings_signal.transcription.adapters import WhisperAdapter
    transcriber = WhisperAdapter(ROOT / "data/models/base.pt", device=args.device)
    run_token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for number, row in enumerate(calls, start=1):
        started, clock = datetime.now(timezone.utc), time.monotonic()
        try:
            result = transcriber.transcribe(row["standard"], row["call_id"])
            row["output"].write_text(result.model_dump_json(indent=2), encoding="utf-8")
            status, error = "completed", None
        except Exception as exc:
            status, error = "failed", str(exc)
        elapsed = time.monotonic() - clock
        record_run(sessions, row["call_id"], "sourcing_transcription", "whisper_base", run_token, 1, status,
                   started, [str(row["standard"])], [str(row["output"])] if status == "completed" else [],
                   error=error)
        print(json.dumps({"n": number, "of": len(calls), "call_id": row["call_id"], "status": status,
                          "audio_minutes": round(row["minutes"], 1), "seconds": round(elapsed, 1),
                          "realtime_factor": round(elapsed / 60 / row["minutes"], 3) if row["minutes"] else None,
                          "error": error}), flush=True)


if __name__ == "__main__":
    main()
