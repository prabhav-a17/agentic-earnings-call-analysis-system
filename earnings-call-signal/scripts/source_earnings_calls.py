"""Find, judge, download, and quality-check public earnings-call replay feeds for one or more companies."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.agents.podscan_import import CurlFetcher
from earnings_signal.agents.sourcing import MAX_TOOL_CALLS, import_company, search_company
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.providers.llm import get_llm_provider


def parse_target(value: str) -> tuple[str, str]:
    ticker, _, name = value.partition(":")
    ticker = ticker.strip().upper()
    if not ticker.replace(".", "").replace("-", "").isalnum() or len(ticker) > 10:
        raise argparse.ArgumentTypeError(f"invalid ticker: {value}")
    return ticker, name.strip() or ticker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", type=parse_target, metavar="TICKER[:Company name]",
                        help='e.g. KO:Coca-Cola JPM:"JPMorgan Chase"')
    parser.add_argument("--max-calls", type=int, default=6, help="Most recent calls to select per company")
    parser.add_argument("--dry-run", action="store_true", help="Only print candidates and decisions")
    parser.add_argument("--transcribe-all", action="store_true", help="Run Whisper on every downloaded call")
    parser.add_argument("--skip-transcription", action="store_true", help="Do not run Whisper at all")
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 20:
        parser.error("--max-calls must be between 1 and 20")
    config = load_config(ROOT / "configs/signal_config.yaml")
    llm = get_llm_provider(config.models.llm, config.models.llm_model)
    fetcher = CurlFetcher()
    base = ROOT / "data/raw/sourcing"
    started = datetime.now(timezone.utc)
    run_token = started.strftime("%Y%m%dT%H%M%SZ")
    sessions = transcriber = None
    transcription_note = "dry run" if args.dry_run else "skipped by --skip-transcription"
    if not args.dry_run:
        url = config.paths.database_url
        if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
            url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
        engine = create_db_engine(url)
        create_schema(engine)
        sessions = session_factory(engine)
        if not args.skip_transcription:
            model = ROOT / "data/models/base.pt"
            if model.is_file():
                from earnings_signal.transcription.adapters import WhisperAdapter
                transcriber = WhisperAdapter(model)
                transcription_note = "all calls" if args.transcribe_all else "newest call per company"
            else:
                transcription_note = "Whisper model missing; run scripts/download_whisper_model.py"
    companies = []
    for ticker, company in args.targets:
        print(f"[{ticker}] searching ({'LLM ' + llm.model_version if llm else 'rules'})", flush=True)
        try:
            result = search_company(company, ticker, fetcher, base / ".work", args.max_calls, llm, args.dry_run)
        except Exception as exc:
            companies.append({"ticker": ticker, "company": company, "error": str(exc)[:500]})
            continue
        print(f"[{ticker}] {result['status']}: {result['tool_calls']} tool calls, {result['feeds_read']} feeds read, "
              f"{len(result['accepted_feeds'])} accepted, {len(result['rejected_feeds'])} rejected, "
              f"{len(result['skipped_unread_feeds'])} skipped unread", flush=True)
        raw_feeds = result.pop("_raw_feeds")
        if not args.dry_run:
            for row in result["accepted_feeds"]:
                feed = raw_feeds[row["feed_url"]]
                snapshot = base / "feeds" / f"{ticker.lower()}_{sha256(feed).hexdigest()[:12]}.xml"
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                if not snapshot.exists():
                    snapshot.write_bytes(feed)
                row["snapshot_path"] = str(snapshot)
            print(f"[{ticker}] downloading {len(result['selected_episodes'])} episodes", flush=True)
            result["downloads"] = import_company(
                sessions, result, base / "audio", ROOT / "data/processed", ROOT / "data/outputs", fetcher,
                config.audio, run_token, config.processing.max_retries, transcriber, args.transcribe_all)
        companies.append(result)
    if args.dry_run:
        usable = [row["ticker"] for row in companies if row.get("selected_episodes")]
    else:
        usable = [row["ticker"] for row in companies if any(
            record.get("quality", {}).get("status") == "ok" and record["quality"]["call_length_ok"]
            for record in row.get("downloads", []))]
    summary = {
        "agent": "earnings_call_sourcing", "started_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "mode": "dry_run" if args.dry_run else "download",
        "decision_maker": f"llm:{llm.model_version}" if llm else "rules (no API key)",
        "max_calls": args.max_calls, "tool_call_budget": MAX_TOOL_CALLS, "transcription": transcription_note,
        "tickers_tried": [ticker for ticker, _ in args.targets], "usable_tickers": usable,
        "note": ("Search, feed-reading and judgement steps for feeds with no imported call are recorded only "
                 "in this file; AgentRun rows exist for steps tied to an imported EarningsCall."),
        "companies": companies,
    }
    text = json.dumps(summary, indent=2, default=str)
    if args.dry_run:
        print(text)
        return
    path = ROOT / "data/outputs" / f"sourcing_summary_{run_token}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(json.dumps({"usable_tickers": usable, "tickers_tried": summary["tickers_tried"],
                      "summary_path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
