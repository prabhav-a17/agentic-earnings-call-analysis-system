"""Find the Q&A section of sourced calls and label operator, analyst, and executive speech for annotation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.agents.qa_labeling import ReplayLLM, review_markdown, run_labeling
from earnings_signal.agents.sourcing import PROVIDER_NAME
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AudioFile, Company, DataSource, EarningsCall
from earnings_signal.providers.llm import get_llm_provider


def transcribed_calls(sessions, ticker: str, processed_dir: Path) -> list[str]:
    with sessions() as db:
        rows = db.execute(select(EarningsCall.id, AudioFile.id).join(
            Company, EarningsCall.company_id == Company.id).join(
            AudioFile, AudioFile.call_id == EarningsCall.id).join(
            DataSource, AudioFile.data_source_id == DataSource.id).where(
            Company.ticker == ticker.upper(), DataSource.provider_name == PROVIDER_NAME).order_by(
            EarningsCall.call_date.desc())).all()
    calls = [call_id for call_id, audio_id in rows
             if (processed_dir / f"{call_id}_{audio_id[:12]}_whisper_full.json").is_file()]
    if not calls:
        raise ValueError(f"no transcribed sourced call for {ticker}")
    return calls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", action="append", default=[], help="Sourced call to label (repeatable)")
    parser.add_argument("--ticker", action="append", default=[], help="Label the newest transcribed call (repeatable)")
    parser.add_argument("--all-calls", action="store_true", help="With --ticker, label every transcribed call")
    parser.add_argument("--skip-existing", action="store_true", help="Skip calls that already have a labels file")
    parser.add_argument("--llm", action="store_true",
                        help="Use the configured LLM (needs an API key); the default is rules only, at no API cost")
    parser.add_argument("--min-seconds", type=float, default=8.0, help="Shortest executive interval to keep")
    parser.add_argument("--trim-seconds", type=float, default=1.0, help="Trimmed from both ends of each interval")
    parser.add_argument("--edge-segments", type=int, default=1,
                        help="Whisper segments dropped at each end of an executive run (they often straddle speakers)")
    parser.add_argument("--allow-disagreement", action="store_true",
                        help="Let intervals use LLM-executive segments the rules label differently")
    parser.add_argument("--replay", action="store_true",
                        help="Re-validate the LLM tool calls recorded in each call's existing labels file (no API call)")
    parser.add_argument("--dry-run", action="store_true", help="Print results; write no files or AgentRuns")
    args = parser.parse_args()
    if not args.call_id and not args.ticker:
        parser.error("give --call-id or --ticker")
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    processed, outputs = ROOT / "data/processed", ROOT / "data/outputs"
    llm = get_llm_provider(config.models.llm, config.models.llm_model) if args.llm else None
    if args.llm and llm is None:
        parser.error("--llm needs ANTHROPIC_API_KEY and an installed anthropic package")
    calls = args.call_id + [call_id for ticker in args.ticker
                            for call_id in transcribed_calls(sessions, ticker, processed)[:None if args.all_calls else 1]]
    if args.skip_existing:
        calls = [call_id for call_id in calls if not (processed / f"{call_id}_qa_labels_v1.json").is_file()]
    run_token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for call_id in calls:
        agent = llm
        if args.replay:
            previous = processed / f"{call_id}_qa_labels_v1.json"
            if not previous.is_file():
                raise FileNotFoundError(f"nothing to replay: {previous}")
            agent = ReplayLLM(json.loads(previous.read_text(encoding="utf-8")))
        print(f"[{call_id}] labeling ({'LLM ' + agent.model_version if agent else 'rules'})", flush=True)
        try:
            result = run_labeling(sessions, call_id, processed, ROOT / "data/raw/sourcing/feeds", agent, run_token,
                                  args.min_seconds, args.trim_seconds, record=not args.dry_run,
                                  edge_segments=args.edge_segments, require_agreement=not args.allow_disagreement)
        except Exception as exc:
            print(json.dumps({"call_id": call_id, "status": "failed", "error": str(exc)[:300]}), flush=True)
            continue
        roles = {}
        for row in result["segments"]:
            roles[row["role"]] = roles.get(row["role"], 0) + 1
        line = {"call_id": call_id, "status": result["status"], "decided_by": result["decided_by"],
                "qa_start": {key: (result["qa_start"] or {}).get(key) for key in ("method", "time", "segment_index")},
                "tool_calls": result["tool_calls"], "segment_roles": roles, "agreement": result["agreement"],
                "rejected_labels": len(result["rejected_labels"]),
                "intervals": len(result["intervals"]),
                "interval_seconds": round(sum(row["end_time"] - row["start_time"] for row in result["intervals"]), 1)}
        if not args.dry_run:
            labels_path = processed / f"{call_id}_qa_labels_v1.json"
            review_path = outputs / f"{call_id}_qa_review.md"
            labels_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            outputs.mkdir(parents=True, exist_ok=True)
            review_path.write_text(review_markdown(result), encoding="utf-8")
            line.update(labels_path=str(labels_path), review_path=str(review_path))
        print(json.dumps(line, indent=2), flush=True)
    if args.dry_run:
        print("dry run: no files or AgentRuns written")


if __name__ == "__main__":
    main()
