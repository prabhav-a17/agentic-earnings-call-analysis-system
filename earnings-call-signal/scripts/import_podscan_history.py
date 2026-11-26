"""Discover and optionally import all older NVIDIA earnings-call MP3s from Podscan's public RSS link."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.agents.podscan_import import CurlFetcher, discover_episodes, fetch_feed
from earnings_signal.agents.podscan_import import run_import_agent
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import EarningsCall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feed-file", help="Previously saved RSS XML; skips network discovery")
    parser.add_argument("--before-call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--download", action="store_true", help="Download all older MP3s; default is a dry run")
    parser.add_argument("--limit", type=int, help="Process at most this many episodes (pilot only)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions() as db:
        target = db.get(EarningsCall, args.before_call_id)
        if target is None:
            raise ValueError("target call must be imported before historical discovery")
        cutoff = target.call_date.replace(tzinfo=timezone.utc) if target.call_date.tzinfo is None else target.call_date
    fetcher = CurlFetcher()
    if args.feed_file:
        feed = Path(args.feed_file).read_bytes()
    else:
        feed = fetch_feed(fetcher, ROOT / "data/raw/podscan/nvda_feed.xml")
    episodes = discover_episodes(feed, cutoff)
    selected = episodes[:args.limit] if args.limit else episodes
    summary = {
        "podcast": "NVIDIA Corp Earnings Call Podcast ($NVDA)",
        "feed_sha256": sha256(feed).hexdigest(),
        "target_call_id": args.before_call_id,
        "older_episodes": len(episodes),
        "selected": len(selected),
        "duplicate_quarters": sum(item.duplicate_quarter for item in episodes),
        "date_anomalies": sum(item.date_anomaly for item in episodes),
        "known_bytes": sum(item.feed_length or 0 for item in selected),
        "unknown_lengths": sum(item.feed_length is None for item in selected),
        "mode": "download" if args.download else "dry_run",
    }
    if args.download:
        records = []
        for index, episode in enumerate(selected, 1):
            record = run_import_agent(sessions, episode, ROOT / "data/raw/podscan/audio",
                                      fetcher, config.processing.max_retries)
            records.append(record)
            print(f"[{index}/{len(selected)}] {episode.fiscal_quarter} {record['status']} "
                  f"{record['bytes'] / 1_000_000:.1f} MB", flush=True)
        summary["downloaded"] = sum(row["status"] == "downloaded" for row in records)
        summary["already_present"] = sum(row["status"] == "already_present" for row in records)
        summary["downloaded_bytes"] = sum(row["bytes"] for row in records)
        artifact = ROOT / "data/processed" / f"podscan_nvda_import_{sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:12]}.json"
        artifact.parent.mkdir(parents=True, exist_ok=True)
        if not artifact.exists():
            artifact.write_text(json.dumps({"summary": summary, "episodes": records}, indent=2), encoding="utf-8")
        summary["artifact_path"] = str(artifact)
    else:
        summary["episodes"] = [{"quarter": item.fiscal_quarter,
                                "date": item.published_at.isoformat(),
                                "guid": item.guid,
                                "feed_length": item.feed_length,
                                "duplicate_quarter": item.duplicate_quarter}
                               | {"date_anomaly": item.date_anomaly}
                               for item in selected]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
