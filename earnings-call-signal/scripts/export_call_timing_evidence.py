"""Export each call's timing evidence from the project database to a CSV.

  python scripts/export_call_timing_evidence.py [--output data/processed/call_timing_evidence.csv]

Columns: recording duration, feed publication time, project import time and
signal-ready time, each with its source (see validation/timing_db.py). The file
holds no audio, transcripts or market data. Give it to build_call_returns.py with
--timing-evidence so calls whose public availability needs a measured call end can
be assessed.
"""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import EarningsCall
from earnings_signal.validation.timing import EVIDENCE_COLUMNS
from earnings_signal.validation.timing_db import evidence_from_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/call_timing_evidence.csv")
    parser.add_argument("--database-url")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = args.database_url or config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    with session_factory(engine)() as db:
        call_ids = sorted(db.scalars(select(EarningsCall.id)).all())
        evidence = evidence_from_database(db, call_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVIDENCE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(evidence[call_id] for call_id in call_ids)
    with_duration = sum(bool(row.get("recording_duration_seconds")) for row in evidence.values())
    print(f"wrote {len(call_ids)} calls ({with_duration} with a recording duration) to {args.output}")


if __name__ == "__main__":
    main()
