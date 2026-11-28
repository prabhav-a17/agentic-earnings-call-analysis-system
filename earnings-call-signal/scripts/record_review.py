"""Append a human decision for a stored signal and write its audit event."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AuditLog, HumanReview, Signal


DECISIONS = {"approved", "modified", "rejected", "needs_more_evidence", "insufficient_data"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal-id", required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--decision", required=True, choices=sorted(DECISIONS))
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    create_schema(engine)
    sessions = session_factory(engine)
    review_id = str(uuid4())
    now = datetime.now(timezone.utc)
    with sessions.begin() as db:
        signal = db.get(Signal, args.signal_id)
        if signal is None:
            raise ValueError(f"signal not found: {args.signal_id}")
        previous = signal.review_status
        signal.review_status = args.decision
        db.add(HumanReview(id=review_id, signal_id=signal.id, reviewer=args.reviewer,
                           decision=args.decision, notes=args.notes or None, reviewed_at=now))
        db.add(AuditLog(id=str(uuid4()), call_id=signal.call_id, actor=args.reviewer,
                        action="signal_review_recorded", entity_type="signal", entity_id=signal.id,
                        details={"review_id": review_id, "previous_status": previous,
                                 "decision": args.decision, "notes": args.notes}))
    print(f"Recorded {args.decision} review {review_id} for {args.signal_id}")


if __name__ == "__main__":
    main()
