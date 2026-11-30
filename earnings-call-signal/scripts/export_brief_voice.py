"""Copy real voice measures from the audio pipeline's database into the trader brief.

Until this runs, the brief shows labeled sample voice values. After the audio pipeline has
processed a call (Prabhav's database and recordings are in place), run:

    python scripts/export_brief_voice.py                 # every reviewed call the database knows
    python scripts/export_brief_voice.py --call-id nvda-fy2027q3-20261117

It writes data/processed/brief_voice/<call_id>.json; the brief picks it up on the next page load.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.brief.builder import load_reviews  # noqa: E402
from earnings_signal.brief.voice_export import match_answers, write_export  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--call-id", action="append", default=[])
    args = parser.parse_args()

    from earnings_signal.api.app import ROOT as APP_ROOT, Sessions, config  # opens the configured database
    from earnings_signal.api.callroom import build_callroom_report

    reviews = {r["call_id"]: r for r in load_reviews()}
    wanted = args.call_id or sorted(reviews)
    exported = 0
    with Sessions() as db:
        for call_id in wanted:
            review = reviews.get(call_id)
            if review is None:
                print(f"{call_id}: no Review Copilot review, skipped")
                continue
            try:
                report = build_callroom_report(db, call_id, APP_ROOT, config.models.linguistic)
            except LookupError:
                print(f"{call_id}: not in the audio database yet")
                continue
            matches = match_answers(review["exchanges"], report)
            path = write_export(call_id, matches)
            exported += bool(matches)
            print(f"{call_id}: {len(matches)} of {len(review['exchanges'])} answers matched -> {path}")
    print(f"Done. {exported} call(s) now use real voice measures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
