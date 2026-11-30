"""Copy real voice measures from the audio pipeline's database into the trader brief.

Until this runs, the brief shows labeled sample voice values. With the call database and the
standardized recordings in data/processed (or pass their locations), run:

    python scripts/export_brief_voice.py
    python scripts/export_brief_voice.py --db /path/to/earnings_signal.db --audio-dir /path/to/processed

It writes data/processed/brief_voice/<call_id>.json for every reviewed call the database has aligned
Q&A audio for; the brief picks it up on the next page load and plays each answer's clip.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.brief.builder import load_reviews  # noqa: E402
from earnings_signal.brief.voice_db import write_exports  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(ROOT / "data/processed/earnings_signal.db"))
    parser.add_argument("--audio-dir", default=str(ROOT / "data/processed"))
    args = parser.parse_args()
    db = Path(args.db)
    if not db.is_file():
        print(f"No database at {db}. Copy the audio pipeline's earnings_signal.db there or pass --db.")
        return 1
    results = write_exports(load_reviews(), db, Path(args.audio_dir))
    for call_id, matched, total in results:
        print(f"{call_id}: {matched} of {total} answers matched to recorded answers")
    print(f"Done. {len(results)} call(s) now use real voice measures." if results else
          "The database has no aligned Q&A audio for the reviewed calls.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
