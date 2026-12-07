"""Write the local Llama notes for a company's calls ahead of time, so the demo never waits.

    ollama pull llama3.1:8b                      # once
    python scripts/warm_brief_notes.py NVDA      # latest call
    python scripts/warm_brief_notes.py NVDA --all-calls

Notes are cached in data/processed/brief/notes_cache.jsonl. Without Ollama the page still works
and shows the plain template sentences instead.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.brief.builder import build_brief  # noqa: E402
from earnings_signal.brief.notes import NOTE_MODEL, notes_for  # noqa: E402
from earnings_signal.providers.ollama import ollama_pull, ollama_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ticker")
    parser.add_argument("--all-calls", action="store_true")
    parser.add_argument("--model", default=NOTE_MODEL)
    args = parser.parse_args()

    status = ollama_status(args.model)
    if not status["running"]:
        print("Ollama is not running. Start it with `ollama serve` in another terminal, then run this again.")
        return 1
    if not status["model_available"]:
        print(f"Downloading {args.model} (one time)...")
        ollama_pull(args.model)

    latest = build_brief(args.ticker)
    call_ids = [c["call_id"] for c in latest["calls"]] if args.all_calls else [latest["call"]["call_id"]]
    for call_id in call_ids:
        brief = build_brief(args.ticker, call_id)
        scopes = [(f"answer #{x['order']}", x["measures"], x["speaker"]) for x in brief["exchanges"]]
        scopes += [(f"executive {c['name']}", c["measures"], c["name"]) for c in brief["executive_cards"]]
        print(f"{call_id}: {len(scopes)} groups of notes")
        for label, comparisons, speaker in scopes:
            started = time.monotonic()
            result = notes_for(comparisons, speaker, model=args.model)
            checked = result.get("checked") or {}
            extra = f", {checked.get('replaced_by_template', 0)} kept as template" if checked else ""
            print(f"  {label}: {result['status']} in {time.monotonic() - started:.1f}s{extra}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
