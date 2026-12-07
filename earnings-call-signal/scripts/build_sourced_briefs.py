"""Rebuild a company's brief from podcast calls already downloaded, transcribed and labeled.

The Analyze button runs the whole workflow; this redoes only the last part (cutting the Q&A, naming
speakers, judging with Qwen, voice measures, prices) without downloading or transcribing again.
Use it after updating the code, or to re-judge with Qwen after a run that used the keyword rules.

    python scripts/build_sourced_briefs.py --ticker MSFT
    python scripts/build_sourced_briefs.py --ticker MSFT --llm none     # keyword rules only
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.brief.analyze import build_company  # noqa: E402
from earnings_signal.providers.ollama import DEFAULT_MODEL, OllamaChat, ollama_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--llm", choices=("ollama", "none"), default="ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    llm = None
    if args.llm == "ollama":
        status = ollama_status(args.model)
        if not status.get("model_available"):
            print(f"Ollama isn't serving {args.model}. Start it (`ollama serve`) or use --llm none.")
            return 2
        llm = OllamaChat(args.model)

    def progress(stage: str, info: dict) -> None:
        if stage == "scoring":
            print(f"  judging {info['call_id']}: {info['done']}/{info['total']}", flush=True)
        elif stage == "pairs":
            print(f"{info['call_id']}: {info['exchanges']} exchanges", flush=True)

    summary = build_company(args.ticker, llm, progress=progress)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
