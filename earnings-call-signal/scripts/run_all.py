"""Run the whole Review Copilot with no human steps, then open the app.

  1. download the transcripts (skips ones already here)
  2. build market context, if the local WRDS price export is present
  3. score every exchange with the local model (downloads it if needed; resumable)
  4. run the automated evaluation (judge models, placebo test, stability; resumable)
  5. start the app at http://127.0.0.1:8000/review

Ollama must be running (`ollama serve` in another tab). Every model call is cached, so you can
stop and re-run this at any time; finished work is reused.

    python scripts/run_all.py
    python scripts/run_all.py --no-app --skip-evaluation
"""

import argparse
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(step: str, *args: str) -> int:
    print(f"\n=== {step} ===", flush=True)
    return subprocess.run([sys.executable, str(SCRIPTS / args[0]), *args[1:]], cwd=ROOT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--no-app", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if run("1. Transcripts", "fetch_review_transcripts.py") != 0:
        print("Some transcripts are missing or failed to parse; continuing with the ones that work.")
    prices = ROOT / "data/raw/prices/wrds_adjusted_prices.csv"
    if prices.exists():
        run("2. Market context", "build_market_context.py", "--prices-csv", str(prices))
    else:
        print("\n=== 2. Market context ===\nNo local WRDS export; using data/processed/call_market_context.csv if present.")
    if run("3. Score every exchange", "build_review_library.py") != 0:
        print("Scoring stopped. Fix the message above (is `ollama serve` running?) and re-run; finished work is kept.")
        return 1
    if not args.skip_evaluation and run("4. Automated evaluation", "run_evaluation.py") != 0:
        print("Evaluation stopped; re-run to resume. Starting the app anyway.")
    if args.no_app:
        return 0
    print(f"\n=== 5. App ===\nOpening http://127.0.0.1:{args.port}/review (Ctrl+C to stop)")
    try:
        webbrowser.open(f"http://127.0.0.1:{args.port}/review")
    except Exception:  # noqa: BLE001
        pass
    return run("App", "run_review_app.py", "--port", str(args.port))


if __name__ == "__main__":
    raise SystemExit(main())
