"""Serve the Earnings Call Review Copilot on this computer only: http://127.0.0.1:8000/app
(the classic single-file view stays at /review)."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Open http://127.0.0.1:{args.port}/app  (Ctrl+C to stop; classic view at /review)")
    uvicorn.run("earnings_signal.api.review_app:app", host="127.0.0.1", port=args.port, reload=False)
