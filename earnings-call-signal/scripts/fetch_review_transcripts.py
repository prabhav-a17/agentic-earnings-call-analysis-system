"""Download the library's NVIDIA-hosted transcript PDFs into the ignored data/raw/transcripts/.

The PDFs carry reproduction restrictions: they stay on this machine and are never committed.
Already-downloaded files are kept. Run from earnings-call-signal/:

    python scripts/fetch_review_transcripts.py
"""

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.review.library import load_manifest, pair_call  # noqa: E402

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 (KHTML, like Gecko) Safari/605.1.15"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(ROOT / "configs/review_library.json"))
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()
    failures = 0
    for call in load_manifest(args.manifest):
        target = ROOT / call["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size > 0 and not args.force:
            status = "already here"
        else:
            request = urllib.request.Request(call["source_url"], headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = response.read()
                if not data.startswith(b"%PDF"):
                    raise ValueError("the server did not return a PDF")
                target.write_bytes(data)
                status = f"downloaded {len(data) // 1024} KB"
            except Exception as error:  # noqa: BLE001
                failures += 1
                print(f"FAILED  {call['fiscal_quarter']}  {error}\n        open {call['source_url']} in a browser "
                      f"and save it as {target}")
                continue
        try:
            paired = pair_call(call, ROOT)
            check = f"{paired.segments} speaker turns, {len(paired.raws)} Q&A exchanges, " \
                    f"{sum(1 for v in paired.participants.values() if v['role'] == 'analyst')} analysts listed"
        except Exception as error:  # noqa: BLE001
            failures += 1
            check = f"PARSE PROBLEM: {error}"
        print(f"OK      {call['fiscal_quarter']}  {status}  ->  {check}")
    print("\nAll transcripts ready." if not failures else f"\n{failures} problem(s) above.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
