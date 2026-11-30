"""Analyze every library call and write data/outputs/review/<call_id>.json for the app.

Scoring uses a local open-source model through Ollama (default qwen3:8b). Each exchange is
cached as soon as it is scored, so an interrupted run picks up where it stopped. Without
Ollama, ``--llm none`` uses the keyword rules (labeled as fallback in the app).

    python scripts/build_review_library.py                 # Qwen3 via Ollama
    python scripts/build_review_library.py --llm none      # rules only, a few seconds
    python scripts/build_review_library.py --only nvda-fy2027q3-20261117
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.providers.ollama import DEFAULT_MODEL, OllamaChat, OllamaError, ollama_pull, ollama_status  # noqa: E402
from earnings_signal.review.evasiveness import ExchangeScorer  # noqa: E402
from earnings_signal.review.library import (MARKET_CSV, REVIEW_DIR, ScoredCall, assemble, load_manifest,  # noqa: E402
                                            pair_call, score_paired, write_reports)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(ROOT / "configs/review_library.json"))
    parser.add_argument("--llm", choices=["ollama", "none"], default="ollama")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--think", action="store_true", help="let Qwen3 think before answering (slower)")
    parser.add_argument("--only", action="append", default=[], help="score only this call_id (repeatable); "
                        "every call is still assembled from whatever is cached")
    parser.add_argument("--limit", type=int, default=0, help="score at most N exchanges per call (smoke test)")
    parser.add_argument("--market-csv", default=str(MARKET_CSV))
    parser.add_argument("--out-dir", default=str(REVIEW_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    llm = None
    if args.llm == "ollama":
        status = ollama_status(args.model)
        if not status["running"]:
            print(f"Ollama is not running at {status['host']}. Start it with `ollama serve` in another tab "
                  f"(leave it open), or use --llm none for the rules fallback.")
            return 2
        if not status["model_available"]:
            print(f"Downloading {args.model} (one time)...", flush=True)
            try:
                ollama_pull(args.model)
            except OllamaError as error:
                print(f"Could not download {args.model}: {error}")
                return 2
        llm = OllamaChat(args.model, think=args.think)
        print(f"Scoring with {llm.model_version} (temperature 0, JSON schema output, thinking "
              f"{'on' if args.think else 'off'}).")
    else:
        print("Scoring with the keyword rules (fallback). Reports will be labeled accordingly.")

    calls = load_manifest(args.manifest)
    scored: list[ScoredCall] = []
    for meta in calls:
        path = ROOT / meta["path"]
        if not path.exists():
            print(f"SKIP  {meta['fiscal_quarter']}: {path.relative_to(ROOT)} is missing "
                  "(run scripts/fetch_review_transcripts.py)")
            continue
        paired = pair_call(meta, ROOT)
        if args.limit:
            paired.raws = paired.raws[: args.limit]
        scorer = ExchangeScorer(llm, meta["company"], meta["ticker"])
        # With --only, other calls reuse whatever the model already scored (rules fill any gap).
        cache_only = bool(args.only) and meta["call_id"] not in args.only
        started = time.time()

        def progress(_stage: str, info: dict) -> None:
            elapsed = time.time() - started
            print(f"\r  {meta['fiscal_quarter']}: {info['done']}/{info['total']} exchanges "
                  f"({elapsed:.0f}s, last: {info['method']})", end="", flush=True)

        print(f"{meta['fiscal_quarter']} ({meta['call_date']}): {len(paired.raws)} exchanges"
              + ("  [cached results only]" if cache_only else ""))
        exchanges = score_paired(paired, scorer, out_dir, None if cache_only else progress, cache_only=cache_only)
        if not cache_only:
            print()
        scored.append(ScoredCall(meta, exchanges, paired.participants, paired.transcript_format))

    if not scored:
        print("No transcripts found. Run scripts/fetch_review_transcripts.py first.")
        return 1
    reports = assemble(scored, Path(args.market_csv))
    paths = write_reports(reports, out_dir)
    print(f"\nWrote {len(paths)} reports to {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}")
    for review in sorted(reports.values(), key=lambda r: r.call_date):
        s = review.summary
        methods = ", ".join(f"{k}: {v}" for k, v in review.provenance.scorer_methods.items())
        print(f"  {review.fiscal_quarter}: {s.questions} questions, {s.answered} answered, {s.partial} partial, "
              f"{s.deflected} deflected  [{methods}; quotes verified "
              f"{review.provenance.quotes_verified}/{review.provenance.quotes_total}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
