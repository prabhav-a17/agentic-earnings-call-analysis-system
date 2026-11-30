"""Evaluate the Review Copilot with no human labels, unattended.

Downloads any missing models, then:
  1. scores every library exchange with the primary model (reuses the library cache) and with
     two judge models from other families,
  2. runs the placebo test (each question paired with an unrelated answer from another call),
  3. re-judges every exchange with sampling on (stability),
and writes data/outputs/evaluation/evaluation.json (shown in the app) and evaluation.md.
Every model call is cached, so an interrupted run resumes where it stopped.

    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --judges llama3.1:8b          # one extra judge only
    python scripts/run_evaluation.py --limit 2 --skip-stability    # quick smoke test
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.providers.ollama import DEFAULT_MODEL, OllamaChat, OllamaError, ollama_pull, ollama_status  # noqa: E402
from earnings_signal.review.evaluation import evaluation_metrics, placebo_pairs, score_items, summary_table  # noqa: E402
from earnings_signal.review.evasiveness import ExchangeScorer  # noqa: E402
from earnings_signal.review.library import REVIEW_DIR, ScoreCache, load_manifest, pair_call  # noqa: E402

OUT_DIR = ROOT / "data/outputs/evaluation"


def bar(label: str, started: float):
    def show(done: int, total: int) -> None:
        print(f"\r  {label}: {done}/{total} ({time.time() - started:.0f}s)", end="", flush=True)
    return show


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(ROOT / "configs/review_library.json"))
    parser.add_argument("--primary", default=DEFAULT_MODEL)
    parser.add_argument("--judges", default="llama3.1:8b,gemma3:12b",
                        help="comma-separated extra judge models from other families")
    parser.add_argument("--stability-temperature", type=float, default=0.7)
    parser.add_argument("--skip-stability", action="store_true")
    parser.add_argument("--skip-placebo", action="store_true")
    parser.add_argument("--no-pull", action="store_true", help="don't download missing models")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N exchanges per call")
    parser.add_argument("--seed", type=int, default=8803)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    status = ollama_status(args.primary)
    if not status["running"]:
        print(f"Ollama is not running at {status['host']}. Start it with `ollama serve` (leave that tab open).")
        return 2
    judges = [args.primary] + [m.strip() for m in args.judges.split(",") if m.strip() and m.strip() != args.primary]
    for model in judges:
        if not ollama_status(model)["model_available"]:
            if args.no_pull:
                print(f"{model} is not downloaded; run `ollama pull {model}` or drop it from --judges.")
                return 2
            print(f"Downloading {model} (one time)...", flush=True)
            try:
                ollama_pull(model)
            except OllamaError as error:
                print(f"  could not download {model}: {error}. Continuing without it.")
                judges.remove(model)
    if len(judges) < 2:
        print("Need at least two models to measure agreement.")
        return 2

    items = []
    for meta in load_manifest(args.manifest):
        if not (ROOT / meta["path"]).exists():
            print(f"skip {meta['fiscal_quarter']}: transcript missing (run scripts/fetch_review_transcripts.py)")
            continue
        paired = pair_call(meta, ROOT)
        raws = paired.raws[: args.limit] if args.limit else paired.raws
        items.extend((meta, raw) for raw in raws)
    if not items:
        print("No exchanges found.")
        return 1
    print(f"{len(items)} exchanges from {len({m['call_id'] for m, _ in items})} calls. Judges: {', '.join(judges)}")

    scored: dict[str, dict] = {}
    for model in judges:
        llm = OllamaChat(model)
        started = time.time()
        results = {}
        for meta in sorted({m["call_id"]: m for m, _ in items}.values(), key=lambda m: m["call_date"]):
            call_items = [(m, raw) for m, raw in items if m["call_id"] == meta["call_id"]]
            cache = ScoreCache.open(REVIEW_DIR, meta["call_id"], llm.model_version)
            scorer = ExchangeScorer(llm, meta["company"], meta["ticker"])
            results.update(score_items(call_items, scorer, cache, bar(f"{model} {meta['fiscal_quarter']}", started)))
        print(f"\n  {model}: done in {time.time() - started:.0f}s")
        scored[model] = results

    placebo = None
    if not args.skip_placebo:
        pairs = placebo_pairs(items, args.seed)
        llm = OllamaChat(args.primary)
        cache = ScoreCache.open(Path(args.out_dir), "placebo", llm.model_version)
        started = time.time()
        placebo = score_items([(meta, raw) for meta, raw, _ in pairs], ExchangeScorer(llm, items[0][0]["company"],
                              items[0][0]["ticker"]), cache, bar("placebo pairs", started))
        print(f"\n  placebo: done in {time.time() - started:.0f}s")
        (Path(args.out_dir) / "placebo_pairs.json").write_text(json.dumps(
            [{"placebo_id": raw.exchange_id, "question_from": raw.exchange_id.removeprefix("placebo-"), "answer_from": donor}
             for _, raw, donor in pairs], indent=1), encoding="utf-8")

    stability = None
    label = None
    if not args.skip_stability:
        llm = OllamaChat(args.primary, temperature=args.stability_temperature, seed=args.seed + 1)
        label = f"temperature {args.stability_temperature}"
        started = time.time()
        stability = {}
        for meta in sorted({m["call_id"]: m for m, _ in items}.values(), key=lambda m: m["call_date"]):
            call_items = [(m, raw) for m, raw in items if m["call_id"] == meta["call_id"]]
            cache = ScoreCache.open(REVIEW_DIR, meta["call_id"], llm.model_version)
            stability.update(score_items(call_items, ExchangeScorer(llm, meta["company"], meta["ticker"]), cache,
                                         bar(f"stability {meta['fiscal_quarter']}", started)))
        print(f"\n  stability: done in {time.time() - started:.0f}s")

    result = evaluation_metrics(scored, args.primary, placebo, stability, label)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    table = summary_table(result)
    (out / "evaluation.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    print(f"\nSaved {out / 'evaluation.json'} (the app's 'How this works' tab shows it).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
