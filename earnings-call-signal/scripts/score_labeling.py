"""Score the gold-set labels: human agreement, model vs. humans, and rules vs. humans.

Run after everyone has downloaded their labels into data/outputs/labeling/ and the
library has been built (the model's verdicts are read from the saved reports):

    python scripts/score_labeling.py
    python scripts/score_labeling.py --consistency     # also re-score the 60 with the model to test stability

Writes data/outputs/labeling/agreement.json (shown in the app's "How this works" tab)
and agreement.md (a table for the slides). Targets were fixed before labeling.
"""

import argparse
import csv
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.review.labeling import agreement_summary, classification_report, majority  # noqa: E402
from earnings_signal.review.library import REVIEW_DIR  # noqa: E402
from earnings_signal.review.schema import VERDICTS, CallReview  # noqa: E402

LABEL_DIR = ROOT / "data/outputs/labeling"
VOICE_BASELINE_ALPHA = 0.211  # Krippendorff alpha (ordinal): 3 raters, 72 voice clips, computed 2026-11-30
TARGETS = {"human_fleiss_kappa": 0.6, "llm_accuracy": 0.75}


def read_labels(paths: list[str]) -> dict[str, dict[str, str]]:
    raters: dict[str, dict[str, str]] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        name = next((row.get("rater", "").strip() for row in rows if row.get("rater", "").strip()), Path(path).stem)
        name = name.lower()
        labels = raters.setdefault(name, {})
        for row in rows:
            verdict = (row.get("verdict") or "").strip().lower()
            if verdict in VERDICTS:
                labels[row["item_id"].strip()] = verdict
    return raters


def library_exchanges(review_dir: Path) -> dict[str, dict]:
    found = {}
    for path in review_dir.glob("*.json"):
        if path.name == "index.json":
            continue
        try:
            review = CallReview.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for exchange in review.exchanges:
            found[exchange.exchange_id] = {"verdict": exchange.verdict, "method": exchange.scorer.method,
                                           "rules": exchange.rules.verdict, "evidence": exchange.evidence,
                                           "first_pass": exchange.scorer.first_pass_quotes_verified,
                                           "model": exchange.scorer.model}
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", nargs="*", default=None, help="label CSVs (default: labels_gold_*.csv)")
    parser.add_argument("--items", default=str(LABEL_DIR / "gold_items.json"))
    parser.add_argument("--review-dir", default=str(REVIEW_DIR))
    parser.add_argument("--out", default=str(LABEL_DIR / "agreement.json"))
    parser.add_argument("--consistency", action="store_true", help="re-score the gold exchanges with the model")
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()

    paths = args.labels if args.labels else sorted(glob.glob(str(LABEL_DIR / "labels_gold_*.csv")))
    raters = read_labels(paths)
    if len(raters) < 2:
        print(f"Found labels from {len(raters)} rater(s) in {len(paths)} file(s); need at least 2.")
        return 1
    gold = json.loads(Path(args.items).read_text(encoding="utf-8"))["items"]
    item_ids = [item["item_id"] for item in gold]
    by_item = {item["item_id"]: item for item in gold}
    human = agreement_summary(raters, item_ids)
    complete = [i for i in item_ids if all(i in raters[r] for r in raters)]
    majorities = {i: majority([raters[r][i] for r in sorted(raters)]) for i in complete}
    with_majority = [i for i in complete if majorities[i]]

    exchanges = library_exchanges(Path(args.review_dir))
    # If PDF text extraction differed between machines, the hash part of an ID can differ;
    # fall back to the stable "<call_id>-exNN" prefix.
    by_prefix = {eid.rsplit("-", 1)[0]: eid for eid in exchanges}
    for item in gold:
        if item["exchange_id"] not in exchanges and item["exchange_id"].rsplit("-", 1)[0] in by_prefix:
            item["exchange_id"] = by_prefix[item["exchange_id"].rsplit("-", 1)[0]]
    llm_items = [i for i in with_majority if exchanges.get(by_item[i]["exchange_id"], {}).get("method") == "llm"]
    rules_items = [i for i in with_majority if by_item[i]["exchange_id"] in exchanges or "rules_verdict" in by_item[i]]
    llm = classification_report([majorities[i] for i in llm_items],
                                [exchanges[by_item[i]["exchange_id"]]["verdict"] for i in llm_items]) if llm_items else None
    rules_pred = [exchanges.get(by_item[i]["exchange_id"], {}).get("rules") or by_item[i]["rules_verdict"] for i in rules_items]
    rules = classification_report([majorities[i] for i in rules_items], rules_pred) if rules_items else None

    # Each human against the majority of the *other* raters: the fair yardstick for the model.
    human_vs_others = {}
    for rater in sorted(raters):
        others = [r for r in raters if r != rater]
        truth, pred = [], []
        for i in complete:
            label = majority([raters[r][i] for r in others]) if len(others) >= 2 else raters[others[0]][i]
            if label:
                truth.append(label)
                pred.append(raters[rater][i])
        human_vs_others[rater] = classification_report(truth, pred) if truth else None
    accuracies = [v["accuracy"] for v in human_vs_others.values() if v]
    kappas = [v["weighted_kappa"] for v in human_vs_others.values() if v and v["weighted_kappa"] is not None]

    llm_library = [e for e in exchanges.values() if e["method"] == "llm"]
    quotes = [q for e in llm_library for q in e["evidence"]]
    quote_validity = {
        "llm_exchanges": len(llm_library),
        "quotes_total": len(quotes), "quotes_verified": sum(q.verified for q in quotes),
        "exchanges_with_a_verified_quote": sum(any(q.verified for q in e["evidence"]) for e in llm_library),
        "first_pass_all_verified": sum(bool(e["first_pass"]) for e in llm_library),
    }

    consistency = None
    if args.consistency:
        from earnings_signal.providers.ollama import OllamaChat, ollama_status  # noqa: PLC0415
        from earnings_signal.review.evasiveness import ExchangeScorer  # noqa: PLC0415
        from earnings_signal.review.library import load_manifest, pair_call  # noqa: PLC0415
        status = ollama_status(args.model)
        if not (status["running"] and status["model_available"]):
            print("Ollama is not ready; skipping the consistency re-score.")
        else:
            wanted = {by_item[i]["exchange_id"]: i for i in item_ids}
            manifest = {m["call_id"]: m for m in load_manifest(ROOT / "configs/review_library.json")}
            same = total = 0
            for call_id in sorted({by_item[i]["call_id"] for i in item_ids}):
                meta = manifest.get(call_id)
                if not meta:
                    continue
                paired = pair_call(meta, ROOT)
                scorer = ExchangeScorer(OllamaChat(args.model), meta["company"], meta["ticker"])
                for raw in paired.raws:
                    if raw.exchange_id not in wanted or exchanges.get(raw.exchange_id, {}).get("method") != "llm":
                        continue
                    again = scorer.score(raw, call_id, meta["fiscal_quarter"])
                    if again.scorer.method != "llm":
                        continue
                    total += 1
                    same += again.verdict == exchanges[raw.exchange_id]["verdict"]
                    print(f"\rre-scored {total}", end="", flush=True)
            print()
            consistency = {"rescored": total, "same_verdict": same,
                           "share_same": round(same / total, 4) if total else None}

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items_total": len(item_ids), "items_complete": len(complete), "items_with_majority": len(with_majority),
        "human": human, "llm": llm, "llm_items": len(llm_items), "rules": rules,
        "human_vs_others": human_vs_others,
        "human_vs_others_mean": {"accuracy": round(sum(accuracies) / len(accuracies), 4) if accuracies else None,
                                 "weighted_kappa": round(sum(kappas) / len(kappas), 4) if kappas else None},
        "quote_validity": quote_validity, "consistency": consistency,
        "voice_baseline_alpha": VOICE_BASELINE_ALPHA,
        "targets": TARGETS,
        "targets_met": {
            "human_fleiss_kappa": human["fleiss_kappa"] is not None and human["fleiss_kappa"] >= TARGETS["human_fleiss_kappa"],
            "llm_accuracy": bool(llm and llm["accuracy"] is not None and llm["accuracy"] >= TARGETS["llm_accuracy"]),
            "llm_beats_rules": bool(llm and rules and llm["accuracy"] > rules["accuracy"]),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    def fmt(value, pct=False):
        if value is None:
            return "n/a"
        return f"{value * 100:.0f}%" if pct else f"{value:.2f}"

    lines = ["| Measure | Value | Target |", "| --- | --- | --- |",
             f"| Voice-uncertainty labels, 3 raters (Krippendorff alpha) | {VOICE_BASELINE_ALPHA:.2f} | - |",
             f"| Did-they-answer labels, {len(raters)} raters (Fleiss kappa) | {fmt(human['fleiss_kappa'])} | 0.60 |",
             f"| Items where all raters agree | {fmt(human['all_agree_share'], True)} | - |",
             f"| A human vs. the other raters' majority (mean accuracy) | {fmt(result['human_vs_others_mean']['accuracy'], True)} | - |",
             f"| Model vs. majority: accuracy ({len(llm_items)} items) | {fmt(llm and llm['accuracy'], True)} | 75% |",
             f"| Model vs. majority: weighted kappa | {fmt(llm and llm['weighted_kappa'])} | >= human mean {fmt(result['human_vs_others_mean']['weighted_kappa'])} |",
             f"| Keyword rules vs. majority: accuracy | {fmt(rules and rules['accuracy'], True)} | below the model |",
             f"| Model quotes found word for word | {quote_validity['quotes_verified']} of {quote_validity['quotes_total']} | all shown quotes verified |"]
    if consistency:
        lines.append(f"| Same verdict when re-scored | {fmt(consistency['share_same'], True)} | - |")
    table = "\n".join(lines)
    (out.parent / "agreement.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\n{len(with_majority)} of {len(item_ids)} gold items have a majority label. Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
