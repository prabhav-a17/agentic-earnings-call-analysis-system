"""Build the blind labeling pages: 10 practice + 60 gold exchanges from the library calls.

Needs only the downloaded transcripts (no language model). Writes to the ignored
data/outputs/labeling/ folder, because the pages contain transcript text:

    label_practice.html   open together, label, discuss disagreements (20 minutes)
    label_gold.html       each rater labels alone, then downloads a CSV
    gold_items.json       the items (used by score_labeling.py)
    gold_key_do_not_share.csv   rules scores and strata; don't show raters before they finish

    python scripts/export_labeling_sheet.py
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.review.evasiveness import rules_assessment  # noqa: E402
from earnings_signal.review.labeling import labeling_page, stratified_sample  # noqa: E402
from earnings_signal.review.library import load_manifest, pair_call  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(ROOT / "configs/review_library.json"))
    parser.add_argument("--out", default=str(ROOT / "data/outputs/labeling"))
    parser.add_argument("--practice", type=int, default=10)
    parser.add_argument("--gold", type=int, default=60)
    parser.add_argument("--seed", type=int, default=8803)
    parser.add_argument("--min-calls", type=int, default=4)
    args = parser.parse_args()

    items = []
    calls_used = []
    paired_calls = []
    firms: dict[str, str] = {}
    for meta in load_manifest(args.manifest):
        if not (ROOT / meta["path"]).exists():
            print(f"skip {meta['fiscal_quarter']}: transcript not downloaded")
            continue
        paired = pair_call(meta, ROOT)
        paired_calls.append((meta, paired))
        firms.update({name: info["firm"] for name, info in paired.participants.items() if info.get("firm")})
    for meta, paired in paired_calls:
        calls_used.append(meta["fiscal_quarter"])
        for raw in paired.raws:
            raw.firm = raw.firm or firms.get(raw.analyst or "")
            rules = rules_assessment(raw, meta["call_id"])[0]
            items.append({"exchange_id": raw.exchange_id, "call_id": meta["call_id"],
                          "fiscal_quarter": meta["fiscal_quarter"], "analyst": raw.analyst, "firm": raw.firm,
                          "executives": raw.executives, "question": raw.question,
                          "answer_turns": [turn.model_dump() for turn in raw.answer_turns],
                          "rules_verdict": rules.verdict, "rules_evasion": rules.evasion_score})
    if len(calls_used) < args.min_calls:
        print(f"Only {len(calls_used)} call(s) available; need at least {args.min_calls}. "
              "Run scripts/fetch_review_transcripts.py first.")
        return 1
    needed = args.practice + args.gold
    if len(items) < needed:
        print(f"Only {len(items)} exchanges available; using all of them.")
    practice, gold = stratified_sample(items, args.practice, args.gold, args.seed)
    for index, item in enumerate(practice, start=1):
        item["item_id"] = f"P{index:02d}"
    for index, item in enumerate(gold, start=1):
        item["item_id"] = f"G{index:02d}"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_practice.html").write_text(
        labeling_page("Practice: did management answer the question?", "practice", practice), encoding="utf-8")
    (out / "label_gold.html").write_text(
        labeling_page("Gold set: did management answer the question?", "gold", gold), encoding="utf-8")
    (out / "gold_items.json").write_text(json.dumps({"seed": args.seed, "items": gold, "practice": practice},
                                                    indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "gold_key_do_not_share.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "exchange_id", "call_id", "fiscal_quarter", "stratum", "rules_verdict", "rules_evasion"])
        for item in gold:
            writer.writerow([item["item_id"], item["exchange_id"], item["call_id"], item["fiscal_quarter"],
                             item.get("stratum", ""), item["rules_verdict"], item["rules_evasion"]])
    print(f"{len(items)} exchanges across {len(calls_used)} calls ({', '.join(calls_used)}).")
    print(f"Practice: {len(practice)} items. Gold: {len(gold)} items.")
    print("Gold items per call:", dict(sorted(Counter(i['fiscal_quarter'] for i in gold).items())))
    print("Gold items per rules-evasion third:", dict(Counter(i.get('stratum') for i in gold)))
    print(f"\nShare with raters: {out / 'label_practice.html'} and {out / 'label_gold.html'}")
    print("Keep gold_key_do_not_share.csv to yourself until everyone has submitted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
