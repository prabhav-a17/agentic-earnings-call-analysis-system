"""Check podcast-sourced calls against published transcripts of the same calls.

For every sourced call that also has a transcript-library review (same ticker and fiscal quarter),
compare what the sourced path found with the transcript:

* exchanges: each published answer is matched to the sourced answer with the most words in common;
* analyst names and firms of the matched exchanges;
* executive names: every sourced answer turn is matched to the published turn it overlaps most,
  and a name we gave counts as right only if it is that turn's speaker.

    python scripts/validate_sourced_calls.py --ticker NVDA

Run it after ``scripts/source_earnings_calls.py`` and ``scripts/label_qa_speakers.py`` for a
company the library also has. Results go to ``data/outputs/sourced_validation_<TICKER>.json``.
"""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from earnings_signal.brief.analyze import labeled_calls, pair_calls  # noqa: E402
from earnings_signal.brief.people import name_score  # noqa: E402
from earnings_signal.brief.speakers import GUESSES, MANAGEMENT  # noqa: E402
from earnings_signal.review.library import REVIEW_DIR  # noqa: E402

_WORD = re.compile(r"[a-z0-9']+")


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if len(w) > 2}


def overlap(a: str, b: str) -> float:
    left, right = _tokens(a), _tokens(b)
    return len(left & right) / len(left | right) if left and right else 0.0


def contained(part: str, whole: str) -> float:
    left, right = _tokens(part), _tokens(whole)
    return len(left & right) / len(left) if left else 0.0


def _same(a: str | None, b: str | None) -> bool:
    return bool(a and b) and name_score(a, b) > 0.75


def _same_person(a: str | None, b: str | None) -> bool:
    """Same surname (publishers write "Joe Moore" and "Joseph Moore", "Jim" and "James Edward")."""
    if not a or not b:
        return False
    last = lambda name: re.sub(r"[^a-z]", "", name.replace(".", " ").split()[-1].casefold())  # noqa: E731
    return last(a) == last(b) or _same(a, b)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--processed", type=Path, default=None,
                        help="folder with the labeled podcast calls (default: data/processed)")
    args = parser.parse_args()
    ticker = args.ticker.upper()
    calls = labeled_calls(ticker, args.processed) if args.processed else labeled_calls(ticker)
    if not calls:
        print(f"No labeled podcast calls for {ticker}.")
        return 1
    library = {}
    for path in REVIEW_DIR.glob("*.json"):
        try:
            review = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(review, dict) and str(review.get("ticker", "")).upper() == ticker and review.get("exchanges"):
            library[review["fiscal_quarter"]] = review
    paired, windows, naming = pair_calls(calls)
    rows, totals = [], {"published": 0, "found": 0, "matched": 0, "analyst_right": 0, "firm_right": 0,
                        "turns": 0, "named": 0, "named_right": 0, "guessed": 0, "guessed_right": 0,
                        "words": 0, "words_named": 0, "words_guessed": 0}
    by_basis: dict[str, list[int]] = {}  # basis -> [answers, right]
    for item in paired:
        truth = library.get(item.meta["fiscal_quarter"])
        if not truth:
            continue
        used, matched, analyst_right, firm_right = set(), 0, 0, 0
        for exchange in truth["exchanges"]:
            answer = " ".join(t["text"] for t in exchange["answer_turns"])
            scores = [(overlap(answer, raw.answer_text()), i) for i, raw in enumerate(item.raws) if i not in used]
            best = max(scores, default=(0.0, None))
            if best[0] < 0.3:
                continue
            raw = item.raws[best[1]]
            used.add(best[1])
            matched += 1
            analyst_right += _same_person(raw.analyst, exchange.get("analyst"))
            firm_right += bool(raw.firm and exchange.get("firm") and raw.firm.split()[0].casefold()
                               in exchange["firm"].replace("BofA", "Bank of America").casefold())
        published_turns = [t for e in truth["exchanges"] for t in e["answer_turns"]]
        turns = named = right = guessed = guessed_right = words = words_named = words_guessed = 0
        bases = windows.get(item.meta["call_id"], {})
        for raw in item.raws:
            for turn in raw.answer_turns:
                best = max(((contained(turn.text, t["text"]), t["speaker"]) for t in published_turns), default=(0.0, None))
                if best[0] < 0.5:
                    continue
                count = len(turn.text.split())
                turns += 1
                words += count
                basis = (bases.get(turn.text) or {}).get("basis")
                if turn.speaker == MANAGEMENT:
                    continue
                ok = _same(turn.speaker, best[1])
                tally = by_basis.setdefault(basis or "?", [0, 0])
                tally[0], tally[1] = tally[0] + 1, tally[1] + ok
                if basis in GUESSES:
                    guessed += 1
                    words_guessed += count
                    guessed_right += ok
                else:
                    named += 1
                    words_named += count
                    right += ok
        row = {"call_id": item.meta["call_id"], "fiscal_quarter": item.meta["fiscal_quarter"],
               "published_exchanges": len(truth["exchanges"]), "found_exchanges": len(item.raws), "matched": matched,
               "analyst_right": analyst_right, "firm_right": firm_right, "answer_turns": turns, "named": named,
               "named_right": right, "guessed": guessed, "guessed_right": guessed_right,
               "naming": naming.get(item.meta["call_id"], {}).get("by_method")}
        rows.append(row)
        for key, value in (("published", len(truth["exchanges"])), ("found", len(item.raws)), ("matched", matched),
                           ("analyst_right", analyst_right), ("firm_right", firm_right), ("turns", turns),
                           ("named", named), ("named_right", right), ("guessed", guessed), ("guessed_right", guessed_right),
                           ("words", words), ("words_named", words_named), ("words_guessed", words_guessed)):
            totals[key] += value
        print(f"{row['fiscal_quarter']}: {matched}/{len(truth['exchanges'])} exchanges found ({len(item.raws)} cut), "
              f"analyst names {analyst_right}/{matched}, firms {firm_right}/{matched}, "
              f"named {named}/{turns} answers ({right} right), best guess on {guessed} ({guessed_right} right)")
    if not rows:
        print(f"No sourced {ticker} call has a transcript-library review for the same quarter.")
        return 1
    totals["words_named_share"] = round(totals["words_named"] / max(totals["words"], 1), 3)
    totals["words_guessed_share"] = round(totals["words_guessed"] / max(totals["words"], 1), 3)
    totals["by_basis"] = {basis: {"answers": n, "right": r} for basis, (n, r) in sorted(by_basis.items())}
    print(f"ALL: {totals['matched']}/{totals['published']} exchanges, analyst names {totals['analyst_right']}/{totals['matched']}, "
          f"firms {totals['firm_right']}/{totals['matched']}")
    print(f"  named (certain): {totals['named']}/{totals['turns']} answers ({totals['words_named_share']:.0%} of answer words), "
          f"{totals['named_right']}/{totals['named']} right")
    print(f"  best guess: {totals['guessed']}/{totals['turns']} answers ({totals['words_guessed_share']:.0%} of answer words), "
          f"{totals['guessed_right']}/{totals['guessed']} right")
    print("  by basis: " + ", ".join(f"{b} {v['right']}/{v['answers']}" for b, v in totals["by_basis"].items()))
    out = ROOT / "data/outputs" / f"sourced_validation_{ticker}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"ticker": ticker, "calls": rows, "totals": totals}, indent=1), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
