"""Automated evaluation with no human labels.

1. Reliability: several open-source models from different families judge the same exchanges
   with the same rubric; their agreement plays the role of inter-rater agreement.
2. Validity (placebo test): each question is paired with an answer from an unrelated exchange
   on a different call. A judge that reads the answer should call these Deflected, not Answered.
3. Stability: the primary model re-judges every exchange with sampling turned on.
4. Evidence: every quote shown must be found word for word in the transcript.

Model agreement is not human agreement: it shows the judgment is reproducible across model
families, not that it matches what an analyst would say. Reports say so.
"""

from collections import Counter
from datetime import datetime, timezone
import random

from earnings_signal.review.labeling import agreement_summary, classification_report, majority
from earnings_signal.review.library import ScoreCache
from earnings_signal.review.pairing import RawExchange
from earnings_signal.review.schema import VERDICTS, Exchange
from earnings_signal.review.topics import tag_topics


VOICE_BASELINE_ALPHA = 0.211  # earlier vocal-uncertainty study: Krippendorff alpha (ordinal), 72 clips


def placebo_pairs(raws: list[tuple[dict, RawExchange]], seed: int = 8803) -> list[tuple[dict, RawExchange, str]]:
    """Pair every question with an answer from a different call, preferring an answer given to a
    question on unrelated topics. Returns (question's call meta, placebo exchange, donor exchange id)."""
    rng = random.Random(seed)
    topics = {raw.exchange_id: set(tag_topics(raw.question)) - {"other"} for _, raw in raws}
    pairs = []
    for meta, raw in raws:
        others = [(m, r) for m, r in raws if m["call_id"] != meta["call_id"]]
        if not others:
            continue
        unrelated = [(m, r) for m, r in others if not topics[r.exchange_id] & topics[raw.exchange_id]]
        donor_meta, donor = (unrelated or others)[rng.randrange(len(unrelated or others))]
        placebo = RawExchange(exchange_id=f"placebo-{raw.exchange_id}", order=raw.order, analyst=raw.analyst,
                              firm=raw.firm, question_turns=list(raw.question_turns),
                              answer_turns=list(donor.answer_turns))
        pairs.append((meta, placebo, donor.exchange_id))
    return pairs


def score_items(items: list[tuple[dict, RawExchange]], scorer, cache: ScoreCache, progress=None) -> dict[str, Exchange]:
    """Score (meta, raw) items one by one, each with its own call's quarter in the prompt, cached."""
    results: dict[str, Exchange] = {}
    for index, (meta, raw) in enumerate(items, start=1):
        cached = cache.entries.get(raw.exchange_id)
        if cached is not None and cached.scorer.method == "llm":
            results[raw.exchange_id] = cached
        else:
            exchange = scorer.score(raw, meta["call_id"], meta["fiscal_quarter"])
            cache.add(exchange)
            results[raw.exchange_id] = exchange
        if progress:
            progress(index, len(items))
    return results


def _distribution(verdicts) -> dict[str, int]:
    counts = Counter(verdicts)
    return {verdict: counts.get(verdict, 0) for verdict in VERDICTS}


def _shares(verdicts: list[str]) -> dict[str, float | None]:
    total = len(verdicts)
    return {verdict: (round(sum(v == verdict for v in verdicts) / total, 4) if total else None) for verdict in VERDICTS}


def evaluation_metrics(judges: dict[str, dict[str, Exchange]], primary: str,
                       placebo: dict[str, Exchange] | None = None,
                       stability: dict[str, Exchange] | None = None, stability_label: str | None = None) -> dict:
    """``judges`` maps a model name to {exchange_id: Exchange}; ``primary`` names the app's model."""
    llm_only = {name: {eid: x.verdict for eid, x in scored.items() if x.scorer.method == "llm"}
                for name, scored in judges.items()}
    items = sorted(set.intersection(*(set(v) for v in llm_only.values()))) if llm_only else []
    agreement = agreement_summary(llm_only, items) if len(llm_only) >= 2 else None
    consensus = {item: majority([llm_only[name][item] for name in llm_only]) for item in items}

    # Each judge against the others, only where the others agree with each other.
    leave_one_out = {}
    for name in llm_only:
        others = [other for other in llm_only if other != name]
        truth, predicted = [], []
        for item in items:
            label = majority([llm_only[other][item] for other in others]) if others else None
            if label:
                truth.append(label)
                predicted.append(llm_only[name][item])
        leave_one_out[name] = classification_report(truth, predicted) if truth else None

    primary_scored = judges[primary]
    rules_items = [item for item in items if consensus.get(item)]
    rules = classification_report([consensus[i] for i in rules_items],
                                  [primary_scored[i].rules.verdict for i in rules_items]) if rules_items else None

    real_verdicts = [x.verdict for x in primary_scored.values() if x.scorer.method == "llm"]
    placebo_block = None
    if placebo:
        scored = [x for x in placebo.values() if x.scorer.method == "llm"]
        verdicts = [x.verdict for x in scored]
        placebo_block = {
            "pairs": len(scored),
            "verdict_shares": _shares(verdicts),
            "real_verdict_shares": _shares(real_verdicts),
            "not_answered_share": round(sum(v != "answered" for v in verdicts) / len(verdicts), 4) if verdicts else None,
            "flagged_off_topic_share": round(sum(bool({"pivot", "different_question"} & set(x.deflection_types))
                                                 for x in scored) / len(scored), 4) if scored else None,
        }

    stability_block = None
    if stability:
        common = [eid for eid, x in stability.items()
                  if x.scorer.method == "llm" and primary_scored.get(eid) and primary_scored[eid].scorer.method == "llm"]
        same = sum(stability[eid].verdict == primary_scored[eid].verdict for eid in common)
        stability_block = {"setting": stability_label, "rescored": len(common), "same_verdict": same,
                           "same_verdict_share": round(same / len(common), 4) if common else None}

    llm_exchanges = [x for x in primary_scored.values() if x.scorer.method == "llm"]
    quotes = [q for x in llm_exchanges for q in x.evidence]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "automated: model judges, placebo pairs, sampling stability, quote check (no human labels)",
        "primary_model": primary,
        "judges": list(judges),
        "exchanges": len(primary_scored),
        "items_all_judges": len(items),
        "agreement": agreement,
        "consensus_distribution": _distribution(v for v in consensus.values() if v),
        "items_without_consensus": sum(v is None for v in consensus.values()),
        "leave_one_out": leave_one_out,
        "rules_vs_consensus": rules,
        "verdict_distribution": {name: _distribution(v.values()) for name, v in llm_only.items()},
        "placebo": placebo_block,
        "stability": stability_block,
        "quote_validity": {"llm_exchanges": len(llm_exchanges), "quotes_total": len(quotes),
                           "quotes_verified": sum(q.verified for q in quotes),
                           "first_pass_all_verified": sum(bool(x.scorer.first_pass_quotes_verified) for x in llm_exchanges),
                           "needed_retry": sum(x.scorer.attempts > 1 for x in llm_exchanges)},
        "rules_fallback_exchanges": {name: sum(x.scorer.method != "llm" for x in v.values()) for name, v in judges.items()},
        "voice_baseline_alpha": VOICE_BASELINE_ALPHA,
        "caveats": [
            "Agreement among models is not agreement with human analysts; it shows the judgment is reproducible "
            "across model families with the same rubric.",
            "The placebo test checks that the judge reads the answer: unrelated answers should not be called Answered.",
            "NVIDIA only, 7 calls. Nothing here is evidence about future returns.",
        ],
    }


def summary_table(result: dict) -> str:
    def pct(value):
        return "n/a" if value is None else f"{value * 100:.0f}%"

    def num(value):
        return "n/a" if value is None else f"{value:.2f}"

    agreement = result.get("agreement") or {}
    lines = ["| Measure | Value |", "| --- | --- |",
             f"| Judges ({', '.join(result['judges'])}) agree: Fleiss kappa over {result['items_all_judges']} exchanges | {num(agreement.get('fleiss_kappa'))} |",
             f"| All judges give the same verdict | {pct(agreement.get('all_agree_share'))} |"]
    for name, report in (result.get("leave_one_out") or {}).items():
        if report:
            lines.append(f"| {name} vs. the other judges where they agree ({report['n']} items): accuracy, weighted kappa "
                         f"| {pct(report['accuracy'])}, {num(report['weighted_kappa'])} |")
    rules = result.get("rules_vs_consensus")
    if rules:
        lines.append(f"| Keyword rules vs. judge consensus ({rules['n']} items): accuracy, weighted kappa "
                     f"| {pct(rules['accuracy'])}, {num(rules['weighted_kappa'])} |")
    placebo = result.get("placebo")
    if placebo:
        shares, real = placebo["verdict_shares"], placebo["real_verdict_shares"]
        lines.append(f"| Placebo: unrelated answers judged Answered ({placebo['pairs']} pairs) | {pct(shares['answered'])} "
                     f"(real answers: {pct(real['answered'])}) |")
        lines.append(f"| Placebo: unrelated answers judged Deflected | {pct(shares['deflected'])} "
                     f"(real answers: {pct(real['deflected'])}) |")
    stability = result.get("stability")
    if stability:
        lines.append(f"| Same verdict when re-judged with sampling ({stability['setting']}) | "
                     f"{pct(stability['same_verdict_share'])} of {stability['rescored']} |")
    quotes = result["quote_validity"]
    lines.append(f"| Evidence quotes found word for word | {quotes['quotes_verified']} of {quotes['quotes_total']} |")
    lines.append(f"| Earlier voice-uncertainty study, human raters (Krippendorff alpha) | {num(result['voice_baseline_alpha'])} |")
    return "\n".join(lines)
