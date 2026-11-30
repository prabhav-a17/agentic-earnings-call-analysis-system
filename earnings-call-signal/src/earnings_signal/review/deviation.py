"""Compare each executive's answers with their own earlier calls (no look-ahead)."""

from dataclasses import dataclass
import re
from statistics import mean, median, stdev

from earnings_signal.agents.linguistic import HEDGES, NUMBER
from earnings_signal.review.schema import ExecMetric, Exchange, HistoryPoint, LargestChange


EXTRA_HEDGES = ("we think", "i think", "potentially", "over time", "perhaps", "likely", "hopefully",
                "somewhat", "it depends", "we hope", "probably")
FORWARD = ("expect", "outlook", "next quarter", "going forward", "next year", "guidance", "anticipate",
           "looking ahead", "we plan", "plan to", "on track", "will continue")
_HEDGE_RE = re.compile(r"\b(?:" + "|".join(re.escape(term) for term in (*HEDGES, *EXTRA_HEDGES)) + r")\b", re.I)
_FORWARD_RE = re.compile(r"\b(?:" + "|".join(re.escape(term) for term in FORWARD) + r")", re.I)

METRICS = {
    "answer_words": ("Answer length", "median words per answer"),
    "hedges_per_100": ("Hedging", "hedge phrases per 100 words"),
    "numbers_per_100": ("Specificity", "numbers per 100 words"),
    "deflection_rate": ("Deflection rate", "share of their exchanges judged Deflected"),
    "forward_per_100": ("Forward-looking language", "forward-looking phrases per 100 words"),
}
MIN_HISTORY = 3
# Smallest spread trusted for a z-score. Without a floor, an executive whose earlier values were all
# identical (for example, never dodged a question) gets no z-score at all, and a very tight history
# makes a tiny change look extreme.
SD_FLOOR = {"answer_words": 15.0, "hedges_per_100": 0.15, "numbers_per_100": 0.15,
            "deflection_rate": 0.10, "forward_per_100": 0.15}


@dataclass
class CallStats:
    call_id: str
    fiscal_quarter: str
    call_date: str
    values: dict[str, dict[str, float | None]]  # executive -> metric -> value
    counts: dict[str, int]                        # executive -> number of answer turns
    titles: dict[str, str | None]


def call_stats(call_id: str, fiscal_quarter: str, call_date: str, exchanges: list[Exchange]) -> CallStats:
    texts: dict[str, list[str]] = {}
    titles: dict[str, str | None] = {}
    primary: dict[str, list[str]] = {}
    for exchange in exchanges:
        for turn in exchange.answer_turns:
            if turn.role not in {"management", "unknown"}:
                continue
            texts.setdefault(turn.speaker, []).append(turn.text)
            titles.setdefault(turn.speaker, turn.title)
        if exchange.primary_executive:
            primary.setdefault(exchange.primary_executive, []).append(exchange.verdict)
    values: dict[str, dict[str, float | None]] = {}
    for speaker, answers in texts.items():
        words = sum(len(text.split()) for text in answers)
        joined = " ".join(answers)
        verdicts = primary.get(speaker, [])
        per_100 = (lambda count: round(100.0 * count / words, 3)) if words else (lambda count: None)
        values[speaker] = {
            "answer_words": float(median(len(text.split()) for text in answers)),
            "hedges_per_100": per_100(len(_HEDGE_RE.findall(joined))),
            "numbers_per_100": per_100(len(NUMBER.findall(joined))),
            "deflection_rate": round(sum(v == "deflected" for v in verdicts) / len(verdicts), 3) if verdicts else None,
            "forward_per_100": per_100(len(_FORWARD_RE.findall(joined))),
        }
    return CallStats(call_id, fiscal_quarter, call_date, values, {k: len(v) for k, v in texts.items()}, titles)


def compare_with_history(current: CallStats, earlier: list[CallStats]) -> list[ExecMetric]:
    """Baseline = the same executive's values on calls dated before this one."""
    earlier = sorted((stats for stats in earlier if stats.call_date < current.call_date), key=lambda s: s.call_date)
    rows: list[ExecMetric] = []
    for executive in sorted(current.values, key=lambda name: -current.counts.get(name, 0)):
        for metric, (label, unit) in METRICS.items():
            value = current.values[executive].get(metric)
            history = [HistoryPoint(call_id=stats.call_id, fiscal_quarter=stats.fiscal_quarter,
                                    call_date=stats.call_date, value=stats.values.get(executive, {}).get(metric))
                       for stats in earlier]
            past = [point.value for point in history if point.value is not None]
            base_mean = round(mean(past), 3) if past else None
            base_sd = round(stdev(past), 3) if len(past) >= 2 else None
            z = None
            if value is None or len(past) < MIN_HISTORY:
                flag = "insufficient_history"
            else:
                spread = max(base_sd or 0.0, SD_FLOOR.get(metric, 0.0))
                z = round((value - base_mean) / spread, 2) if spread else None
                flag = "none" if z is None else ("unusual" if abs(z) >= 2 else ("notable" if abs(z) >= 1.5 else "none"))
            rows.append(ExecMetric(executive=executive, title=current.titles.get(executive), metric=metric,
                                   label=label, unit=unit, value=value, n_answers=current.counts.get(executive, 0),
                                   history=history, baseline_mean=base_mean, baseline_sd=base_sd, z=z, flag=flag))
    return rows


def largest_change(rows: list[ExecMetric]) -> LargestChange | None:
    scored = [row for row in rows if row.z is not None and row.n_answers >= 2]
    if not scored:
        return None
    top = max(scored, key=lambda row: abs(row.z))
    return LargestChange(executive=top.executive, metric=top.metric, label=top.label, value=top.value,
                         baseline_mean=top.baseline_mean, z=top.z)
