"""Assemble one CallReview from scored exchanges, history and context."""

from datetime import datetime, timezone
import subprocess
from pathlib import Path

from earnings_signal.review import PROMPT_VERSION
from earnings_signal.review.deviation import CallStats, call_stats, compare_with_history, largest_change
from earnings_signal.review.pairing import short_role
from earnings_signal.review.pressure import pressure_cells
from earnings_signal.review.schema import CallReview, Exchange, Executive, MarketContext, Provenance, Summary


def code_commit(root: Path) -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                                text=True, timeout=5, check=False)
        return result.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _executives(exchanges: list[Exchange], participants: dict[str, dict]) -> list[Executive]:
    spoke: list[str] = []
    for exchange in exchanges:
        for name in exchange.executives:
            if name not in spoke:
                spoke.append(name)
    names = spoke + [name for name, info in participants.items()
                     if info.get("role") == "management" and name not in spoke]
    executives = []
    for name in names:
        info = participants.get(name, {})
        title = info.get("title")
        if title is None:
            title = next((turn.title for exchange in exchanges for turn in exchange.answer_turns
                          if turn.speaker == name and turn.title), None)
        executives.append(Executive(name=name, title=title, role=short_role(title)))
    return executives


def build_review(meta: dict, exchanges: list[Exchange], participants: dict[str, dict],
                 history: list[CallStats], pressure_calls: list[tuple[dict, list[Exchange]]],
                 market: MarketContext, transcript_format: str | None, origin: str = "library",
                 root: Path | None = None, stats: CallStats | None = None) -> CallReview:
    stats = stats or call_stats(meta["call_id"], meta["fiscal_quarter"], meta["call_date"], exchanges)
    metrics = compare_with_history(stats, history)
    cells, columns = pressure_cells(pressure_calls)
    counts = {verdict: sum(exchange.verdict == verdict for exchange in exchanges)
              for verdict in ("answered", "partial", "deflected")}
    total = len(exchanges)
    methods: dict[str, int] = {}
    for exchange in exchanges:
        methods[exchange.scorer.method] = methods.get(exchange.scorer.method, 0) + 1
    quotes = [evidence for exchange in exchanges for evidence in exchange.evidence]
    model = next((exchange.scorer.model for exchange in exchanges if exchange.scorer.model), None)
    earlier = sorted({s.call_id: s for s in history if s.call_date < meta["call_date"]}.values(),
                     key=lambda s: s.call_date)
    warnings = []
    if methods.get("rules_fallback"):
        warnings.append(f"{methods['rules_fallback']} of {total} exchanges were judged by the keyword rules "
                        "(fallback), not the language model.")
    unverified = sum(not evidence.verified for evidence in quotes)
    if unverified:
        warnings.append(f"{unverified} evidence quote(s) could not be found word for word in the transcript "
                        "and are shown greyed out.")
    if len(earlier) < 3:
        warnings.append(f"Only {len(earlier)} earlier call(s) in the library, so 'What changed' shows "
                        "insufficient history for most measures.")
    if not participants:
        warnings.append("Analyst firms and executive titles were not found in this transcript format.")
    for name, title in stats.titles.items():
        before = next((s.titles.get(name) for s in reversed(earlier) if s.titles.get(name)), None)
        if title and before and short_role(title) and short_role(before) and short_role(title) != short_role(before):
            warnings.append(f"{name}'s role changed on this call ({short_role(before)} before, {short_role(title)} now: "
                            f"{title}). 'What changed' compares answers given in both roles.")
    summary = Summary(questions=total, answered=counts["answered"], partial=counts["partial"],
                      deflected=counts["deflected"],
                      answered_share=round(counts["answered"] / total, 4) if total else None,
                      largest_change=largest_change(metrics))
    provenance = Provenance(
        transcript_source=meta.get("source_url"), transcript_format=transcript_format,
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        code_commit=code_commit(root) if root else None, scorer_methods=methods, model=model,
        prompt_version=PROMPT_VERSION if methods.get("llm") else None,
        quotes_total=len(quotes), quotes_verified=sum(evidence.verified for evidence in quotes),
        library_calls_used_for_history=[s.call_id for s in earlier])
    return CallReview(
        call_id=meta["call_id"], company=meta.get("company", ""), ticker=meta.get("ticker", ""),
        fiscal_quarter=meta["fiscal_quarter"], period_label=meta.get("period_label"), call_date=meta["call_date"],
        source_url=meta.get("source_url"), origin=origin, executives=_executives(exchanges, participants),
        summary=summary, exchanges=exchanges, exec_metrics=metrics, pressure=cells, pressure_calls=columns,
        market=market, provenance=provenance, warnings=warnings)
