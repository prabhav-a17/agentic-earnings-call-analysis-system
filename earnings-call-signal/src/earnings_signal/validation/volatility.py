"""Offline realized-volatility labels and transparent feature association summaries.

Volatility labels are outcomes only. They must never be fed back into call processing.
"""

from __future__ import annotations

from datetime import date
import numpy as np
from earnings_signal.validation.returns import first_close_after


def realized_volatility(prices: list[tuple[date, float]], start: int, end: int) -> float | None:
    """Sample std. dev. of daily log returns over price indices [start, end]."""
    if start < 0 or end >= len(prices) or end <= start:
        return None
    values = [float(value) for _, value in prices[start:end + 1]]
    if len(values) < 2 or any(not np.isfinite(v) or v <= 0 for v in values):
        return None
    returns = np.diff(np.log(values))
    if len(returns) < 2:
        return None
    return float(np.std(returns, ddof=1))


def build_realized_volatility_labels(calls: list[dict], prices: dict[str, list[tuple[date, float]]],
                                     benchmark_ticker: str = "SPY", window_sessions: int = 20) -> list[dict]:
    """Build pre/post volatility labels from the first close after signal readiness.

    `calls` rows require `call_id`, `ticker`, and an eligible `timing` assessment,
    matching `build_forward_return_labels`. The outcome starts strictly after
    `timing.signal_available_at`; the call-day reaction is excluded by construction.
    """
    if window_sessions < 3:
        raise ValueError("window_sessions must be at least 3")
    normalized = {ticker.upper(): sorted(rows, key=lambda row: row[0]) for ticker, rows in prices.items()}
    output = []
    for call in calls:
        ticker = str(call.get("ticker", "")).upper()
        timing = call.get("timing")
        row = {"call_id": call.get("call_id"), "ticker": ticker, "window_sessions": window_sessions,
               "timing_status": getattr(timing, "status", "ineligible"), "entry_date": None,
               "pre_volatility": None, "post_volatility": None, "volatility_change": None,
               "pre_residual_volatility": None, "post_residual_volatility": None,
               "residual_volatility_change": None, "warnings": []}
        company = normalized.get(ticker, [])
        benchmark = normalized.get(benchmark_ticker.upper(), [])
        if timing is None or not timing.eligible:
            row["warnings"].append("ineligible_call_timing")
            output.append(row)
            continue
        if not company:
            row["warnings"].append("company_prices_missing")
            output.append(row)
            continue
        dates = [day for day, _ in company]
        entry = first_close_after(dates, timing.signal_available_at)
        row["entry_date"] = dates[entry].isoformat() if entry < len(dates) else None
        pre = realized_volatility(company, entry - window_sessions, entry)
        post = realized_volatility(company, entry, entry + window_sessions)
        row["pre_volatility"], row["post_volatility"] = pre, post
        if pre is not None and post is not None:
            row["volatility_change"] = post - pre
        else:
            row["warnings"].append("insufficient_company_price_history")
        # Residual daily returns are aligned by exact common session dates only.
        company_map = dict(company)
        benchmark_map = dict(benchmark)
        common = sorted(day for day in set(company_map) & set(benchmark_map))
        aligned = [(day, company_map[day] / benchmark_map[day]) for day in common]
        aligned_dates = [day for day, _ in aligned]
        aligned_entry = first_close_after(aligned_dates, timing.signal_available_at) if aligned else len(aligned)
        pre_resid = realized_volatility(aligned, aligned_entry - window_sessions, aligned_entry)
        post_resid = realized_volatility(aligned, aligned_entry, aligned_entry + window_sessions)
        row["pre_residual_volatility"], row["post_residual_volatility"] = pre_resid, post_resid
        if pre_resid is not None and post_resid is not None:
            row["residual_volatility_change"] = post_resid - pre_resid
        else:
            row["warnings"].append("insufficient_aligned_benchmark_history")
        output.append(row)
    return output


def _rank(values: list[float]) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2 + 1
        i = j
    return ranks


def summarize_feature_associations(rows: list[dict], feature_names: list[str],
                                    outcome: str = "residual_volatility_change",
                                    minimum_observations: int = 8) -> dict:
    """Spearman association only; intentionally does not fit/publish a predictor."""
    results = {}
    for feature in feature_names:
        pairs = [(float(row[feature]), float(row[outcome])) for row in rows
                 if row.get(feature) is not None and row.get(outcome) is not None]
        if len(pairs) < minimum_observations:
            results[feature] = {"n": len(pairs), "spearman_r": None,
                                "status": "insufficient_observations",
                                "warning": f"requires at least {minimum_observations} complete calls"}
            continue
        x, y = zip(*pairs)
        rx, ry = _rank(list(x)), _rank(list(y))
        corr = float(np.corrcoef(rx, ry)[0, 1])
        results[feature] = {"n": len(pairs), "spearman_r": corr, "status": "descriptive_only",
                            "warning": "association is not causal or evidence of out-of-sample prediction"}
    return {"outcome": outcome, "method": "Spearman rank correlation", "features": results,
            "minimum_observations": minimum_observations,
            "limitations": ["small pilot samples are descriptive only", "no multiple-testing correction",
                            "all outcomes are offline labels; never inference inputs"]}
