"""Placeholder calls for companies that haven't been analyzed yet.

Everything here is labeled as sample data. Executives are named by role only and analysts by letter,
so nothing reads as a real person's words. The values are seeded by ticker, so a company always
shows the same sample.
"""

from __future__ import annotations

from datetime import date, timedelta

from earnings_signal.brief.measures import _rng

TEMPLATES = [
    ("demand", "partial", "Can you talk about demand into next quarter, and are you seeing any slowdown in orders?",
     "Demand stayed healthy through the quarter. Engagement with our largest customers remains strong and the pipeline "
     "is in good shape. We'll give more detail on next quarter in our guidance.",
     "Describes demand as healthy but gives no numbers on orders or a slowdown.", ["generic"]),
    ("margins", "answered", "How should we think about gross margin for the full year, and what's driving it?",
     "We expect full-year gross margin of roughly 45%, about flat with last year, as better mix offsets higher input costs.",
     "Gives a full-year margin figure and the main drivers.", []),
    ("capital_return", "partial", "How are you weighing buybacks against investment this year?",
     "Our priorities haven't changed. We invest in the business first and return excess cash to shareholders over time.",
     "Restates priorities without saying how much goes to buybacks.", ["non_numeric"]),
    ("competition", "deflected", "Are you losing share to newer competitors in your core market?",
     "We feel very good about our position. Customers keep choosing us for the breadth of our platform.",
     "Does not say whether share is being lost; speaks about positioning instead.", ["pivot", "generic"]),
    ("guidance", "answered", "What's built into the full-year guide for the second half?",
     "The guide assumes current trends continue, with revenue growth of about 6% and steady operating margins.",
     "States the growth assumption behind the guide.", []),
    ("supply", "deflected", "Are there supply constraints that could cap shipments next quarter?",
     "We don't comment on specific supply arrangements, but we're working closely with our partners.",
     "Declines to discuss supply constraints.", ["policy_refusal"]),
    ("pricing", "partial", "Have you raised prices this year, and how have customers reacted?",
     "We took targeted price increases in a few categories, and customer response has been in line with expectations.",
     "Confirms some price increases but not their size or the reaction in numbers.", ["non_numeric"]),
    ("investment", "deflected", "How much are you spending on AI projects, and when do they pay off?",
     "We're investing meaningfully, and we'll talk more about returns as those programs mature.",
     "Gives no spending figure and defers the payoff question.", ["deferral", "non_numeric"]),
]
FIRMS = ["Sample Securities", "Example Capital", "Placeholder & Co.", "Demo Research", "Illustrative Partners"]
EXECUTIVES = [{"name": "The CEO", "title": "Chief Executive Officer (sample)", "role": "CEO"},
              {"name": "The CFO", "title": "Chief Financial Officer (sample)", "role": "CFO"}]
CFO_TOPICS = {"margins", "capital_return", "guidance", "pricing"}


def sample_review(ticker: str, company_name: str, latest_period_end: str | None) -> dict:
    """A CallReview-shaped placeholder for one recent call."""
    ticker = ticker.upper()
    rng = _rng("sample-call", ticker)
    order = TEMPLATES[:]
    rng.shuffle(order)
    try:
        call_day = date.fromisoformat(latest_period_end) + timedelta(days=28) if latest_period_end else date(2026, 11, 1)
    except ValueError:
        call_day = date(2026, 11, 1)
    exchanges = []
    for i, (topic, verdict, question, answer, reason, types) in enumerate(order, start=1):
        executive = "The CFO" if topic in CFO_TOPICS else "The CEO"
        quote = answer.split(". ")[0].rstrip(".") + "."
        quote = quote if quote in answer else answer
        start = answer.find(quote)
        exchanges.append({
            "exchange_id": f"sample-{ticker.lower()}-q{i}", "order": i,
            "analyst": f"Analyst {chr(64 + i)}", "firm": FIRMS[(i + len(ticker)) % len(FIRMS)],
            "executives": [executive], "primary_executive": executive, "question": question,
            "question_turns": [], "answer_turns": [{"speaker": executive, "role": "management",
                                                    "title": next(e["title"] for e in EXECUTIVES if e["name"] == executive),
                                                    "text": answer}],
            "verdict": verdict, "sub_questions": [{"question": question, "verdict": verdict}],
            "deflection_types": types if verdict != "answered" else [], "reason": reason,
            "evidence": [{"quote": quote, "verified": True, "part_index": 0, "char_start": start,
                          "char_end": start + len(quote)}],
            "topics": [topic], "asks_number": False, "gives_number": False,
            "rules": {"verdict": verdict, "evasion_score": 0, "hedging_score": 0, "directness_score": 0},
            "scorer": {"method": "sample", "model": None, "prompt_version": None, "attempts": 0,
                       "first_pass_quotes_verified": True, "note": "Sample data", "scored_at": ""},
        })
    counts = {v: sum(x["verdict"] == v for x in exchanges) for v in ("answered", "partial", "deflected")}
    move = rng.gauss(0, 0.035)
    bench = rng.gauss(0, 0.008)
    status = rng.choice(["raised", "raised", "maintained", "lowered"])
    prior = rng.choice([4, 5, 6, 7, 8])
    current = prior + {"raised": 1, "maintained": 0, "lowered": -1}[status]
    return {
        "call_id": f"sample-{ticker.lower()}-latest", "company": company_name, "ticker": ticker,
        "fiscal_quarter": "Latest quarter", "period_label": None, "call_date": call_day.isoformat(), "origin": "sample",
        "executives": EXECUTIVES, "exchanges": exchanges,
        "summary": {"questions": len(exchanges), **counts, "answered_share": counts["answered"] / len(exchanges)},
        "exec_metrics": [], "pressure": [], "pressure_calls": [], "warnings": [],
        "market": {"available": True, "ticker": ticker, "benchmark": "SPY", "anchor_close_date": None, "reaction_end_date": None,
                   "reaction_return": move, "benchmark_return": bench, "excess_return": move - bench,
                   "note": "Sample values.", "source": "Sample data"},
        "provenance": {"scorer_methods": {"sample": len(exchanges)}, "model": None, "quotes_total": len(exchanges),
                       "quotes_verified": len(exchanges)},
        "sample_guidance": {"metric": "Full-year revenue growth", "period": "This fiscal year", "unit": "%",
                            "prior": str(prior), "current": str(current), "status": status,
                            "statement": (f"Management {status} its full-year revenue growth outlook"
                                          + (f" from about {prior}% to about {current}%." if status != "maintained"
                                             else f" at about {current}%."))},
        "sample_history": [_history_row(ticker, k, rng) for k in (3, 2, 1)],
    }


def _history_row(ticker: str, k: int, rng) -> dict:
    answered, deflected = rng.randint(2, 4), rng.randint(1, 3)
    return {"call_id": f"sample-{ticker.lower()}-prior{k}", "fiscal_quarter": f"{k} quarters earlier" if k > 1 else "Previous quarter",
            "call_date": None, "questions": 8, "answered": answered, "partial": 8 - answered - deflected, "deflected": deflected}
