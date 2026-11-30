"""Keyword topic tags for exchanges. Deterministic, so the pressure map never needs the LLM."""

import re


TOPIC_LABELS = {
    "data_center_demand": "Data center demand",
    "supply_capacity": "Supply and capacity",
    "gross_margin": "Gross margin",
    "china_export": "China and export controls",
    "networking": "Networking",
    "gaming_pc": "Gaming and PC",
    "auto_robotics": "Automotive and robotics",
    "sovereign_ai": "Sovereign AI",
    "competition_custom": "Competition and custom chips",
    "product_roadmap": "Product roadmap",
    "inference_software": "Inference and software",
    "capital_return_spending": "Capital return and spending",
    "other": "Other",
}

_KEYWORDS = {
    "data_center_demand": ("data center", "demand", "hyperscal", "cloud provider", "csp", "capex",
                           "capital expenditure", "visibility", "backlog", "bookings", "orders", "build-out",
                           "buildout", "ai factor", "gigawatt"),
    "supply_capacity": ("supply", "capacity", "cowos", "packaging", "tsmc", "lead time", "constrain",
                        "shortage", "hbm", "memory", "foundry", "wafer"),
    "gross_margin": ("gross margin", "margins", "margin", "mid-70s", "mid-seventies", "input cost", "pricing"),
    "china_export": ("china", "chinese", "export", "h20", "h200", "license", "geopolitic", "tariff"),
    "networking": ("networking", "infiniband", "ethernet", "spectrum", "nvlink", "switch", "photonic"),
    "gaming_pc": ("gaming", "geforce", "rtx", "console", "pc market", " pc ", "pcs"),
    "auto_robotics": ("automotive", "autonomous", "self-driving", "robot", "physical ai", " auto "),
    "sovereign_ai": ("sovereign", "countries", "nations", "government", "middle east", "saudi", "europe"),
    "competition_custom": ("competition", "competitive", "competitor", "asic", "custom silicon", "custom chip",
                           "custom accelerator", "tpu", "in-house", "merchant silicon"),
    "product_roadmap": ("blackwell", "rubin", "hopper", "roadmap", "gb200", "gb300", "vera", "transition",
                        "next generation", "next-generation", "annual cadence", "product cycle"),
    "inference_software": ("inference", "software", "cuda", "tokens", "reasoning", "agentic", "enterprise ai",
                           "nim", "model builder", "llm"),
    "capital_return_spending": ("buyback", "repurchase", "dividend", "opex", "operating expense", "cash flow",
                                "balance sheet", "tax rate", "investments in", "equity investment", "capital return"),
}
_PATTERNS = {topic: [re.compile(r"(?<![a-z])" + re.escape(term.strip()) + (r"(?![a-z])" if len(term.strip()) <= 4 else ""), re.I)
                     for term in terms]
             for topic, terms in _KEYWORDS.items()}


def _hits(text: str) -> dict[str, int]:
    padded = f" {text} "
    counts = {}
    for topic, patterns in _PATTERNS.items():
        total = sum(len(pattern.findall(padded)) for pattern in patterns)
        if total:
            counts[topic] = total
    return counts


def tag_topics(question: str, answer: str = "", limit: int = 3) -> list[str]:
    """Topics come from what the analyst asked; the answer is used only when the question
    names no topic at all."""
    counts = _hits(question)
    if not counts and answer:
        counts = _hits(answer)
    if not counts:
        return ["other"]
    ranked = sorted(counts, key=lambda topic: (-counts[topic], list(_KEYWORDS).index(topic)))
    return ranked[:limit]
