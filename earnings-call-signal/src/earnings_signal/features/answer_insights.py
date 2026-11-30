"""Readable per-exchange insights: how much an answer stays on the asked topic, and how it frames certainty.

Both are transparent phrase rules with the supporting sentences returned. They describe wording only; they are
not a deception or evasion score.
"""

from collections import Counter
import re

from earnings_signal.features.qa_language import STOPWORDS

GENERIC = set("""term terms company companies business work order important particularly different continue
continued continues number numbers today year quarter people part piece pieces area areas level""".split())

TOPICS = {
    "margins": ("margin", "margins", "gross margin", "profitability", "cost", "costs", "pricing power"),
    "pricing": ("price", "prices", "pricing", "asp", "asps"),
    "demand": ("demand", "orders", "backlog", "bookings", "pipeline", "visibility", "slowdown", "slow down",
               "digestion", "pause", "spending"),
    "supply": ("supply", "capacity", "wafer", "wafers", "constraint", "constraints", "constrained", "lead times",
               "packaging", "foundry", "inventory"),
    "guidance": ("guidance", "outlook", "forecast", "next quarter", "next year", "fiscal year", "calendar"),
    "growth": ("growth", "grow", "growing", "revenue", "revenues", "sales"),
    "china_export": ("china", "chinese", "export", "exports", "export controls", "tariff", "tariffs", "license",
                     "licenses", "geopolitical", "bis", "government", "policy", "policies", "regulation", "regulations"),
    "customers": ("customer", "customers", "hyperscaler", "hyperscalers", "cloud", "clouds", "neo clouds",
                  "enterprise", "sovereign"),
    "competition": ("competition", "competitor", "competitors", "competitive", "share", "custom silicon", "asic",
                    "asics"),
    "capital_return": ("buyback", "buybacks", "repurchase", "dividend", "dividends", "capital return", "cash flow",
                       "balance sheet"),
    "financing": ("financing", "finance", "vendor financing", "backstop", "backstops", "guarantee", "guarantees",
                  "credit", "debt", "equity", "lease", "leases", "funding", "funds"),
    "investment": ("capex", "capital expenditure", "investment", "investments", "invest", "investing",
                   "acquisition", "acquisitions"),
    "leadership": ("ceo", "succession", "leadership", "management team", "board", "search", "candidates",
                   "employees", "talent", "retention"),
    "products": ("product", "products", "platform", "roadmap", "launch", "chip", "chips", "gpu", "gpus", "system",
                 "systems", "software"),
}
CONDITIONAL = ("may", "might", "could", "subject to", "depends on", "depending on", "it depends", "if", "unless",
               "assuming", "visibility is limited", "limited visibility", "uncertain", "uncertainty",
               "hard to say", "hard to predict", "difficult to predict", "too early", "we'll see", "we will see",
               "remains to be seen", "not sure", "potentially", "hopefully", "we hope", "evolving")
HEDGED = ("i think", "we think", "i believe", "we believe", "probably", "likely", "maybe", "perhaps", "sort of",
          "kind of", "somewhat", "roughly", "i guess")
COMMITTED = ("we will", "we'll", "we are going to", "we're going to", "we are committed", "we're committed",
             "we are confident", "we're confident", "we remain confident", "confident that", "on track",
             "definitely", "certainly", "absolutely", "without a doubt",
             "we delivered", "we expect")
CATEGORIES = {"conditional": CONDITIONAL, "hedged": HEDGED, "committed": COMMITTED}
_PATTERNS = {name: re.compile(r"\b(" + "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
                              + r")\b") for name, phrases in CATEGORIES.items()}
_FIGURES_OF_SPEECH = re.compile(
    r"\bif (you|we) (recall|remember|look|think about|go back|will)\b|\bif i (may|could|can|go back|back)\b|"
    r"\bas you (probably|may|might) (know|be aware|are aware|recall|remember|have seen|have heard)\b|"
    r"\byou (may|might) (recall|remember|know|have seen|have heard)\b|\bif you will\b")
_SENTENCE = re.compile(r"(?<=[.?!])\s+")
_WORD = re.compile(r"[a-z][a-z'-]+")
EXAMPLES = 3


def sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE.split(text.strip()) if len(part.split()) >= 3]


def stem(word: str) -> str:
    for suffix in ("ing", "ies", "es", "s", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def topics_in(text: str) -> set[str]:
    lowered = f" {text.lower()} "
    return {topic for topic, terms in TOPICS.items()
            if any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in terms)}


def key_terms(text: str) -> set[str]:
    return {stem(word) for word in _WORD.findall(text.lower())
            if word not in STOPWORDS and word not in GENERIC and len(word) > 3}


def topic_shift(question: str, answer: str) -> dict | None:
    """Share of answer words in sentences that touch the question's topics or key terms, with examples."""
    parts = sentences(answer)
    if not question.strip() or not parts:
        return None
    asked_topics, asked_terms = topics_in(question), key_terms(question)
    on, off = [], []
    for sentence in parts:
        shared = (topics_in(sentence) & asked_topics) or (key_terms(sentence) & asked_terms)
        (on if shared else off).append(sentence)
    words = lambda rows: sum(len(row.split()) for row in rows)
    adjacent = Counter(topic for sentence in off for topic in topics_in(sentence) - asked_topics)
    return {"asked_topics": sorted(asked_topics), "on_topic_share": words(on) / words(parts),
            "adjacent_topics": [topic for topic, _ in adjacent.most_common(3)],
            "first_on_topic_sentence": next((i + 1 for i, sentence in enumerate(parts) if sentence in on), None),
            "sentences": len(parts), "on_topic_examples": on[:2], "off_topic_examples": off[:2]}


def certainty_statements(text: str) -> dict:
    """Count sentences framed as conditional, hedged or committed, with the matched phrases as evidence."""
    counts, examples = Counter(), {name: [] for name in CATEGORIES}
    parts = sentences(text)
    for sentence in parts:
        lowered = _FIGURES_OF_SPEECH.sub(" ", sentence.lower())
        found = {name: sorted(set(pattern.findall(lowered))) for name, pattern in _PATTERNS.items()}
        found = {name: phrases for name, phrases in found.items() if phrases}
        if "conditional" in found and "committed" in found:
            label = "mixed"
        elif found:
            label = next(name for name in ("conditional", "hedged", "committed") if name in found)
        else:
            label = "plain"
        counts[label] += 1
        if label in examples and len(examples[label]) < EXAMPLES:
            examples[label].append({"sentence": sentence, "phrases": found[label]})
    return {"sentences": len(parts), "counts": {name: counts[name] for name in
                                                ("conditional", "hedged", "committed", "mixed", "plain")},
            "examples": examples}


def exchange_insights(question: str, answer: str) -> dict:
    return {"question": question, "answer": answer, "topic_shift": topic_shift(question, answer),
            "certainty": certainty_statements(answer)}


def insight_features(exchanges: list[dict]) -> dict:
    shifts = [row["topic_shift"]["on_topic_share"] for row in exchanges if row["topic_shift"]]
    totals = Counter()
    for row in exchanges:
        totals.update(row["certainty"]["counts"])
    sentences_total = sum(totals.values())
    share = lambda name: totals[name] / sentences_total if sentences_total else None
    return {"on_topic_share": sum(shifts) / len(shifts) if shifts else None,
            "conditional_sentence_share": share("conditional"), "hedged_sentence_share": share("hedged"),
            "committed_sentence_share": share("committed")}
