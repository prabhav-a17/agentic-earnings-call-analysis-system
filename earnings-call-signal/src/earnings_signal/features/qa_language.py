"""Language features of executive Q&A answers: hedging, unanswered numeric questions, question overlap."""

import re

METHOD = "qa_language_v1"
LANGUAGE_FEATURES = ("hedges_per_100_words", "numeric_questions_unanswered_share", "question_answer_overlap")
HEDGES = (
    "i think", "we think", "i believe", "we believe", "i guess", "maybe", "perhaps", "possibly", "probably",
    "might", "could be", "may be", "sort of", "kind of", "somewhat", "relatively", "fairly", "to some extent",
    "it's hard to say", "hard to predict", "difficult to predict", "too early", "we'll see", "not sure",
    "it depends", "depending on", "roughly", "approximately", "more or less", "in general",
    "generally", "tend to", "hopefully", "we hope", "we expect", "potentially", "uncertain", "uncertainty",
)
_HEDGE = re.compile(r"\b(" + "|".join(re.escape(phrase) for phrase in HEDGES) + r")\b")
_NUMERIC_QUESTION = re.compile(
    r"\bhow (much|many|big|large|far|fast)\b|\bwhat (percent|percentage|level|range|rate|number|amount|magnitude)\b|"
    r"\bwhat(?:'s| is) the (number|range|level|rate|magnitude|size)\b|\bquantify\b|\bsize (of|the)\b|"
    r"\bany numbers?\b|\bballpark\b|\bput a number\b|\bhow should we (model|size)\b", re.IGNORECASE)
_NUMBER = re.compile(
    r"\d|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
    r"hundred|thousand|million|billion|trillion|percent|half|double|triple|dozen)\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z][a-z'-]+")
STOPWORDS = set("""a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having he
her here hers him his how i if in into is it its itself just let me more most my no nor not now of off on once only
or other our ours out over own really same she should so some such than that the their them then there these they
this those through to too under until up very was we were what when where which while who whom why will with would
you your yeah okay ok well thanks thank question questions guys great good morning afternoon think going know
want wanted see get getting look looking ask asked still also just may might like one lot kind way things thing
said say talk talked mean make sure much many really right there's that's don't it's we're we've i'm
you're they're can't won't something back time across even""".split())


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def content_words(text: str) -> set[str]:
    return {word for word in words(text) if word not in STOPWORDS and len(word) > 2}


def hedge_count(text: str) -> int:
    return len(_HEDGE.findall(text.lower()))


def is_numeric_question(text: str) -> bool:
    return bool(_NUMERIC_QUESTION.search(text))


def has_number(text: str) -> bool:
    return bool(_NUMBER.search(text))


def overlap(question: str, answer: str) -> float | None:
    asked, said = content_words(question), content_words(answer)
    if not asked or not said:
        return None
    return len(asked & said) / len(asked | said)


def answer_language(pairs: list[tuple[str, str]]) -> dict[str, float | None]:
    """pairs: (analyst question text, executive answer text) for one executive in one call."""
    answers = " ".join(answer for _, answer in pairs)
    total = len(words(answers))
    numeric = [answer for question, answer in pairs if question and is_numeric_question(question)]
    overlaps = [value for question, answer in pairs if question for value in [overlap(question, answer)]
                if value is not None]
    return {
        "hedges_per_100_words": hedge_count(answers) * 100 / total if total else None,
        "numeric_questions_unanswered_share": (sum(not has_number(answer) for answer in numeric) / len(numeric)
                                               if numeric else None),
        "question_answer_overlap": sum(overlaps) / len(overlaps) if overlaps else None,
        "numeric_questions": len(numeric),
    }
