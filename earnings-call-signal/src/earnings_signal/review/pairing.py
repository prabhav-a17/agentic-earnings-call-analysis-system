"""Turn a parsed transcript into analyst-question / management-answer exchanges."""

from dataclasses import dataclass, field
import hashlib
import re

from earnings_signal.review.schema import Turn
from earnings_signal.schemas import ParsedTranscript


# Name variants seen across NVIDIA transcripts, mapped to one canonical name so that
# an executive's history lines up from call to call.
_ALIASES = {
    "jen hsun huang": "Jensen Huang",
    "jen-hsun huang": "Jensen Huang",
    "jensen huang": "Jensen Huang",
    "jensen hsun huang": "Jensen Huang",
    "colette m. kress": "Colette Kress",
    "colette kress": "Colette Kress",
}
_END_OF_QA = re.compile(r"\b(?:no further questions|no more questions|concludes (?:today's|the|our) (?:call|conference)|"
                        r"this concludes|turn the call back|back over to)\b", re.I)


INTERJECTION_WORDS = 12


def canonical_name(name: str | None) -> str | None:
    if not name:
        return None
    clean = re.sub(r"\s+", " ", name).strip()
    return _ALIASES.get(clean.casefold(), clean)


def short_role(title: str | None) -> str | None:
    """'Interim Chief Executive Officer, and ... Chief Financial Officer' -> 'Interim CEO & CFO'."""
    if not title:
        return None
    lowered = title.casefold()
    roles = []
    for phrase, short in (("chief executive", "CEO"), ("chief financial", "CFO"), ("chief operating", "COO"),
                          ("chief technology", "CTO")):
        if phrase in lowered:
            roles.append(("Interim " if f"interim {phrase}" in lowered else "") + short)
    if roles:
        return " & ".join(roles)
    if "investor relations" in lowered:
        return "IR"
    if "chairman" in lowered or "chair of the board" in lowered:
        return "Chair"
    return None


_FURNITURE = re.compile(r"^(?:Q[1-4] 20\d{2} Earnings Call|FINAL TRANSCRIPT .*|Company Name:.*|Company Ticker:.*|Date:.*)$")


def _bloomberg_participants(lines: list[str]) -> dict[str, dict]:
    """Bloomberg PDFs print the ", title" / ", firm" lines first, then the names under
    'Company Participants' and 'Other Participants' in the same order."""
    try:
        company_at = lines.index("Company Participants")
        others_at = lines.index("Other Participants", company_at)
        end = lines.index("Presentation", others_at)
    except ValueError:
        return {}
    company = lines[company_at + 1:others_at]
    others = lines[others_at + 1:end]
    labels: list[str] = []
    for line in lines[:company_at]:
        if line.startswith(","):
            labels.append(line[1:].strip())
        elif labels and not _FURNITURE.match(line) and len(labels) <= len(company):
            labels[-1] += " " + line  # a wrapped executive title
    if len(labels) != len(company) + len(others):
        return {}
    found = {}
    for name, title in zip(company, labels[:len(company)]):
        found[canonical_name(name)] = {"role": "management", "title": title, "firm": None}
    for name, firm in zip(others, labels[len(company):]):
        found[canonical_name(name)] = {"role": "analyst", "title": "Analyst", "firm": firm}
    return found


def extract_participants(raw_text: str) -> dict[str, dict]:
    """Read the participant header: executive titles and analyst firms (FactSet or Bloomberg).

    Returns ``{canonical name: {"role": "management"|"analyst", "title": ..., "firm": ...}}``.
    Other transcript formats return an empty mapping; callers treat firm and title as unknown.
    """
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines() if line.strip()]
    if "CORPORATE PARTICIPANTS" not in lines and "Company Participants" in lines:
        return _bloomberg_participants(lines)
    found: dict[str, dict] = {}
    section = None
    for index, line in enumerate(lines):
        if line == "CORPORATE PARTICIPANTS":
            section = "management"
            continue
        if line == "OTHER PARTICIPANTS":
            section = "analyst"
            continue
        if line == "MANAGEMENT DISCUSSION SECTION":
            break
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        if len(line) >= 100 or "," in line:
            continue
        if section == "management" and "," in next_line and not next_line.startswith("Analyst,"):
            title = next_line.rsplit(",", 1)[0].strip()
            found[canonical_name(line)] = {"role": "management", "title": title, "firm": None}
        elif section == "analyst" and next_line.startswith("Analyst,"):
            firm = next_line.split(",", 1)[1].strip()
            found[canonical_name(line)] = {"role": "analyst", "title": "Analyst", "firm": firm}
    return found


@dataclass
class RawExchange:
    exchange_id: str
    order: int
    analyst: str | None
    firm: str | None
    question_turns: list[Turn] = field(default_factory=list)
    answer_turns: list[Turn] = field(default_factory=list)

    @property
    def question(self) -> str:
        return " ".join(turn.text for turn in self.question_turns)

    @property
    def executives(self) -> list[str]:
        names: list[str] = []
        for turn in self.answer_turns:
            if turn.speaker not in names:
                names.append(turn.speaker)
        return names

    @property
    def primary_executive(self) -> str | None:
        words: dict[str, int] = {}
        for turn in self.answer_turns:
            words[turn.speaker] = words.get(turn.speaker, 0) + len(turn.text.split())
        return max(words, key=words.get) if words else None

    def answer_text(self, labeled: bool = False) -> str:
        if not labeled:
            return "\n\n".join(turn.text for turn in self.answer_turns)
        parts = []
        for turn in self.answer_turns:
            label = f"{turn.speaker} ({turn.title})" if turn.title else turn.speaker
            parts.append(f"{label}: {turn.text}")
        return "\n\n".join(parts)


def _is_pleasantry(question: str) -> bool:
    """Short turns with no question mark are thanks or hand-offs, not questions."""
    return "?" not in question and len(question.split()) < 15


def _turn(segment, participants: dict[str, dict]) -> Turn:
    name = canonical_name(segment.speaker_name) or "Unknown speaker"
    info = participants.get(name, {})
    role = segment.speaker_role or "unknown"
    return Turn(speaker=name, role=role, title=info.get("title"), text=segment.text)


def pair_exchanges(parsed: ParsedTranscript, participants: dict[str, dict] | None = None) -> list[RawExchange]:
    """Group Q&A turns: one analyst turn (or consecutive analyst turns) plus every management
    answer up to the next analyst or operator turn. A follow-up after an answer starts a new
    exchange. Turns without any management answer, and pleasantries, are dropped."""
    participants = participants or {}
    exchanges: list[RawExchange] = []
    questions: list[Turn] = []
    answers: list[Turn] = []
    analyst: str | None = None
    finished = False
    seen_question = False

    def close() -> None:
        nonlocal questions, answers, analyst
        if questions and answers:
            question_text = " ".join(turn.text for turn in questions)
            if not _is_pleasantry(question_text):
                order = len(exchanges) + 1
                digest = hashlib.sha1((question_text + "\n" + "\n".join(t.text for t in answers)).encode("utf-8")).hexdigest()[:8]
                firm = participants.get(analyst or "", {}).get("firm")
                exchanges.append(RawExchange(
                    exchange_id=f"{parsed.call_id}-ex{order:02d}-{digest}", order=order,
                    analyst=analyst, firm=firm, question_turns=list(questions), answer_turns=list(answers)))
        questions, answers, analyst = [], [], None

    for segment in parsed.segments:
        if finished:
            break
        kind = segment.segment_type
        if kind == "analyst_question":
            name = canonical_name(segment.speaker_name)
            interjection = (answers and name == analyst and
                            sum(len(turn.text.split()) for turn in answers) < INTERJECTION_WORDS)
            if interjection:
                # "Correct." / "Great question..." then the analyst carries on: same exchange.
                questions.append(_turn(segment, participants))
                continue
            if answers or (questions and analyst and name and name != analyst):
                close()
            questions.append(_turn(segment, participants))
            analyst = analyst or name
            seen_question = True
        elif kind == "management_answer":
            if questions:
                answers.append(_turn(segment, participants))
        elif kind == "operator":
            close()
            if seen_question and _END_OF_QA.search(segment.text):
                finished = True
        elif kind == "unknown" and questions:
            # A Q&A speaker the parser could not classify, answering an open question.
            name = canonical_name(segment.speaker_name)
            if name != analyst:
                answers.append(_turn(segment, participants))
    close()
    return exchanges
