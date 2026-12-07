"""Names, titles and firms for a podcast-sourced call, from what the podcast publisher lists.

Whisper hears names imperfectly ("Stacey Raskand", "Cancer Fitzgerald"). The labeling agent keeps
the publisher's participant list and chapter markers for each episode ("Q&A: Stacy Rasgon
(Bernstein Research)", "Colette Kress, EVP and CFO"). A company's roster pools those across all of
its sourced calls, and a heard name is replaced by a roster name only when the match is close and
unambiguous. Otherwise the heard spelling is kept as is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import re

# Common sell-side research firms, used only to tidy a firm name Whisper misheard.
SELL_SIDE = (
    "Morgan Stanley", "Goldman Sachs", "JPMorgan", "Bank of America Securities", "Citi", "UBS", "Barclays",
    "Bernstein Research", "Evercore ISI", "Cantor Fitzgerald", "Melius Research", "Wells Fargo", "TD Cowen",
    "New Street Research", "Jefferies", "Deutsche Bank", "Mizuho", "KeyBanc", "Piper Sandler", "Raymond James",
    "RBC Capital Markets", "BMO Capital Markets", "Wolfe Research", "Truist Securities", "Oppenheimer", "Needham",
    "Rosenblatt Securities", "Stifel", "Baird", "HSBC", "Macquarie", "Redburn", "Loop Capital", "Susquehanna",
    "William Blair", "Wedbush", "Guggenheim", "Nomura", "BNP Paribas", "Morningstar", "MoffettNathanson",
    "Seaport Research", "D.A. Davidson", "Northland", "Benchmark", "Canaccord Genuity", "Citizens JMP",
    "Scotiabank", "CIBC", "TD Securities", "Autonomous Research", "Keefe, Bruyette & Woods", "Arete Research",
    "Atlantic Equities", "Erste Group", "Daiwa", "Credit Suisse", "Societe Generale", "Exane BNP Paribas",
    "Bank of America", "BofA Securities", "J.P. Morgan", "Morgan Stanley & Co.", "Itau BBA", "Santander",
)
_CHAPTER_QA = re.compile(r"^Q\s*&\s*A:\s*(?P<name>[^()]+?)\s*(?:\((?P<firm>[^)]+)\))?\s*$", re.I)
_CHAPTER_PERSON = re.compile(r"^(?P<name>[A-Z][\w.'’-]*(?:\s+[A-Z][\w.'’-]*){1,3}),\s*(?P<title>.+)$")


def _key(text: str) -> str:
    return re.sub(r"[^a-z ]+", "", (text or "").casefold().replace(".", " ")).strip()


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, _key(a), _key(b)).ratio()


def name_score(heard: str, known: str) -> float:
    """Similarity of a heard full name to a known one (whole string, or first and last name)."""
    h, k = _key(heard).split(), _key(known).split()
    if not h or not k:
        return 0.0
    whole = ratio(heard, known)
    parts = (SequenceMatcher(None, h[0], k[0]).ratio() + SequenceMatcher(None, h[-1], k[-1]).ratio()) / 2 if len(h) > 1 else 0.0
    return max(whole, parts)


def best_match(heard: str, candidates: list[str], cutoff: float = 0.75, margin: float = 0.08) -> str | None:
    scores = sorted(((name_score(heard, c), c) for c in candidates), reverse=True)
    if not scores or scores[0][0] < cutoff:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < margin and _key(scores[0][1]) != _key(scores[1][1]):
        return None
    return scores[0][1]


def normalize_firm(heard: str | None) -> str | None:
    if not heard:
        return None
    clean = re.sub(r"\s+", " ", heard).strip(" .,")
    scores = sorted(((ratio(clean, firm), firm) for firm in SELL_SIDE), reverse=True)
    if scores and scores[0][0] >= 0.72:
        return scores[0][1]
    return clean


@dataclass
class Roster:
    executives: dict[str, str | None] = field(default_factory=dict)  # name -> title
    analysts: dict[str, str | None] = field(default_factory=dict)  # name -> firm
    relations: set[str] = field(default_factory=set)  # investor-relations hosts (they do not answer)

    @classmethod
    def from_labels(cls, labels: list[dict]) -> "Roster":
        roster = cls()
        for label in labels:
            for person in label.get("participants") or []:
                name, title, role = person.get("name"), person.get("title"), person.get("role")
                if not name:
                    continue
                if role in ("executive", "investor_relations"):
                    # Calls are passed oldest first, so the newest listed title wins.
                    roster.executives[name] = title or roster.executives.get(name)
                    if role == "investor_relations":
                        roster.relations.add(name)
                elif role == "analyst":
                    firm = title.split(",", 1)[1].strip() if title and "," in title else None
                    roster.analysts.setdefault(name, normalize_firm(firm))
            for chapter in label.get("chapters") or []:
                title = chapter.get("title") or ""
                qa = _CHAPTER_QA.match(title)
                person = _CHAPTER_PERSON.match(title)
                if qa:
                    roster.analysts.setdefault(qa.group("name").strip(), normalize_firm(qa.group("firm")))
                elif person and not title.casefold().startswith(("q&a", "closing", "introduction", "opening")):
                    roster.executives.setdefault(person.group("name").strip(), person.group("title").strip())
        return roster

    def executive(self, heard: str | None) -> str | None:
        """A heard first or full executive name, resolved to one roster name (or None)."""
        if not heard or not self.executives:
            return None
        names = list(self.executives)
        token = _key(heard).split()
        if len(token) == 1:
            scores = sorted(((SequenceMatcher(None, token[0], _key(n).split()[0]).ratio(), n) for n in names), reverse=True)
            if scores[0][0] >= 0.78 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= 0.1):
                return scores[0][1]
            return None
        return best_match(heard, names)

    def analyst(self, heard: str | None, heard_firm: str | None, chapter: tuple[str, str | None] | None = None) -> tuple[str | None, str | None]:
        """(name, firm) for an operator introduction, preferring the episode's chapter marker."""
        if chapter:
            name, firm = chapter
            return name, firm or self.analysts.get(name) or normalize_firm(heard_firm)
        firm = normalize_firm(heard_firm)
        if heard:
            match = best_match(heard, list(self.analysts))
            if match:
                return match, self.analysts.get(match) or firm
            return heard, firm
        same_firm = [n for n, f in self.analysts.items() if f and firm and _key(f) == _key(firm)]
        return (same_firm[0] if len(same_firm) == 1 else None), firm


def listed_executives(label: dict) -> list[str]:
    """Executives the episode itself lists (participants or prepared-remarks chapters)."""
    names = [p["name"] for p in label.get("participants") or [] if p.get("role") == "executive" and p.get("name")]
    for chapter in label.get("chapters") or []:
        title = chapter.get("title") or ""
        person = _CHAPTER_PERSON.match(title)
        if person and not title.casefold().startswith(("q&a", "closing", "introduction", "opening")):
            names.append(person.group("name").strip())
    return list(dict.fromkeys(names))


def chapter_analyst(chapters: list[dict], seconds: float, window: float = 75.0) -> tuple[str, str | None] | None:
    """The "Q&A: Name (Firm)" chapter that starts closest to an operator introduction."""
    best = None
    for chapter in chapters or []:
        match = _CHAPTER_QA.match(chapter.get("title") or "")
        if match and chapter.get("seconds") is not None:
            gap = abs(float(chapter["seconds"]) - seconds)
            if gap <= window and (best is None or gap < best[0]):
                best = (gap, match.group("name").strip(), normalize_firm(match.group("firm")))
    return (best[1], best[2]) if best else None


def chapter_speakers(chapters: list[dict], qa_start: float | None) -> list[tuple[float, float, str]]:
    """(start, end, name) for prepared-remarks chapters titled with a person ("Colette Kress, EVP and CFO")."""
    marks = sorted(((float(c["seconds"]), c.get("title") or "") for c in chapters or [] if c.get("seconds") is not None))
    out = []
    for i, (start, title) in enumerate(marks):
        person = _CHAPTER_PERSON.match(title)
        if not person or title.casefold().startswith(("q&a", "closing", "introduction", "opening")):
            continue
        end = marks[i + 1][0] if i + 1 < len(marks) else (qa_start or start + 600)
        if qa_start is not None:
            end = min(end, qa_start)
        if end > start:
            out.append((start, end, person.group("name").strip()))
    return out
