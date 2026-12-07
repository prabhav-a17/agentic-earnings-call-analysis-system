"""Turn a podcast-sourced earnings call into question/answer turns the review pipeline can score.

Input: the Whisper transcript of the call and the Q&A labeling agent's output (which row of the
transcript is operator, analyst or executive, and where the Q&A starts). Whisper rows do not
follow speaker changes ("...about demand? Yes. Thank you, Joe, for the question."), so the call is
re-cut at sentence level:

* the operator's introductions ("Your next question comes from Joseph Moore with Morgan Stanley")
  start each exchange and give the analyst's name and firm;
* inside an exchange, the analyst speaks until the last question mark before the first sentence
  the labeling agent marked as an executive; everything after is the answer;
* a later run of analyst sentences with a question is a follow-up; the executive resumes after its
  last question mark;
* inside an answer, hand-offs ("I'll turn it over to Colette", "Harvey, anything to add?") start a
  new executive turn (named later by ``speakers``).

Nothing is invented: a sentence keeps its own Whisper text and its time is interpolated within the
Whisper row it came from.
"""

from __future__ import annotations

from bisect import bisect_right
from difflib import SequenceMatcher
from dataclasses import dataclass, field
import re
import uuid

from earnings_signal.review.pairing import _END_OF_QA, canonical_name
from earnings_signal.schemas import ParsedTranscript, TranscriptSegmentSchema

_ABBREVIATIONS = {"mr", "ms", "mrs", "dr", "inc", "co", "corp", "st", "vs", "jr", "sr", "no", "approx", "etc"}
_BOUNDARY = re.compile(r"[.?!]+[\"')\]]*\s+(?=[A-Z0-9\"'(])")
_INTRO = re.compile(
    r"(?:\bquestions?\s+(?:today\s+)?(?:comes?|is coming|will come|is|will be)\s+from|"
    r"\b(?:we'll|we will|let's|we'd like to)\s+(?:now\s+)?(?:go|move|turn|take)\s+(?:next\s+)?(?:to|from)|"
    r"\bnext (?:we have|is|up is))(?:\s+(?:the|a)\s+line\s+of)?\s+(?P<rest>.+)$", re.I)
_INTRO_SPLIT = re.compile(r"\s+(?:with|from|of|at)\s+")
OPERATOR = re.compile(
    r"question (?:comes|is coming|will come|is) from|(?:your|the) line is (?:now )?(?:open|live)|please go ahead|"
    r"please proceed|press(?:ing)? star|star,? (?:then |followed by )?(?:the number )?(?:one|1)\b|q ?& ?a roster|"
    r"question[- ]and[- ]answer session|limit yourselves? to one question|poll for questions|compile the",
    re.I)
_ANSWER_START = re.compile(
    r"^(?:yes|yeah|yep|sure|absolutely|great question|good question|thanks?(?: you)?,? (?:\w+,? )?for (?:the|your|that) question|"
    r"thank you,? \w+\b|thanks,? \w+\b|so,? |well,? |let me|i'll (?:take|start)|first of all)", re.I)
_ACK = re.compile(r"^(?:yes|yeah|yep|sure|absolutely|okay|ok|right|great question)\b[.,!]?", re.I)
_MODERATION = re.compile(r"\bnext question\b|\btime for (?:one|a|our) (?:more|last|final)\b|\blast question\b|"
                         r"\boperator\b|\bmove on to\b|\bwraps? up\b|\bjoining us\b|\bconcludes\b", re.I)
_CLOSING = re.compile(r"\b(?:thanks?|thank you|helpful|great|perfect|appreciate[ds]?|got it|excellent|awesome|wonderful)\b|"
                      r"^(?:yes|yeah|yep|sure|okay|ok|right|that's it)\b[^.?!]{0,12}[.!]?$", re.I)
_BARE_THANKS = re.compile(r"^(?:great\.?\s*)?(?:thank you|thanks)(?: very much| so much| a lot)?[.!]?$", re.I)
_NOT_NAMES = {"you", "the", "our", "operator", "it", "questions", "us", "me", "him", "her", "them", "that", "this",
              "q", "and", "so", "yes", "okay", "ok", "thanks", "great", "now", "all", "everyone", "what"}
_HANDOFFS = (
    re.compile(r"\b(?:turn|hand|pass)(?:ing)?\s+(?:the call |it |things |that |this |the question )?(?:back )?(?:over )?to\s+"
               r"(?P<n>[A-Z][a-z]+)"),
    re.compile(r"^(?:and |so )?(?P<n>[A-Z][a-z]+),\s+(?:do you want|would you|could you|can you|why don't you|"
               r"anything to add|you want to|maybe you|if you want|go ahead|please)"),
    re.compile(r"\bI(?:'ll| will) let (?P<n>[A-Z][a-z]+)\b"),
    re.compile(r"^(?P<n>[A-Z][a-z]+)\?$"),
)


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    label: str  # the labeling agent's role for the Whisper row(s) this sentence came from


@dataclass
class Span:
    kind: str  # "operator", "analyst" or "executive"
    sentences: list[Sentence] = field(default_factory=list)
    analyst: str | None = None
    firm: str | None = None
    handoff: str | None = None  # spoken first name of the executive handed this turn, if any
    speaker: str | None = None
    how: str | None = None  # how the speaker was named (``speakers.CONFIRMED`` or ``speakers.GUESSES``)
    note: str | None = None  # the evidence, in words, for the page
    handoff_text: str | None = None  # the sentence that handed this turn over
    addressed_to: str | None = None  # the executive the analyst's question named, if one
    voice_pick: str | None = None  # whom the voice sounds like, when it clearly matches one person
    others: dict = field(default_factory=dict)  # executives the speaker refers to as someone else -> the words

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences).strip()

    @property
    def start(self) -> float:
        return self.sentences[0].start

    @property
    def end(self) -> float:
        return self.sentences[-1].end


def split_sentences(text: str) -> list[tuple[int, int]]:
    out, start = [], 0
    for match in _BOUNDARY.finditer(text):
        before = text[start:match.start() + 1].split()
        last = before[-1].rstrip(".?!").casefold() if before else ""
        if text[match.start()] == "." and (len(last) == 1 or last in _ABBREVIATIONS or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last)):
            continue
        out.append((start, match.end()))
        start = match.end()
    if start < len(text) and text[start:].strip():
        out.append((start, len(text)))
    return out


def sentences(rows: list[dict]) -> list[Sentence]:
    """Join Whisper rows into one text and cut it into sentences with interpolated times."""
    text, marks = "", []
    for row in rows:
        piece = " ".join(str(row.get("text") or "").split())
        if not piece or row.get("start_time") is None or row.get("end_time") is None:
            continue
        if text:
            text += " "
        marks.append((len(text), len(text) + len(piece), row))
        text += piece
    starts = [m[0] for m in marks]

    def time_at(pos: int) -> float:
        i = max(0, bisect_right(starts, pos) - 1)
        a, b, row = marks[i]
        frac = min(max((pos - a) / max(b - a, 1), 0.0), 1.0)
        return float(row["start_time"]) + frac * (float(row["end_time"]) - float(row["start_time"]))

    def label(a: int, b: int) -> str:
        weight: dict[str, int] = {}
        for ma, mb, row in marks:
            overlap = min(b, mb) - max(a, ma)
            if overlap > 0:
                weight[row.get("role") or "unknown"] = weight.get(row.get("role") or "unknown", 0) + overlap
        return max(weight, key=weight.get) if weight else "unknown"

    out = []
    for a, b in split_sentences(text):
        piece = text[a:b].strip()
        if piece:
            out.append(Sentence(piece, round(time_at(a), 2), round(time_at(max(a, b - 1)), 2), label(a, b)))
    return out


def handoff_name(text: str) -> str | None:
    for pattern in _HANDOFFS:
        match = pattern.search(text)
        if match and match.group("n").casefold() not in _NOT_NAMES:
            return match.group("n")
    return None


def _intro(sentence: Sentence) -> tuple[str | None, str | None] | None:
    """(spoken analyst name or None, spoken firm or None) when the operator introduces a question."""
    match = _INTRO.search(sentence.text)
    if not match:
        return None
    rest = re.split(r"[.?!]\s", match.group("rest") + " ")[0].strip(" .,")
    rest = re.sub(r"[,.]?\s+(?:please (?:proceed|go ahead)|your line is (?:now )?open|go ahead)\b.*$", "", rest, flags=re.I)
    parts = _INTRO_SPLIT.split(rest, maxsplit=1)
    name = re.sub(r"[,.]", " ", parts[0]).split()
    firm = parts[1].strip(" .,") if len(parts) > 1 else None
    # Whisper sometimes hears a name as ordinary words ("the VEC area"); keep only name-shaped text.
    looks_like_name = 1 <= len(name) <= 4 and all(word[:1].isupper() for word in name)
    return (" ".join(name) if looks_like_name else None), firm


_THANKS_NAME = re.compile(r"^(?:[Yy]eah,? |[Yy]es,? |[Ss]o,? |[Oo]kay,? )?(?:[Tt]hanks?|[Tt]hank you)(?: so much| very much)?,?\s+(?P<n>[A-Z][\w.]*)")
_FOR_QUESTION = re.compile(r"\bfor (?:the|your|that|those|these) questions?\b", re.I)


def _addressed(analyst: str | None):
    """A test for the executive's opening: "Thank you, Joe, for the question" / "Thanks, CJ"."""
    first = re.sub(r"[^a-z]", "", (analyst or "").split()[0].casefold()) if analyst else ""

    class _Test:
        @staticmethod
        def search(text: str) -> bool:
            if _FOR_QUESTION.search(text) and not re.search(r"\b(?:taking|take)\b", text, re.I):
                return True
            match = _THANKS_NAME.match(text)
            if not match or not first:
                return False
            heard = re.sub(r"[^a-z]", "", match.group("n").casefold())
            return bool(heard) and (heard == first or SequenceMatcher(None, heard, first).ratio() >= 0.6
                                    or (len(heard) <= 3 and first.startswith(heard[:1]) and heard[-1:] in first))
    return _Test()


def _cue_switch(block: list[Sentence], addressed, limit: int) -> int | None:
    """First answer start found from wording alone, before sentence ``limit``."""
    words = 0
    for i in range(min(limit, len(block))):
        if words >= 15 and _BARE_THANKS.match(block[i].text) and i + 1 < len(block):
            return i + 1
        if words >= 15 and addressed.search(block[i].text):
            return i
        words += len(block[i].text.split())
    return None


def _roles(block: list[Sentence], analyst: str | None = None) -> list[str]:
    """'A' (analyst) or 'E' (executive) for each sentence of one exchange after the operator's intro."""
    if not block:
        return []
    addressed = _addressed(analyst)
    base = ["E" if s.label == "executive" else "A" if s.label == "analyst" else None for s in block]
    asks = [("?" in s.text) for s in block]
    before, total = [], 0
    for s in block:
        before.append(total)
        total += len(s.text.split())
    first_exec = next((i for i, b in enumerate(base) if b == "E"), None)
    # The executive's opening ("Thanks, Karl, for the question.") is the clearest boundary there is.
    opener = next((i for i, s in enumerate(block) if 15 <= before[i] <= 0.7 * total and addressed.search(s.text)), None)
    if opener is not None:
        switch = opener
        if switch > 0 and _ACK.match(block[switch - 1].text) and len(block[switch - 1].text.split()) <= 2:
            switch -= 1  # "Yes." then "Thank you, Joe, for the question."
    elif first_exec is not None and before[first_exec] >= 15:
        q = max((i for i in range(first_exec) if asks[i]), default=None)
        if q is not None:
            switch = q + 1
            if switch < first_exec and _BARE_THANKS.match(block[switch].text):
                switch += 1
            # "...those two questions, please. Thank you." then "Thanks, Stacey. Let me start..."
            if switch < len(block) and not _ACK.match(block[switch].text):
                for k in range(switch, min(switch + 4, len(block))):
                    if addressed.search(block[k].text):
                        switch = k
                        break
        else:
            switch = _cue_switch(block, addressed, first_exec) or first_exec
    else:
        seen, q = 0, None
        for i, s in enumerate(block):
            if asks[i] and (q is None or seen <= 0.45 * total):
                q = i
            seen += len(s.text.split())
        if q is not None:
            switch = q + 1
        else:
            # Whisper often drops the question mark; the analyst's closing "Thank you." still ends the question.
            switch = _cue_switch(block, addressed, int(len(block) * 0.6) + 1)
            if switch is None:
                return ["A"] * len(block)  # cannot tell where the answer starts: dropped by pairing
    roles = ["A"] * switch + ["E"] * (len(block) - switch)
    # The host's wrap-up ("Thanks, Carl. Operator, next question please.") and the analyst's closing
    # thanks are not part of the answer.
    end = len(block)
    while end - 1 > switch and (_MODERATION.search(block[end - 1].text) or
                                (len(block[end - 1].text.split()) <= 7 and _CLOSING.search(block[end - 1].text))):
        end -= 1
    for k in range(end, len(block)):
        roles[k] = "O"
    # Follow-ups: a run of analyst-labeled sentences after an executive-labeled stretch of the answer.
    i = switch if first_exec is not None else end
    while i < end:
        if base[i] != "A":
            i += 1
            continue
        j = i
        while j < end and base[j] in ("A", None):
            j += 1
        run = range(i, j)
        if not any(base[k] == "E" for k in range(switch, i)):
            i = j
            continue
        words = sum(len(block[k].text.split()) for k in run)
        has_question = any(asks[k] for k in run)
        if has_question or words >= 12:
            last_q = max((k for k in run if asks[k]), default=None)
            for k in run:
                roles[k] = "A"
            if last_q is not None and j < end:
                for k in range(last_q + 1, j):
                    roles[k] = "E"
        i = j
    return roles


def qa_spans(rows: list[dict], roster=None, chapters: list[dict] | None = None) -> list[Span]:
    """Operator, analyst and executive turns for the Q&A rows of one labeled call.

    ``roster`` (``people.Roster``) and the episode's ``chapters`` turn heard analyst names into
    the publisher's spelling when they match closely."""
    from earnings_signal.brief.people import Roster, chapter_analyst

    roster = roster or Roster()
    stream = sentences(rows)
    # Whisper sometimes loops on a short phrase ("Thank you. Thank you. Thank you."): keep one.
    stream = [x for i, x in enumerate(stream)
              if not (i and len(x.text.split()) <= 4 and x.text.casefold() == stream[i - 1].text.casefold())]
    intros = [(i, found) for i, s in enumerate(stream) if (found := _intro(s))]
    if not intros:
        return []
    end = len(stream)
    for i in range(intros[0][0] + 1, len(stream)):
        if _END_OF_QA.search(stream[i].text) and not _intro(stream[i]):
            end = i
            break
    spans: list[Span] = []
    bounds = [i for i, _ in intros if i < end] + [end]
    for n, (start, (heard, heard_firm)) in enumerate([x for x in intros if x[0] < end]):
        stop = bounds[n + 1]
        analyst, firm = roster.analyst(heard, heard_firm, chapter_analyst(chapters or [], stream[start].start))
        k = start + 1
        while k < stop and k <= start + 3 and OPERATOR.search(stream[k].text) and len(stream[k].text.split()) <= 12:
            k += 1
        spans.append(Span("operator", stream[start:k]))
        block = stream[k:stop]
        roles = _roles(block, analyst)
        current: Span | None = None
        for sentence, role in zip(block, roles):
            kind = {"A": "analyst", "E": "executive", "O": "operator"}[role]
            target = handoff_name(sentence.text) if kind == "executive" else None
            if current is None or current.kind != kind:
                current = Span(kind, [], analyst if kind == "analyst" else None, firm if kind == "analyst" else None)
                spans.append(current)
            current.sentences.append(sentence)
            if target:
                # The hand-off sentence ends this speaker's turn; the next sentence is the target's.
                current = Span("executive", [], handoff=target, handoff_text=sentence.text)
                spans.append(current)
    spans = [s for s in spans if s.sentences]
    if end < len(stream):
        spans.append(Span("operator", stream[end:end + 1]))
    return spans


def parsed_transcript(call_id: str, spans: list[Span], source: str = "whisper") -> ParsedTranscript:
    segments = []
    for order, span in enumerate(spans):
        if span.kind == "analyst":
            kind, role, name = "analyst_question", "analyst", canonical_name(span.analyst)
        elif span.kind == "executive":
            kind, role, name = "management_answer", "management", span.speaker or "Management"
        else:
            kind, role, name = "operator", "operator", "Operator"
        segments.append(TranscriptSegmentSchema(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{call_id}/{order}/{span.start}")), call_id=call_id,
            speaker_name=name, speaker_role=role, segment_type=kind, start_time=span.start,
            end_time=max(span.end, span.start), text=span.text, source=source))
    return ParsedTranscript(call_id=call_id, original_text="\n".join(s.text for s in segments),
                            format="podcast_whisper", segments=segments, question_answer_links=[])
