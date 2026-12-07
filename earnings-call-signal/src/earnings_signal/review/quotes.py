"""Check that an evidence quote really appears in the answer, and find where."""

import re
import unicodedata

from earnings_signal.review.schema import Evidence, Turn


_FOLD = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-",
                       "—": "-", " ": " "})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")


def _normalized_with_map(text: str) -> tuple[str, list[int]]:
    """Lower-case, fold quotes and dashes, collapse whitespace; keep a map to original offsets."""
    out: list[str] = []
    index_map: list[int] = []
    previous_space = True
    for position, char in enumerate(text):
        folded = unicodedata.normalize("NFKC", char).translate(_FOLD).lower()
        for piece in folded:
            if piece.isspace():
                if previous_space:
                    continue
                out.append(" ")
                index_map.append(position)
                previous_space = True
            else:
                out.append(piece)
                index_map.append(position)
                previous_space = False
    while out and out[-1] == " ":
        out.pop()
        index_map.pop()
    return "".join(out), index_map


def _strip_edges(quote: str) -> str:
    return quote.strip().strip('"\'“”‘’').strip()


def locate_quote(quote: str, turns: list[Turn]) -> Evidence:
    """Find the quote in one of the answer turns. A quote with an ellipsis is accepted only
    if its longest fragment is found; that fragment becomes the highlighted span."""
    cleaned = _strip_edges(quote)
    candidates = [cleaned]
    if _ELLIPSIS.search(cleaned):
        fragments = [part for part in _ELLIPSIS.split(cleaned) if len(part.split()) >= 4]
        candidates = sorted(fragments, key=len, reverse=True)[:1]
    for candidate in candidates:
        needle, _ = _normalized_with_map(_strip_edges(candidate))
        if len(needle.split()) < 3:
            continue
        for part_index, turn in enumerate(turns):
            haystack, index_map = _normalized_with_map(turn.text)
            found = haystack.find(needle)
            if found >= 0:
                start = index_map[found]
                end = index_map[found + len(needle) - 1] + 1
                return Evidence(quote=turn.text[start:end], verified=True, part_index=part_index,
                                char_start=start, char_end=end)
    return Evidence(quote=cleaned, verified=False)


def locate_quotes(quotes: list[str], turns: list[Turn]) -> list[Evidence]:
    seen: set[tuple] = set()
    located: list[Evidence] = []
    for quote in quotes:
        if not quote or not quote.strip():
            continue
        evidence = locate_quote(quote, turns)
        key = (evidence.part_index, evidence.char_start, evidence.char_end) if evidence.verified else ("u", evidence.quote)
        if key not in seen:
            seen.add(key)
            located.append(evidence)
    return located
