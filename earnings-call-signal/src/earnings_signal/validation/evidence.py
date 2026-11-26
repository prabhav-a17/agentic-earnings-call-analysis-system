"""Exact transcript evidence checks; no approximate quote matching."""


def verify_evidence_span(segment_text: str, quote: str, char_start: int, char_end: int) -> bool:
    return (
        bool(quote) and 0 <= char_start < char_end <= len(segment_text)
        and segment_text[char_start:char_end] == quote
    )
