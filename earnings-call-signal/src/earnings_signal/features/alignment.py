"""Monotonic text alignment between labeled PDF turns and timed Whisper segments."""

from difflib import SequenceMatcher
import re
from typing import Literal

from pydantic import BaseModel, Field

from earnings_signal.schemas import TranscriptSegmentSchema


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


class AlignedTurn(BaseModel):
    segment_id: str
    speaker_name: str | None
    speaker_role: str
    start_time: float | None
    end_time: float | None
    match_coverage: float = Field(ge=0, le=1)
    matched_whisper_segment_ids: list[str]
    status: Literal["aligned", "low_coverage", "unmatched", "timestamp_invalid"]


def align_turns_to_transcription(
    labeled_turns: list[TranscriptSegmentSchema], timed_segments: list[TranscriptSegmentSchema],
    duration_seconds: float, minimum_coverage: float = 0.8,
) -> list[AlignedTurn]:
    """Use exact matching words in order; reject weak and out-of-range mappings."""
    left_words, left_owners = [], []
    for index, segment in enumerate(labeled_turns):
        tokens = _words(segment.text)
        left_words.extend(tokens)
        left_owners.extend([index] * len(tokens))
    right_words, right_owners = [], []
    for index, segment in enumerate(timed_segments):
        tokens = _words(segment.text)
        right_words.extend(tokens)
        right_owners.extend([index] * len(tokens))
    matched: list[list[int]] = [[] for _ in labeled_turns]
    for block in SequenceMatcher(None, left_words, right_words, autojunk=True).get_matching_blocks():
        for offset in range(block.size):
            matched[left_owners[block.a + offset]].append(right_owners[block.b + offset])
    output = []
    for index, segment in enumerate(labeled_turns):
        indices = sorted(set(matched[index]))
        coverage = len(matched[index]) / max(1, len(_words(segment.text)))
        if not indices:
            start = end = None
            status = "unmatched"
        else:
            start = timed_segments[indices[0]].start_time
            end = timed_segments[indices[-1]].end_time
            if start is None or end is None or start < 0 or end <= start or end > duration_seconds:
                status = "timestamp_invalid"
            elif coverage < minimum_coverage:
                status = "low_coverage"
            else:
                status = "aligned"
        output.append(AlignedTurn(
            segment_id=segment.id, speaker_name=segment.speaker_name,
            speaker_role=segment.speaker_role or "unknown",
            start_time=start, end_time=end, match_coverage=round(coverage, 3),
            matched_whisper_segment_ids=[timed_segments[i].id for i in indices],
            status=status,
        ))
    return output
