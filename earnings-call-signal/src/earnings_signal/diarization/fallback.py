"""No-model speaker fallback: retain transcript labels without audio identity claims."""

from pydantic import BaseModel

from earnings_signal.schemas import TranscriptSegmentSchema


class SpeakerAssignment(BaseModel):
    segment_id: str
    speaker_name: str | None
    speaker_role: str
    speaker_identification_confidence: float | None = None
    method: str


def from_transcript_labels(segments: list[TranscriptSegmentSchema]) -> list[SpeakerAssignment]:
    return [
        SpeakerAssignment(segment_id=segment.id, speaker_name=segment.speaker_name,
                          speaker_role=segment.speaker_role or "unknown",
                          speaker_identification_confidence=None,
                          method="transcript_label" if segment.speaker_name else "unknown")
        for segment in segments
    ]
