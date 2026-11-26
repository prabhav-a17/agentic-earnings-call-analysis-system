"""Check transcription timestamps before they can be used as audio evidence."""

from earnings_signal.schemas import TranscriptionResult


def validate_transcription_timestamps(result: TranscriptionResult, audio_duration_seconds: float, tolerance_seconds: float = 0.5) -> dict:
    invalid = [
        segment.id for segment in result.segments
        if segment.start_time is not None and segment.end_time is not None
        and (segment.start_time < 0 or segment.end_time < segment.start_time
             or segment.end_time > audio_duration_seconds + tolerance_seconds)
    ]
    missing = sum(segment.start_time is None or segment.end_time is None for segment in result.segments)
    return {
        "status": "warning" if invalid or missing else "passed",
        "invalid_segment_ids": invalid,
        "missing_timestamp_count": missing,
        "audio_duration_seconds": audio_duration_seconds,
        "tolerance_seconds": tolerance_seconds,
    }
