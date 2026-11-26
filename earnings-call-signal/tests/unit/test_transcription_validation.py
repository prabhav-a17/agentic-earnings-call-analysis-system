from pathlib import Path

from earnings_signal.schemas import TranscriptSegmentSchema, TranscriptionResult
from earnings_signal.validation.transcription import validate_transcription_timestamps
from earnings_signal.audio.processing import plot_speaker_timeline


def test_out_of_bounds_transcription_timestamp_is_flagged():
    segments = [
        TranscriptSegmentSchema(id="s1", call_id="c", segment_type="unknown", text="First", source="whisper", start_time=0, end_time=5),
        TranscriptSegmentSchema(id="s2", call_id="c", segment_type="unknown", text="Last", source="whisper", start_time=9, end_time=12),
    ]
    result = TranscriptionResult(mode="whisper", model_version="base", segments=segments)
    check = validate_transcription_timestamps(result, audio_duration_seconds=10)
    assert check["status"] == "warning"
    assert check["invalid_segment_ids"] == ["s2"]
    assert segments[1].end_time == 12


def test_speaker_timeline_uses_only_timestamped_turns(tmp_path):
    segments = [
        TranscriptSegmentSchema(id="s1", call_id="c", speaker_name="A", speaker_role="management", segment_type="prepared_remarks", text="Opening", source="test", start_time=0, end_time=2),
        TranscriptSegmentSchema(id="s2", call_id="c", speaker_name="B", speaker_role="analyst", segment_type="analyst_question", text="Question", source="test"),
    ]
    path = plot_speaker_timeline(segments, tmp_path / "timeline.png")
    assert Path(path).exists()
