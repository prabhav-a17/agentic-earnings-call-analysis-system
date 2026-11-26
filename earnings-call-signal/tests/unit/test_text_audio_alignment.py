from earnings_signal.features.alignment import align_turns_to_transcription
from earnings_signal.schemas import TranscriptSegmentSchema


def turn(id, text, start=None, end=None, role="unknown"):
    return TranscriptSegmentSchema(id=id, call_id="c", segment_type="unknown", text=text,
                                   source="test", speaker_role=role, start_time=start, end_time=end)


def test_ordered_text_alignment_preserves_speaker_labels_and_times():
    pdf = [turn("p1", "Good afternoon and welcome to the call", role="operator"),
           turn("p2", "Revenue grew strongly in the quarter", role="management")]
    whisper = [turn("w1", "Good afternoon and welcome", 0, 2),
               turn("w2", "to the call", 2, 3),
               turn("w3", "Revenue grew strongly", 3, 5),
               turn("w4", "in the quarter", 5, 6)]
    aligned = align_turns_to_transcription(pdf, whisper, duration_seconds=6)
    assert len(aligned) == 2
    assert aligned[0].start_time == 0 and aligned[0].end_time == 3
    assert aligned[1].start_time == 3 and aligned[1].end_time == 6
    assert aligned[1].speaker_role == "management"
    assert aligned[1].match_coverage == 1
    assert aligned[1].status == "aligned"


def test_alignment_flags_unmatched_or_out_of_bounds_turn():
    pdf = [turn("p1", "Completely unrelated words"), turn("p2", "Closing remarks")]
    whisper = [turn("w1", "Other discussion", 0, 2), turn("w2", "Closing remarks", 3, 7)]
    aligned = align_turns_to_transcription(pdf, whisper, duration_seconds=5)
    assert aligned[0].status == "unmatched"
    assert aligned[1].status == "timestamp_invalid"
