from earnings_signal.diarization.assignment import assign_diarized_speakers
from earnings_signal.diarization.pyannote_local import PyannoteLocalDiarizationProvider
from earnings_signal.schemas import DiarizationResult, DiarizedTurn, TranscriptSegmentSchema


def _segment(segment_id, start, end):
    return TranscriptSegmentSchema(
        id=segment_id, call_id="call-1", speaker_role="unknown", segment_type="unknown",
        start_time=start, end_time=end, text="recognized words", source="whisper:base")


def test_diarization_assigns_anonymous_clusters_without_guessing_roles():
    transcript = [_segment("seg-1", 0.0, 2.0), _segment("seg-2", 2.0, 4.0)]
    diarization = DiarizationResult(
        provider="pyannote_local", model_version="community-1-local",
        turns=[DiarizedTurn(start_time=0.0, end_time=2.0, speaker_label="SPEAKER_00"),
               DiarizedTurn(start_time=2.0, end_time=4.0, speaker_label="SPEAKER_01")])
    assigned, summary = assign_diarized_speakers("call-1", transcript, diarization)
    assert assigned[0].speaker_id and assigned[0].speaker_id != assigned[1].speaker_id
    assert assigned[0].speaker_name == "SPEAKER_00"
    assert assigned[0].speaker_role == assigned[1].speaker_role == "unknown"
    assert summary["assigned_segments"] == 2
    assert "diarization_does_not_identify_person_or_role" in summary["warnings"]


def test_low_coverage_or_tied_turns_remain_unassigned():
    transcript = [_segment("ambiguous", 0.0, 4.0), _segment("untimed", None, None)]
    diarization = DiarizationResult(
        provider="mock", model_version="mock-v1",
        turns=[DiarizedTurn(start_time=0.0, end_time=2.0, speaker_label="SPEAKER_00"),
               DiarizedTurn(start_time=2.0, end_time=4.0, speaker_label="SPEAKER_01")])
    assigned, summary = assign_diarized_speakers("call-1", transcript, diarization)
    assert all(segment.speaker_id is None for segment in assigned)
    assert summary["unassigned_segments"] == 2


def test_local_pyannote_adapter_rejects_remote_model_references():
    try:
        PyannoteLocalDiarizationProvider("pyannote/speaker-diarization-community-1")
    except ValueError as error:
        assert "local directory" in str(error)
    else:
        raise AssertionError("remote model references must not be accepted")
