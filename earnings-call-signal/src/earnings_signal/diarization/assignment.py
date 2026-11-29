"""Map anonymous diarization turns to timed transcript segments conservatively."""

from __future__ import annotations

from collections import defaultdict

from earnings_signal.models.ids import stable_id
from earnings_signal.schemas import DiarizationResult, TranscriptSegmentSchema


def assign_diarized_speakers(
    call_id: str,
    segments: list[TranscriptSegmentSchema],
    diarization: DiarizationResult,
    minimum_coverage: float = 0.5,
    minimum_margin: float = 0.15,
) -> tuple[list[TranscriptSegmentSchema], dict]:
    """Assign anonymous voice clusters only when timed overlap is decisive.

    Existing transcript speaker labels are preserved. Unknown roles and person
    identities are never inferred from the acoustic cluster.
    """
    if not 0 < minimum_coverage <= 1 or not 0 <= minimum_margin < 1:
        raise ValueError("coverage must be in (0, 1] and margin in [0, 1)")
    output = []
    assigned_count = 0
    unassigned_count = 0
    for segment in segments:
        if segment.speaker_id is not None or segment.start_time is None or segment.end_time is None:
            output.append(segment)
            if segment.speaker_id is None:
                unassigned_count += 1
            continue
        duration = segment.end_time - segment.start_time
        if duration <= 0:
            output.append(segment)
            unassigned_count += 1
            continue
        overlap_by_speaker: dict[str, float] = defaultdict(float)
        for turn in diarization.turns:
            overlap = max(0.0, min(segment.end_time, turn.end_time) -
                          max(segment.start_time, turn.start_time))
            if overlap:
                overlap_by_speaker[turn.speaker_label] += overlap
        ranked = sorted(overlap_by_speaker.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            output.append(segment)
            unassigned_count += 1
            continue
        top_label, top_overlap = ranked[0]
        second_overlap = ranked[1][1] if len(ranked) > 1 else 0.0
        if (top_overlap / duration < minimum_coverage or
                (top_overlap - second_overlap) / duration < minimum_margin):
            output.append(segment)
            unassigned_count += 1
            continue
        speaker_id = stable_id("audio_speaker_cluster", call_id, top_label)
        output.append(segment.model_copy(update={
            "speaker_id": speaker_id,
            "speaker_name": top_label,
            "speaker_role": "unknown",
            "segment_type": "unknown",
        }))
        assigned_count += 1
    warnings = ["diarization_does_not_identify_person_or_role"]
    if diarization.warnings:
        warnings.extend(diarization.warnings)
    if unassigned_count:
        warnings.append("some_segments_have_no_decisive_speaker_assignment")
    return output, {"assigned_segments": assigned_count,
                    "unassigned_segments": unassigned_count,
                    "speaker_status": "anonymous_clusters_roles_unverified",
                    "warnings": list(dict.fromkeys(warnings))}
