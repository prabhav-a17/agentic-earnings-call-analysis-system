"""Historical executive comparison using only earlier, source-available calls."""

from datetime import datetime
from hashlib import sha256
import json
from math import isfinite

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased, sessionmaker

from earnings_signal.baselines.calculation import calculate_baseline
from earnings_signal.models import (AcousticFeature, AudioFile, Company, DataSource,
                                    EarningsCall, HistoricalBaseline, LinguisticFeature,
                                    Speaker, Transcript, TranscriptSegment)
from earnings_signal.models.ids import stable_id


VERSION = "historical_baseline_v1"
LINGUISTIC_NAMES = ("directness", "linguistic_evasiveness", "hedging",
                    "topic_avoidance", "unanswered_questions")
ACOUSTIC_NAMES = ("segment_duration", "words_per_minute", "speaking_rate",
                  "pause_count", "average_pause_duration", "long_pause_count",
                  "pitch_mean", "pitch_variance", "pitch_range", "rms_energy", "vocal_energy")


def _speaker_name(name: str | None) -> str:
    return " ".join((name or "").casefold().split())


def _average(values: list[float]) -> float | None:
    valid = [float(value) for value in values if value is not None and isfinite(value)]
    return sum(valid) / len(valid) if valid else None


def _feature_value(
    db: Session, call_id: str, speaker_id: str, kind: str, name: str,
    available_by: datetime | None, allow_retrospective_sources: bool = False,
) -> tuple[float | None, list[AudioFile], bool]:
    """Aggregate segments within a call before the call enters the history."""
    source = aliased(DataSource)
    if kind == "linguistic":
        statement = (select(LinguisticFeature.value, source.collected_at)
                     .join(TranscriptSegment, LinguisticFeature.segment_id == TranscriptSegment.id)
                     .join(Transcript, TranscriptSegment.transcript_id == Transcript.id)
                     .join(source, Transcript.data_source_id == source.id)
                     .where(LinguisticFeature.call_id == call_id,
                            TranscriptSegment.speaker_id == speaker_id,
                            LinguisticFeature.name == name,
                            LinguisticFeature.method == "local_rules_v1",
                            LinguisticFeature.quality_flag == "heuristic_low_confidence"))
        rows = db.execute(statement).all()
        selected = [(value, collected) for value, collected in rows
                    if available_by is None or collected <= available_by or allow_retrospective_sources]
        late_used = any(available_by is not None and collected > available_by
                        for _, collected in selected)
        return _average([value for value, _ in selected]), [], late_used
    audio_source = aliased(DataSource)
    statement = (select(AcousticFeature.value, source.collected_at,
                        audio_source.collected_at, AudioFile)
                 .join(TranscriptSegment, AcousticFeature.segment_id == TranscriptSegment.id)
                 .join(Transcript, TranscriptSegment.transcript_id == Transcript.id)
                 .join(source, Transcript.data_source_id == source.id)
                 .join(AudioFile, AcousticFeature.audio_file_id == AudioFile.id)
                 .join(audio_source, AudioFile.data_source_id == audio_source.id)
                 .where(AcousticFeature.call_id == call_id,
                        TranscriptSegment.speaker_id == speaker_id,
                        AcousticFeature.name == name,
                        AcousticFeature.method == "numpy_fft_v1+text_alignment_v1",
                        AcousticFeature.quality_flag == "text_audio_aligned"))
    rows = [(value, audio, transcript_collected, audio_collected)
            for value, transcript_collected, audio_collected, audio in db.execute(statement)
            if available_by is None or allow_retrospective_sources or
            (transcript_collected <= available_by and audio_collected <= available_by)]
    late_used = any(available_by is not None and
                    (transcript_collected > available_by or audio_collected > available_by)
                    for _, _, transcript_collected, audio_collected in rows)
    return (_average([value for value, _, _, _ in rows]),
            list({audio.id: audio for _, audio, _, _ in rows}.values()), late_used)


def _audio_comparable(current: list[AudioFile], historical: list[AudioFile],
                      max_silence_delta: float) -> bool:
    if not current or not historical:
        return False
    for now in current:
        for old in historical:
            now_metrics, old_metrics = now.quality_metrics or {}, old.quality_metrics or {}
            if (now_metrics.get("status") != "ok" or old_metrics.get("status") != "ok" or
                    now.sample_rate_hz != old.sample_rate_hz or now.channels != old.channels):
                return False
            now_silence, old_silence = now_metrics.get("silence_fraction"), old_metrics.get("silence_fraction")
            if now_silence is None or old_silence is None or abs(now_silence - old_silence) > max_silence_delta:
                return False
    return True


def run_baseline_pipeline(
    sessions: sessionmaker[Session], call_id: str, minimum_observations: int,
    max_silence_fraction_delta: float = 0.2,
    allow_retrospective_sources: bool = False,
) -> dict:
    """Persist one baseline per management speaker and feature; return z-scores separately."""
    if minimum_observations < 2:
        raise ValueError("minimum_observations must be at least two")
    with sessions.begin() as db:
        target = db.get(EarningsCall, call_id)
        if target is None:
            raise ValueError(f"call not found: {call_id}")
        company = db.get(Company, target.company_id)
        speakers = db.scalars(select(Speaker).where(Speaker.call_id == call_id,
                                                    Speaker.role == "management").order_by(Speaker.name)).all()
        older_calls = db.scalars(select(EarningsCall).where(
            EarningsCall.company_id == target.company_id,
            EarningsCall.call_date < target.call_date,
            EarningsCall.data_quality_status != "date_anomaly",
        ).order_by(EarningsCall.call_date, EarningsCall.id)).all()
        older_speakers = db.scalars(select(Speaker).join(EarningsCall, Speaker.call_id == EarningsCall.id).where(
            EarningsCall.company_id == target.company_id,
            EarningsCall.call_date < target.call_date,
        )).all()
        by_call = {}
        for speaker in older_speakers:
            by_call.setdefault(speaker.call_id, []).append(speaker)
        output = []
        for speaker in speakers:
            name_key = _speaker_name(speaker.name)
            if not name_key:
                continue
            role_changed = any(
                _speaker_name(old.name) == name_key and old.role != speaker.role
                for old in older_speakers
            )
            for kind, names in (("linguistic", LINGUISTIC_NAMES), ("acoustic", ACOUSTIC_NAMES)):
                for name in names:
                    current, current_audio, _ = _feature_value(db, call_id, speaker.id, kind, name, None)
                    history = []
                    audio_shift = False
                    retrospective_used = False
                    for old_call in older_calls:
                        matches = [old for old in by_call.get(old_call.id, [])
                                   if _speaker_name(old.name) == name_key and old.role == speaker.role]
                        if len(matches) != 1:
                            continue
                        value, old_audio, late_source = _feature_value(
                            db, old_call.id, matches[0].id, kind, name, target.call_date,
                            allow_retrospective_sources)
                        if value is None:
                            continue
                        if kind == "acoustic" and not _audio_comparable(
                                current_audio, old_audio, max_silence_fraction_delta):
                            audio_shift = True
                            continue
                        history.append((old_call.id, value))
                        retrospective_used = retrospective_used or late_source
                    result = calculate_baseline(current, history, minimum_observations)
                    flags = list(result.quality_flags)
                    if role_changed:
                        flags.append("role_changed")
                    if speaker.identity_confidence is None or speaker.identity_confidence < 0.8:
                        flags.append("speaker_identity_unverified")
                    if audio_shift:
                        flags.append("audio_quality_changed")
                    if retrospective_used:
                        flags.append("retrospective_source")
                    feature_name = f"{kind}:{name}"
                    base_id = stable_id("historical_baseline", VERSION, call_id, speaker.id, feature_name)
                    revision_payload = {
                        "current": result.current_value, "mean": result.mean,
                        "std": result.standard_deviation, "count": result.observation_count,
                        "sources": result.source_call_ids, "flags": flags,
                        "minimum_observations": minimum_observations,
                        "max_silence_fraction_delta": max_silence_fraction_delta,
                        "allow_retrospective_sources": allow_retrospective_sources,
                    }
                    revision = sha256(json.dumps(revision_payload, sort_keys=True).encode()).hexdigest()[:16]
                    baseline_id = stable_id("historical_baseline", VERSION, call_id, speaker.id,
                                            feature_name, revision)
                    stored = db.get(HistoricalBaseline, baseline_id)
                    # Preserve Phase 5's original ID when its calculation still matches.
                    legacy = db.get(HistoricalBaseline, base_id)
                    if (legacy is not None and legacy.mean == result.mean and
                            legacy.standard_deviation == result.standard_deviation and
                            legacy.observation_count == result.observation_count and
                            legacy.source_call_ids == result.source_call_ids and
                            legacy.quality_flag == (flags[0] if flags else "ok")):
                        baseline_id = base_id
                        stored = legacy
                    if stored is None:
                        db.add(HistoricalBaseline(
                            id=baseline_id, speaker_id=speaker.id, feature_name=feature_name,
                            as_of=target.call_date, mean=result.mean,
                            standard_deviation=result.standard_deviation,
                            observation_count=result.observation_count,
                            quality_flag=flags[0] if flags else "ok",
                            source_call_ids=result.source_call_ids,
                        ))
                    output.append({
                        "speaker_id": speaker.id, "speaker_name": speaker.name,
                        "speaker_role": speaker.role, "feature_name": feature_name,
                        "current_value": result.current_value, "historical_mean": result.mean,
                        "historical_standard_deviation": result.standard_deviation,
                        "z_score": result.z_score, "observation_count": result.observation_count,
                        "source_call_ids": result.source_call_ids, "quality_flags": flags,
                        "baseline_id": baseline_id,
                    })
    return {
        "phase": "historical_baselines", "version": VERSION,
        "call_id": call_id, "ticker": company.ticker,
        "minimum_observations": minimum_observations,
        "status": ("retrospective_unverified" if any(
            item["z_score"] is not None and "retrospective_source" in item["quality_flags"]
            for item in output) else
            "available" if any(item["z_score"] is not None for item in output)
            else "insufficient_history"),
        "allow_retrospective_sources": allow_retrospective_sources,
        "features": output,
        "signal_status": "not_generated_phase_5",
    }
