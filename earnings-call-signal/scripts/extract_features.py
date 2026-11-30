"""Run local Phase 4 feature agents without creating a company signal."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
cache_root = ROOT / "data/processed/.cache"
cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))

from sqlalchemy import func, select

from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.features.pipeline import run_feature_pipeline
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.models import AcousticFeature, LinguisticFeature, Transcript, TranscriptSegment
from earnings_signal.providers.linguistic import get_linguistic_provider
from earnings_signal.schemas import FixtureManifest, TranscriptSegmentSchema, TranscriptionResult
from earnings_signal.transcription.adapters import MockTranscriptAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/fixtures/manifest.json")
    parser.add_argument("--transcription", help="Local Whisper JSON path relative to project root")
    args = parser.parse_args()
    manifest = FixtureManifest.model_validate_json((ROOT / args.manifest).read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/signal_config.yaml")
    linguistic_provider = get_linguistic_provider(
        config.models.linguistic, config.models.linguistic_model,
        config.models.ollama_base_url, config.models.linguistic_timeout_seconds)
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        database_path = ROOT / url.removeprefix("sqlite:///").removeprefix("./")
        database_path.parent.mkdir(parents=True, exist_ok=True)
        url = "sqlite:///" + str(database_path)
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    import_local_transcript(sessions, manifest.company, manifest.call, manifest.transcript,
                            ROOT / manifest.transcript.path)
    audio_id = register_local_audio(sessions, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    standard_path, _, _ = process_registered_audio(
        sessions, audio_id, ROOT / manifest.audio.path,
        ROOT / "data/processed", ROOT / "data/outputs", config.audio.target_sample_rate,
        config.audio.minimum_duration_seconds, config.audio.maximum_silence_fraction,
    )
    transcription_path = (ROOT / args.transcription if args.transcription else
                          ROOT / "data/processed" / f"{manifest.call.id}_{audio_id[:12]}_whisper_full.json")
    if transcription_path.exists():
        transcription = TranscriptionResult.model_validate_json(transcription_path.read_text(encoding="utf-8"))
    elif manifest.audio.quality_status == "synthetic_non_speech":
        with sessions() as db:
            source_transcript = db.scalar(select(Transcript).where(
                Transcript.call_id == manifest.call.id, Transcript.format != "whisper_json"
            ))
            rows = db.scalars(select(TranscriptSegment).where(
                TranscriptSegment.transcript_id == source_transcript.id
            ).order_by(TranscriptSegment.sequence_number)).all()
            turns = [TranscriptSegmentSchema(
                id=row.id, call_id=row.call_id, speaker_id=row.speaker_id,
                speaker_name=row.speaker_name, speaker_role=row.speaker_role,
                segment_type=row.segment_type, start_time=row.start_time, end_time=row.end_time,
                text=row.text, source=row.source, confidence=row.confidence,
            ) for row in rows]
        transcription = MockTranscriptAdapter().transcribe(standard_path, turns)
    else:
        raise FileNotFoundError(f"timestamped transcription missing: {transcription_path}; run scripts/run_pipeline.py --whisper first")
    counts = run_feature_pipeline(sessions, manifest.call.id, audio_id, standard_path,
                                  transcription, manifest.audio.quality_status,
                                  artifact_dir=ROOT / "data/processed",
                                  linguistic_provider=linguistic_provider)
    with sessions() as db:
        linguistic = dict(db.execute(select(LinguisticFeature.name, func.avg(LinguisticFeature.value)).where(
            LinguisticFeature.call_id == manifest.call.id
        ).group_by(LinguisticFeature.name)).all())
        acoustic = dict(db.execute(select(AcousticFeature.name, func.avg(AcousticFeature.value)).where(
            AcousticFeature.call_id == manifest.call.id, AcousticFeature.value.is_not(None),
            AcousticFeature.method == "numpy_fft_v1+text_alignment_v1",
            AcousticFeature.quality_flag == "text_audio_aligned"
        ).group_by(AcousticFeature.name)).all())
        speaker_rows = db.execute(select(
            TranscriptSegment.speaker_name, AcousticFeature.name, func.avg(AcousticFeature.value)
        ).join(AcousticFeature, AcousticFeature.segment_id == TranscriptSegment.id).where(
            AcousticFeature.call_id == manifest.call.id,
            AcousticFeature.method == "numpy_fft_v1+text_alignment_v1",
            AcousticFeature.quality_flag == "text_audio_aligned",
            AcousticFeature.name.in_(["words_per_minute", "pause_count", "pitch_mean", "rms_energy"]),
        ).group_by(TranscriptSegment.speaker_name, AcousticFeature.name)).all()
        by_speaker = {}
        for name, feature, value in speaker_rows:
            by_speaker.setdefault(name or "Unknown", {})[feature] = value
        flags = dict(db.execute(select(AcousticFeature.quality_flag, func.count()).where(
            AcousticFeature.call_id == manifest.call.id
        ).group_by(AcousticFeature.quality_flag)).all())
    output = {
        "phase": "feature_extraction", "call_id": manifest.call.id,
        "ticker": manifest.company.ticker, "quarter": manifest.call.fiscal_quarter,
        **counts, "linguistic_feature_means": linguistic,
        "aligned_acoustic_feature_means": acoustic, "aligned_features_by_speaker": by_speaker,
        "acoustic_quality_flags": flags,
        "notes": [f"Linguistic method: {linguistic_provider.model_version}; self-reported model confidence is not calibrated.",
                  ("Synthetic tone has no speech; its acoustic values are excluded from reported means."
                   if manifest.audio.quality_status == "synthetic_non_speech" else
                   "Speaker attribution is based on high-coverage PDF/Whisper text alignment, not voice diarization."),
                  "No company signal or deception conclusion is generated."],
        "signal_status": "not_generated_phase_4",
    }
    report_path = ROOT / "data/outputs" / f"{manifest.call.id}_phase4_features_v4.json"
    if not report_path.exists():
        report_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    output["feature_summary_path"] = str(report_path)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
