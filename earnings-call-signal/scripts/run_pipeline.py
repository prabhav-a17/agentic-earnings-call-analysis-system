"""Local transcript import and optional Phase 3 audio processing."""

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

from earnings_signal.config import load_config
from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.audio.processing import extract_clip, plot_speaker_timeline
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.ingestion.audio import register_local_audio
from earnings_signal.ingestion.transcripts import import_local_transcript
from earnings_signal.transcription.adapters import WhisperAdapter
from earnings_signal.schemas import FixtureManifest, TranscriptSegmentSchema
from earnings_signal.validation.transcription import validate_transcription_timestamps
from earnings_signal.models import TranscriptSegment
from sqlalchemy import select


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/fixtures/manifest.json",
                        help="Manifest path relative to the project root")
    parser.add_argument("--process-audio", action="store_true", help="Standardize and inspect audio; write plots")
    parser.add_argument("--whisper", action="store_true", help="Run local Whisper base model on standardized audio")
    parser.add_argument("--whisper-seconds", type=float, default=None,
                        help="Transcribe only the first N seconds as a preview")
    args = parser.parse_args()
    if args.whisper_seconds is not None and (not args.whisper or args.whisper_seconds <= 0):
        parser.error("--whisper-seconds requires --whisper and a positive duration")
    manifest = FixtureManifest.model_validate_json((ROOT / args.manifest).read_text(encoding="utf-8"))
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        db_path = ROOT / url.removeprefix("sqlite:///").removeprefix("./")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        url = "sqlite:///" + str(db_path)
    engine = create_db_engine(url)
    create_schema(engine)
    Session = session_factory(engine)
    summary = import_local_transcript(Session, manifest.company, manifest.call,
                                      manifest.transcript, ROOT / manifest.transcript.path)
    audio_id = register_local_audio(Session, manifest.call.id, manifest.audio, ROOT / manifest.audio.path)
    output = {
        "phase": "audio_pipeline" if (args.process_audio or args.whisper) else "transcript_pipeline",
        "company": manifest.company.name,
        "ticker": manifest.company.ticker,
        "quarter": manifest.call.fiscal_quarter,
        "call_id": summary.call_id,
        "transcript_segments": summary.segment_count,
        "speakers": summary.speaker_count,
        "analyst_questions": summary.question_count,
        "management_answers": summary.answer_count,
        "audio_id": audio_id,
        "audio_status": "registered_not_analyzed",
        "audio_source_quality_status": manifest.audio.quality_status,
        "signal_status": "not_generated",
    }
    if args.process_audio or args.whisper:
        standard_path, quality, plots = process_registered_audio(
            Session, audio_id, ROOT / manifest.audio.path,
            ROOT / "data/processed", ROOT / "data/outputs", config.audio.target_sample_rate,
            config.audio.minimum_duration_seconds, config.audio.maximum_silence_fraction,
        )
        output.update(audio_status=quality.status, audio_quality=quality.model_dump(), plots=plots)
        with Session() as db:
            rows = db.scalars(select(TranscriptSegment).where(TranscriptSegment.call_id == manifest.call.id).order_by(TranscriptSegment.sequence_number)).all()
            turns = [TranscriptSegmentSchema(
                id=row.id, call_id=row.call_id, speaker_id=row.speaker_id, speaker_name=row.speaker_name,
                speaker_role=row.speaker_role, segment_type=row.segment_type, start_time=row.start_time,
                end_time=row.end_time, text=row.text, source=row.source, confidence=row.confidence,
            ) for row in rows]
        if any(turn.start_time is not None and turn.end_time is not None for turn in turns):
            output["speaker_timeline"] = str(plot_speaker_timeline(turns, ROOT / "data/outputs" / f"{manifest.call.id}_speaker_timeline.png"))
        else:
            output["speaker_timeline"] = None
            output.setdefault("warnings", []).append("speaker_turn_timestamps_unavailable")
        if manifest.audio.quality_status == "synthetic_non_speech":
            output.setdefault("warnings", []).append("synthetic_audio_is_not_speech")
        if manifest.audio.quality_status == "call_alignment_unverified":
            output.setdefault("warnings", []).append("audio_transcript_alignment_unverified")
        if args.whisper:
            transcription_path = standard_path
            if args.whisper_seconds is not None:
                seconds = min(args.whisper_seconds, quality.duration_seconds)
                transcription_path = ROOT / "data/processed" / f"{manifest.call.id}_{audio_id[:12]}_preview_{seconds:g}s.wav"
                if not transcription_path.exists():
                    extract_clip(standard_path, transcription_path, 0, seconds)
            result_path = ROOT / "data/processed" / f"{manifest.call.id}_{audio_id[:12]}_whisper_{args.whisper_seconds or 'full'}.json"
            if result_path.exists():
                from earnings_signal.schemas import TranscriptionResult
                result = TranscriptionResult.model_validate_json(result_path.read_text(encoding="utf-8"))
            else:
                result = WhisperAdapter(ROOT / "data/models/base.pt").transcribe(transcription_path, manifest.call.id)
                result_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            output.update(transcription_mode=result.mode, transcription_segments=len(result.segments),
                          transcription_path=str(result_path), transcription_scope="preview" if args.whisper_seconds else "full_call")
            validation = validate_transcription_timestamps(result, seconds if args.whisper_seconds else quality.duration_seconds)
            validation_path = result_path.with_name(result_path.stem + "_validation.json")
            if not validation_path.exists():
                validation_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
            output["transcription_timestamp_validation"] = validation
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
