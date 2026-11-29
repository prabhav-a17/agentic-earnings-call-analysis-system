"""Standardize and locally transcribe imported Podscan audio calls."""

import argparse
from hashlib import sha256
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

from sqlalchemy import select

from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AudioFile, DataSource, EarningsCall
from earnings_signal.models import Transcript
from earnings_signal.features.pipeline import run_audio_only_feature_pipeline, run_feature_pipeline
from earnings_signal.schemas import TranscriptionResult
from earnings_signal.transcription.adapters import WhisperAdapter
from earnings_signal.validation.transcription import validate_transcription_timestamps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Process at most N eligible calls")
    parser.add_argument("--transcribe", action="store_true", help="Run local Whisper base after audio checks")
    parser.add_argument("--include-duplicates", action="store_true")
    parser.add_argument("--diarization-model", type=Path,
                        help="optional local pyannote pipeline directory; speaker roles remain unknown")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.diarization_model and not args.transcribe:
        parser.error("--diarization-model requires --transcribe")
    config = load_config(ROOT / "configs/signal_config.yaml")
    url = config.paths.database_url
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        url = "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(url)
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions() as db:
        rows = db.execute(select(AudioFile, DataSource, EarningsCall).join(
            DataSource, AudioFile.data_source_id == DataSource.id
        ).join(EarningsCall, AudioFile.call_id == EarningsCall.id).where(
            DataSource.provider_name == "podscan_rss_castify_media"
        ).order_by(EarningsCall.call_date.desc())).all()
    selected = []
    for audio, source, call in rows:
        metrics = audio.quality_metrics or {}
        if metrics.get("date_anomaly"):
            continue
        if metrics.get("duplicate_quarter") and not args.include_duplicates:
            continue
        selected.append((audio, source, call))
    if args.limit:
        selected = selected[:args.limit]
    whisper = WhisperAdapter(ROOT / "data/models/base.pt") if args.transcribe else None
    diarizer = None
    if args.diarization_model:
        model_path = args.diarization_model if args.diarization_model.is_absolute() else ROOT / args.diarization_model
        from earnings_signal.diarization.pyannote_local import PyannoteLocalDiarizationProvider
        diarizer = PyannoteLocalDiarizationProvider(model_path)
    results = []
    for index, (audio, source, call) in enumerate(selected, 1):
        source_path = Path(source.local_path)
        if not source_path.is_file():
            results.append({"call_id": call.id, "status": "audio_missing"})
            continue
        standard_path, quality, _ = process_registered_audio(
            sessions, audio.id, source_path, ROOT / "data/processed",
            ROOT / "data/outputs", config.audio.target_sample_rate,
            config.audio.minimum_duration_seconds, config.audio.maximum_silence_fraction)
        record = {"call_id": call.id, "quarter": call.fiscal_quarter,
                  "audio_quality": quality.model_dump(), "standardized_path": str(standard_path)}
        if whisper:
            transcription_path = ROOT / "data/processed" / f"{call.id}_{audio.id[:12]}_whisper_full.json"
            if transcription_path.exists():
                from earnings_signal.schemas import TranscriptionResult
                result = TranscriptionResult.model_validate_json(transcription_path.read_text(encoding="utf-8"))
            else:
                result = whisper.transcribe(standard_path, call.id)
                transcription_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
            validation = validate_transcription_timestamps(result, quality.duration_seconds)
            validation_path = transcription_path.with_name(transcription_path.stem + "_validation.json")
            if not validation_path.exists():
                validation_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
            record.update(transcription_path=str(transcription_path),
                          transcription_segments=len(result.segments),
                          timestamp_validation=validation)
            with sessions() as db:
                has_source_transcript = db.scalar(select(Transcript.id).where(
                    Transcript.call_id == call.id, Transcript.format != "whisper_json")) is not None
            if has_source_transcript:
                record["features"] = run_feature_pipeline(
                    sessions, call.id, audio.id, standard_path, result,
                    source.quality_status, artifact_dir=ROOT / "data/processed")
                record["feature_path"] = "transcript_and_audio"
            else:
                record["features"] = run_audio_only_feature_pipeline(
                    sessions, call.id, audio.id, standard_path, result,
                    source.quality_status, diarization_provider=diarizer)
                record["feature_path"] = "audio_only_speaker_unknown"
        results.append(record)
        print(f"[{index}/{len(selected)}] {call.fiscal_quarter} {quality.status} "
              f"{quality.duration_seconds/60:.1f} min" +
              (f" {record.get('transcription_segments', 0)} segments" if whisper else ""),
              flush=True)
    report = {"phase": "podscan_historical_audio", "transcription_enabled": args.transcribe,
              "selected_calls": len(selected), "completed": len(results), "results": results}
    report_path = ROOT / "data/processed" / f"podscan_nvda_audio_processing_{sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12]}.json"
    if not report_path.exists():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"phase": report["phase"], "transcription_enabled": args.transcribe,
                      "selected_calls": len(selected), "completed": len(results),
                      "report_path": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
