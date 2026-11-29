"""Persist quality checks and reproducible audio artifacts for a registered file."""

from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from earnings_signal.audio.processing import inspect_wav, plot_audio_overview, standardize_audio
from earnings_signal.models import AudioFile
from earnings_signal.schemas import AudioQualitySchema


def process_registered_audio(
    Session: sessionmaker[Session], audio_id: str, source_path: str | Path,
    processed_dir: str | Path, output_dir: str | Path, target_sample_rate: int,
    minimum_duration_seconds: float, maximum_silence_fraction: float,
) -> tuple[Path, AudioQualitySchema, dict[str, str]]:
    source_path = Path(source_path)
    with Session() as db:
        record = db.get(AudioFile, audio_id)
        if record is None:
            raise ValueError("audio file is not registered")
        name = f"{record.call_id}_{audio_id[:12]}_{target_sample_rate}hz_mono.wav"
    standard_path = Path(processed_dir) / name
    standardize_audio(source_path, standard_path, target_sample_rate)
    quality = inspect_wav(standard_path, minimum_duration_seconds, maximum_silence_fraction)
    plots = plot_audio_overview(standard_path, output_dir)
    with Session.begin() as db:
        record = db.get(AudioFile, audio_id)
        source_metadata = dict(record.quality_metrics or {})
        record.duration_seconds = quality.duration_seconds
        record.sample_rate_hz = quality.sample_rate_hz
        record.channels = quality.channels
        record.quality_metrics = {
            **source_metadata,
            **quality.model_dump(),
            "standardized_path": str(standard_path),
            "plots": plots,
            "speaker_alignment_status": "unverified",
        }
    return standard_path, quality, plots
