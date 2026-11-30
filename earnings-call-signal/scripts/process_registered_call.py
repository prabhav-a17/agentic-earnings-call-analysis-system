"""Process a database-registered call's local audio and available transcript."""

import argparse
from datetime import datetime, timezone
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
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.workflow import process_registered_call
from earnings_signal.providers.linguistic import get_linguistic_provider


def _database_url(url: str) -> str:
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        return "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///./").removeprefix("sqlite:///"))
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", required=True)
    parser.add_argument("--transcribe", action="store_true",
                        help="run local Whisper using data/models/base.pt")
    parser.add_argument("--diarization-model", type=Path,
                        help="optional local pyannote pipeline directory; only for audio-only calls")
    args = parser.parse_args()
    if args.diarization_model and not args.transcribe:
        parser.error("--diarization-model requires --transcribe")
    config = load_config(ROOT / "configs/signal_config.yaml")
    checkpoint = ROOT / "data/models/base.pt" if args.transcribe else None
    if checkpoint is not None and not checkpoint.is_file():
        parser.error(f"local Whisper checkpoint missing: {checkpoint}; place the authorized model file locally")
    diarizer = None
    if args.diarization_model:
        diarization_path = (args.diarization_model if args.diarization_model.is_absolute()
                            else ROOT / args.diarization_model)
        if not (diarization_path.is_dir() and (diarization_path / "config.yaml").is_file()):
            parser.error("--diarization-model must be a local pipeline directory containing config.yaml")
        from earnings_signal.diarization.pyannote_local import PyannoteLocalDiarizationProvider
        diarizer = PyannoteLocalDiarizationProvider(diarization_path)
    engine = create_db_engine(_database_url(config.paths.database_url))
    create_schema(engine)
    result = process_registered_call(
        session_factory(engine), args.call_id, ROOT / "data/processed", ROOT / "data/outputs",
        config.audio.target_sample_rate, config.audio.minimum_duration_seconds,
        config.audio.maximum_silence_fraction, checkpoint, diarizer,
        get_linguistic_provider(config.models.linguistic, config.models.linguistic_model,
                                config.models.ollama_base_url, config.models.linguistic_timeout_seconds),
    )
    completed = datetime.now(timezone.utc)
    result["run_at"] = completed.isoformat()
    output = ROOT / "data/outputs" / f"{args.call_id}_processing_{completed:%Y%m%dT%H%M%S%fZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result["report_path"] = str(output)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
