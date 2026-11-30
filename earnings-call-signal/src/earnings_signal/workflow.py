"""Reproducible local orchestration helpers for historical call processing."""

from pathlib import Path
import sys
import json
from hashlib import sha256

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from earnings_signal.audio.pipeline import process_registered_audio
from earnings_signal.features.pipeline import (run_audio_only_feature_pipeline,
                                                run_feature_pipeline,
                                                run_linguistic_only)
from earnings_signal.models import AudioFile, DataSource, EarningsCall, Transcript
from earnings_signal.providers.interfaces import LinguisticProvider
from earnings_signal.schemas import TranscriptionResult
from earnings_signal.transcription.adapters import WhisperAdapter


def _command_script(command: list[str]) -> str | None:
    """Return the project script path from a batch command."""
    return next((part for part in command if part.startswith("scripts/") and part.endswith(".py")), None)


def command_call_id(command: list[str]) -> str | None:
    """Return a call ID for per-call commands, if one is present."""
    script = _command_script(command)
    if script not in {"scripts/process_registered_call.py", "scripts/calculate_baselines.py",
                      "scripts/generate_signal.py"}:
        return None
    try:
        return command[command.index("--call-id") + 1]
    except (ValueError, IndexError):
        return None


def batch_command_skip_reason(command: list[str], failed_calls: set[str],
                              replay_failed: bool = False) -> str | None:
    """Block dependent work after an upstream failure without blocking other calls."""
    script = _command_script(command)
    if replay_failed and script in {"scripts/process_registered_call.py",
                                    "scripts/calculate_baselines.py",
                                    "scripts/generate_signal.py"}:
        return "local input replay failed; per-call processing is withheld to avoid stale features"
    call_id = command_call_id(command)
    if call_id in failed_calls:
        return f"an earlier processing step failed for call {call_id}"
    return None


def execute_batch_commands(commands: list[list[str]], run_command, *, replay_failed: bool = False) -> list[dict]:
    """Run independent call pipelines while withholding dependent steps after errors."""
    failed_calls: set[str] = set()
    steps = []
    total = len(commands)
    for index, command in enumerate(commands, 1):
        skip_reason = batch_command_skip_reason(command, failed_calls, replay_failed)
        if skip_reason:
            steps.append({"command": command, "return_code": None, "skipped": True,
                          "skip_reason": skip_reason})
            continue
        result = run_command(command, index, total)
        try:
            stdout = json.loads(result.stdout) if result.stdout.strip() else None
        except json.JSONDecodeError:
            stdout = result.stdout[-2000:]
        steps.append({"command": command, "return_code": result.returncode,
                      "stdout": stdout, "stderr": result.stderr[-2000:] or None})
        if result.returncode != 0:
            failed_call_id = command_call_id(command)
            if failed_call_id:
                failed_calls.add(failed_call_id)
    return steps

def build_batch_commands(call_ids: list[str], retrospective: bool = False,
                         returns_csv: Path | None = None, train_fraction: float = 0.7,
                         python: str = sys.executable,
                         replay_local_inputs: bool = False,
                         diarization_model: Path | None = None,
                         process_calls: bool = False, transcribe: bool = False,
                         features_only: bool = False) -> list[list[str]]:
    """Build per-call processing commands, optionally without experimental scoring."""
    commands: list[list[str]] = []
    if replay_local_inputs:
        process_command = [python, "scripts/process_podscan_history.py", "--transcribe"]
        if diarization_model is not None:
            process_command.extend(["--diarization-model", str(diarization_model)])
        commands.extend([[python, "scripts/import_podscan_transcripts.py"], process_command])
    for call_id in call_ids:
        if process_calls:
            command = [python, "scripts/process_registered_call.py", "--call-id", call_id]
            if transcribe:
                command.append("--transcribe")
            if diarization_model is not None and not replay_local_inputs:
                command.extend(["--diarization-model", str(diarization_model)])
            commands.append(command)
        scripts = ("calculate_baselines.py",) if features_only else (
            "calculate_baselines.py", "generate_signal.py")
        for script in scripts:
            command = [python, f"scripts/{script}", "--call-id", call_id]
            if retrospective:
                command.append("--retrospective")
            if features_only and script == "calculate_baselines.py":
                command.extend(["--retrospective", "--allow-transcript-name-baseline"])
            commands.append(command)
    if not features_only:
        validation = [python, "scripts/validate_signals.py"]
        if returns_csv is not None:
            validation.extend(["--returns-csv", str(returns_csv),
                               "--train-fraction", str(train_fraction)])
        commands.append(validation)
    return commands


def process_registered_call(
    sessions: sessionmaker, call_id: str, processed_dir: Path, output_dir: Path,
    target_sample_rate: int, minimum_duration_seconds: float,
    maximum_silence_fraction: float, whisper_checkpoint: Path | None = None,
    diarization_provider=None, linguistic_provider: LinguisticProvider | None = None,
) -> dict:
    """Check all registered audio and optionally derive transcript/audio features."""
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with sessions() as db:
        call = db.get(EarningsCall, call_id)
        if call is None:
            raise ValueError(f"call not found: {call_id}")
        audio_rows = db.execute(select(AudioFile, DataSource).join(
            DataSource, AudioFile.data_source_id == DataSource.id
        ).where(AudioFile.call_id == call_id).order_by(AudioFile.created_at, AudioFile.id)).all()
        has_source_transcript = db.scalar(select(Transcript.id).where(
            Transcript.call_id == call_id, Transcript.format != "whisper_json")) is not None
    if not audio_rows:
        raise ValueError(f"call has no registered audio: {call_id}")
    whisper = WhisperAdapter(whisper_checkpoint) if whisper_checkpoint else None
    checkpoint_digest = None
    if whisper_checkpoint is not None:
        digest = sha256()
        with Path(whisper_checkpoint).open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)
        checkpoint_digest = digest.hexdigest()[:12]
    results = []
    for audio, source in audio_rows:
        source_path = Path(source.local_path or "")
        if not source_path.is_file():
            results.append({"audio_file_id": audio.id, "status": "audio_missing",
                            "source_path": str(source_path)})
            continue
        standard_path, quality, plots = process_registered_audio(
            sessions, audio.id, source_path, processed_dir, output_dir,
            target_sample_rate, minimum_duration_seconds, maximum_silence_fraction,
        )
        item = {"audio_file_id": audio.id, "data_source_id": source.id,
                "audio_quality": quality.model_dump(mode="json"),
                "standardized_path": str(standard_path), "plots": plots}
        feature_audio_status = (source.quality_status
                                if source.quality_status in {"synthetic_non_speech", "call_alignment_unverified"}
                                else quality.status)
        if whisper is not None:
            transcript_path = processed_dir / (
                f"{call_id}_{audio.id[:12]}_whisper_{checkpoint_digest}.json")
            if transcript_path.exists():
                transcription = TranscriptionResult.model_validate_json(
                    transcript_path.read_text(encoding="utf-8"))
            else:
                transcription = whisper.transcribe(standard_path, call_id)
                transcript_path.write_text(transcription.model_dump_json(indent=2), encoding="utf-8")
            if has_source_transcript:
                feature_result = run_feature_pipeline(
                    sessions, call_id, audio.id, standard_path, transcription,
                    feature_audio_status, artifact_dir=processed_dir,
                    linguistic_provider=linguistic_provider,
                )
                feature_mode = "transcript_and_audio"
            else:
                feature_result = run_audio_only_feature_pipeline(
                    sessions, call_id, audio.id, standard_path, transcription,
                    feature_audio_status, diarization_provider=diarization_provider,
                )
                feature_mode = "audio_only"
            item.update(transcription_path=str(transcript_path),
                        transcription_model=transcription.model_version,
                        transcription_segments=len(transcription.segments),
                        features=feature_result, feature_mode=feature_mode)
        elif has_source_transcript:
            item["features"] = run_linguistic_only(sessions, call_id, linguistic_provider)
            item["feature_mode"] = "transcript_only"
        else:
            item["feature_mode"] = "audio_quality_only"
        results.append(item)
    processing_status = ("partial" if any(item.get("status") == "audio_missing" for item in results)
                         else "completed")
    next_state = ("validation_failed" if processing_status == "partial" else
                  "features_extracted" if whisper is not None or has_source_transcript else
                  "quality_checked")
    with sessions.begin() as db:
        call = db.get(EarningsCall, call_id)
        call.workflow_state = next_state
    warnings = []
    if whisper is None:
        warnings.append("whisper_not_enabled_no_timestamped_audio_transcription")
    if not has_source_transcript:
        warnings.append("no_source_transcript_linguistic_features_unavailable")
        if whisper is not None:
            warnings.append("audio_only_speaker_identity_and_role_unknown")
    return {"call_id": call_id, "source_transcript_available": has_source_transcript,
            "transcription_enabled": whisper is not None,
            "status": processing_status, "workflow_state": next_state, "audio_files": results,
            "warnings": warnings}
