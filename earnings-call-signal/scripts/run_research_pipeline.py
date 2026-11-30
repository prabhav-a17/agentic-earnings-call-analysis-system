"""Generate baseline/signal artifacts for stored calls, then validate the batch."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
cache_root = ROOT / "data/processed/.cache"
cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root))

from sqlalchemy import func, select

from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (AcousticFeature, AgentRun, AudioFile, Company, DataSource,
                                    EarningsCall, HistoricalBaseline, LinguisticFeature,
                                    Signal, Speaker, Transcript, TranscriptSegment)
from earnings_signal.workflow import build_batch_commands, execute_batch_commands


def _database_url(url: str) -> str:
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        return "sqlite:///" + str(ROOT / url.removeprefix("sqlite:///").removeprefix("./"))
    return url


def _hash_path(path: Path) -> str:
    digest = sha256()
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    for item in files:
        label = item.name if path.is_file() else item.relative_to(path).as_posix()
        digest.update(label.encode())
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _iso_utc(value: datetime) -> str:
    """Serialize SQLite's naive UTC datetimes with an explicit UTC offset."""
    normalized = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    return normalized.isoformat()


def _returns_dataset_lineage(returns_csv: Path | None) -> dict | None:
    """Fingerprint outcome labels and include their source-license sidecar when present."""
    if returns_csv is None:
        return None
    result = {"path": str(returns_csv),
              "sha256": sha256(returns_csv.read_bytes()).hexdigest(),
              "manifest_path": None, "manifest_sha256": None,
              "source_metadata": None,
              "warnings": ["returns_manifest_missing: price-source provenance was not supplied"]}
    manifest_path = returns_csv.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        return result
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        result["warnings"] = [f"returns_manifest_unreadable: {type(exc).__name__}"]
        return result
    result.update({"manifest_path": str(manifest_path),
                   "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
                   "source_metadata": manifest.get("price_source"),
                   "warnings": list(manifest.get("warnings") or [])})
    if not (manifest.get("price_source") or {}).get("metadata_complete", False):
        result["warnings"].append("returns_manifest_provenance_incomplete")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", action="append",
                        help="process only this call; repeat to select several (default: all stored calls)")
    parser.add_argument("--replay-local-inputs", action="store_true",
                        help="reimport available local PDFs, rerun local audio checks and Whisper, and refresh features")
    parser.add_argument("--process-calls", action="store_true",
                        help="run audio quality checks and transcript features for selected registered calls")
    parser.add_argument("--features-only", action="store_true",
                        help="extract descriptive features and baselines without generating a composite signal")
    parser.add_argument("--transcribe", action="store_true",
                        help="also run local Whisper (requires --process-calls and data/models/base.pt)")
    parser.add_argument("--diarization-model", type=Path,
                        help="optional local pyannote pipeline directory for audio-only call processing")
    parser.add_argument("--retrospective", action="store_true",
                        help="allow backfilled sources collected after each call; they remain flagged")
    parser.add_argument("--returns-csv", type=Path,
                        help="optional offline forward-return dataset for final research evaluation")
    parser.add_argument("--train-fraction", type=float, default=0.7)
    args = parser.parse_args()
    if not 0.5 <= args.train_fraction < 1:
        parser.error("--train-fraction must be in [0.5, 1)")
    if args.replay_local_inputs and args.call_id:
        parser.error("--replay-local-inputs processes the full stored Podscan audio set; omit --call-id")
    if args.transcribe and not (args.process_calls or args.replay_local_inputs):
        parser.error("--transcribe requires --process-calls or --replay-local-inputs")
    if args.diarization_model and not (args.process_calls or args.replay_local_inputs):
        parser.error("--diarization-model requires --process-calls or --replay-local-inputs")
    if args.replay_local_inputs and args.process_calls:
        parser.error("--replay-local-inputs already processes the stored audio; do not combine it with --process-calls")

    config = load_config(ROOT / "configs/signal_config.yaml")
    started = datetime.now(timezone.utc)
    started_at = started.isoformat()
    run_token = started.strftime("%Y%m%dT%H%M%S%fZ")
    config_bytes = (ROOT / "configs/signal_config.yaml").read_bytes()
    engine = create_db_engine(_database_url(config.paths.database_url))
    create_schema(engine)
    sessions = session_factory(engine)
    steps = []
    model_path = ROOT / "data/models/base.pt"
    if args.replay_local_inputs or args.transcribe:
        if not model_path.is_file():
            parser.error(f"local Whisper checkpoint missing: {model_path}; place the authorized model file locally")
    diarization_path = None
    if args.diarization_model:
        diarization_path = (args.diarization_model if args.diarization_model.is_absolute()
                            else ROOT / args.diarization_model)
        if not (diarization_path.is_dir() and (diarization_path / "config.yaml").is_file()):
            parser.error("--diarization-model must point to a local pyannote pipeline directory containing config.yaml")
    if args.replay_local_inputs:
        replay_commands = build_batch_commands([], python=sys.executable,
                                               replay_local_inputs=True,
                                               diarization_model=(diarization_path if diarization_path else None))[:2]
        replay_failed = False
        for index, command in enumerate(replay_commands, 1):
            if replay_failed:
                steps.append({"command": command, "return_code": None, "skipped": True,
                              "skip_reason": "an earlier local input replay step failed"})
                continue
            print(f"[local input {index}/{len(replay_commands)}] {' '.join(command[1:])}", flush=True)
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
            try:
                stdout = json.loads(result.stdout) if result.stdout.strip() else None
            except json.JSONDecodeError:
                stdout = result.stdout[-2000:]
            steps.append({"command": command, "return_code": result.returncode,
                          "stdout": stdout, "stderr": result.stderr[-2000:] or None})
            replay_failed = result.returncode != 0
    with sessions() as db:
        query = select(EarningsCall).order_by(EarningsCall.call_date, EarningsCall.id)
        if args.call_id:
            query = query.where(EarningsCall.id.in_(args.call_id))
        calls = db.scalars(query).all()
        call_ids = [call.id for call in calls]
    if args.call_id:
        missing = sorted(set(args.call_id) - set(call_ids))
        if missing:
            parser.error(f"unknown call IDs: {', '.join(missing)}")
    if not call_ids and not (args.replay_local_inputs and replay_failed):
        parser.error("no calls found; import calls before running the research pipeline")

    returns_csv = None
    if args.returns_csv:
        returns_csv = args.returns_csv if args.returns_csv.is_absolute() else ROOT / args.returns_csv
        if not returns_csv.is_file():
            parser.error(f"returns CSV not found: {returns_csv}")
    commands = build_batch_commands(
        call_ids, args.retrospective, returns_csv, args.train_fraction, sys.executable,
        process_calls=args.process_calls, transcribe=args.transcribe,
        diarization_model=diarization_path,
        features_only=args.features_only,
    )
    def run_batch_command(command, index, total):
        print(f"[{index}/{total}] {' '.join(command[1:4])}", flush=True)
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)

    steps.extend(execute_batch_commands(
        commands, run_batch_command,
        replay_failed=args.replay_local_inputs and replay_failed,
    ))

    output_path = ROOT / "data/outputs" / f"research_batch_{run_token}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    code_paths = sorted([*ROOT.joinpath("src").rglob("*.py"),
                         *ROOT.joinpath("src").rglob("*.html"),
                         *ROOT.joinpath("scripts").glob("*.py"),
                         *ROOT.joinpath("migrations").rglob("*.py"),
                         *ROOT.joinpath("migrations").glob("*.mako"),
                         *ROOT.joinpath("configs").rglob("*.yaml"),
                         *ROOT.joinpath("configs").rglob("*.json"),
                         ROOT / "alembic.ini", ROOT / "requirements.txt",
                         ROOT / "pyproject.toml"])
    code_hash = sha256()
    for path in code_paths:
        code_hash.update(path.relative_to(ROOT).as_posix().encode())
        code_hash.update(path.read_bytes())
    git_commit_result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       capture_output=True, text=True, check=False)
    git_status_result = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                       capture_output=True, text=True, check=False)
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "sqlalchemy", "alembic", "pydantic",
                    "librosa", "openai-whisper", "faster-whisper", "pyannote.audio",
                    "praat-parselmouth", "fastapi"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    completed_at = datetime.now(timezone.utc).isoformat()
    model_artifacts = {}
    if args.transcribe or args.replay_local_inputs:
        model_path = ROOT / "data/models/base.pt"
        model_artifacts["whisper"] = {"path": str(model_path.relative_to(ROOT)),
                                       "sha256": _hash_path(model_path)}
    if args.diarization_model:
        model_path = diarization_path
        model_artifacts["diarization"] = {
            "path": str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path),
            "sha256": _hash_path(model_path),
        }
    with sessions() as db:
        call_rows = db.execute(select(EarningsCall, Company).join(
            Company, EarningsCall.company_id == Company.id
        ).where(EarningsCall.id.in_(call_ids))).all()
        sources = db.scalars(select(DataSource).where(DataSource.call_id.in_(call_ids))).all()
        audio_rows = db.scalars(select(AudioFile).where(AudioFile.call_id.in_(call_ids))).all()
        transcripts = db.scalars(select(Transcript).where(Transcript.call_id.in_(call_ids))).all()
        segment_counts = dict(db.execute(
            select(TranscriptSegment.call_id, func.count(TranscriptSegment.id))
            .where(TranscriptSegment.call_id.in_(call_ids)).group_by(TranscriptSegment.call_id)
        ).all())
        linguistic_counts = dict(db.execute(
            select(LinguisticFeature.call_id, func.count(LinguisticFeature.id))
            .where(LinguisticFeature.call_id.in_(call_ids)).group_by(LinguisticFeature.call_id)
        ).all())
        acoustic_counts = dict(db.execute(
            select(AcousticFeature.call_id, func.count(AcousticFeature.id))
            .where(AcousticFeature.call_id.in_(call_ids)).group_by(AcousticFeature.call_id)
        ).all())
        agent_runs = db.scalars(select(AgentRun).where(AgentRun.call_id.in_(call_ids))
                                .order_by(AgentRun.call_id, AgentRun.started_at)).all()
        signals = db.scalars(select(Signal).where(Signal.call_id.in_(call_ids))
                             .order_by(Signal.call_id, Signal.created_at, Signal.id)).all()
        speakers = db.scalars(select(Speaker).where(Speaker.call_id.in_(call_ids))).all()
        baselines = db.scalars(select(HistoricalBaseline)
                               .join(Speaker, HistoricalBaseline.speaker_id == Speaker.id)
                               .where(Speaker.call_id.in_(call_ids))
                               .order_by(Speaker.call_id, HistoricalBaseline.as_of,
                                         HistoricalBaseline.feature_name,
                                         HistoricalBaseline.speaker_id)).all()
    audio_by_source = {audio.data_source_id: audio for audio in audio_rows}
    speaker_call_ids = {speaker.id: speaker.call_id for speaker in speakers}
    transcripts_by_call = {}
    for transcript in transcripts:
        transcripts_by_call[transcript.call_id] = transcripts_by_call.get(transcript.call_id, 0) + 1
    call_by_id = {call.id: (call, company) for call, company in call_rows}
    feature_coverage = [{
        "call_id": call_id,
        "ticker": call_by_id[call_id][1].ticker,
        "fiscal_quarter": call_by_id[call_id][0].fiscal_quarter,
        "call_date": _iso_utc(call_by_id[call_id][0].call_date),
        "transcript_count": transcripts_by_call.get(call_id, 0),
        "transcript_segment_count": segment_counts.get(call_id, 0),
        "linguistic_feature_count": linguistic_counts.get(call_id, 0),
        "acoustic_feature_count": acoustic_counts.get(call_id, 0),
        "has_research_features": bool(linguistic_counts.get(call_id, 0) or acoustic_counts.get(call_id, 0)),
    } for call_id in call_ids]
    summary = {"manifest_version": 2, "run_id": run_token,
               "started_at": started_at, "completed_at": completed_at,
               "call_ids_chronological": call_ids,
               "local_inputs_replayed": args.replay_local_inputs,
               "registered_calls_processed": args.process_calls,
               "transcription_enabled": args.transcribe or args.replay_local_inputs,
               "retrospective_sources_allowed": args.retrospective,
               "model_artifacts": model_artifacts,
               "returns_dataset": _returns_dataset_lineage(returns_csv),
               "config_sha256": sha256(config_bytes).hexdigest(),
               "code_snapshot_sha256": code_hash.hexdigest(),
               "git_commit": git_commit_result.stdout.strip() or None,
               "git_worktree_dirty": bool(git_status_result.stdout.strip()),
               "dependency_versions": packages,
               "source_records": [{"source_id": source.id, "call_id": source.call_id,
                                   "provider": source.provider_name, "source_url": source.source_url,
                                   "collected_at": _iso_utc(source.collected_at),
                                   "rss_published_at": ((audio_by_source[source.id].quality_metrics or {})
                                                        .get("rss_published_at")
                                                        if source.id in audio_by_source else None),
                                   "content_hash": source.content_hash,
                                   "quality_status": source.quality_status,
                                   "licensing_notes": source.licensing_notes}
                                  for source in sources],
               "agent_runs": [{"call_id": run.call_id, "agent": run.agent_name,
                               "model_version": run.model_version, "code_version": run.code_version,
                               "attempt": run.attempt, "status": run.status,
                               "started_at": _iso_utc(run.started_at),
                               "ended_at": _iso_utc(run.ended_at) if run.ended_at else None,
                               "input_refs": run.input_refs, "output_refs": run.output_refs}
                              for run in agent_runs],
               "baseline_records": [{"baseline_id": baseline.id,
                                     "speaker_id": baseline.speaker_id,
                                     "call_id": speaker_call_ids.get(baseline.speaker_id),
                                     "feature_name": baseline.feature_name,
                                     "as_of": _iso_utc(baseline.as_of),
                                     "mean": baseline.mean,
                                     "standard_deviation": baseline.standard_deviation,
                                     "observation_count": baseline.observation_count,
                                     "quality_flag": baseline.quality_flag,
                                     "source_call_ids": baseline.source_call_ids}
                                    for baseline in baselines],
               "signals": [{"signal_id": signal.id, "call_id": signal.call_id,
                            "created_at": _iso_utc(signal.created_at),
                            "released_score": signal.composite_score,
                            "research_score": signal.research_score,
                            "research_score_version": signal.research_score_version,
                            "research_score_weights": signal.research_score_weights,
                            "direction": signal.direction,
                            "model_version": signal.model_version,
                            "config_hash": signal.config_hash,
                            "validation_status": signal.validation_status,
                            "review_status": signal.review_status,
                            "warnings": signal.warnings}
                           for signal in signals],
               "feature_coverage": feature_coverage,
               "steps": steps,
               "failed_steps": sum(step["return_code"] not in {0, None} for step in steps),
               "skipped_steps": sum(bool(step.get("skipped")) for step in steps),
               "limitations": ["research-only workflow; no autonomous investment action",
                               "retrospective calls remain unsuitable for as-of evaluation"]}
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"calls_processed": len(call_ids), "steps": len(steps),
                      "failed_steps": summary["failed_steps"], "skipped_steps": summary["skipped_steps"],
                      "calls_with_research_features": sum(row["has_research_features"]
                                                           for row in feature_coverage),
                      "summary_path": str(output_path)}, indent=2))
    if summary["failed_steps"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
