"""Create anonymous short audio clips for human vocal-uncertainty ratings."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import secrets
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sqlalchemy import select

from earnings_signal.agents.qa_labeling import build_intervals
from earnings_signal.audio.processing import extract_clip
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AcousticFeature, AudioFile, EarningsCall, TranscriptSegment


def transcript_spans(call_id: str, clip_seconds: float, qa_only: bool) -> dict:
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    create_schema(engine)
    sessions = session_factory(engine)
    segment_types = {"management_answer"} if qa_only else {"prepared_remarks", "management_answer"}
    with sessions() as db:
        call = db.get(EarningsCall, call_id)
        if call is None:
            raise ValueError(f"call not found: {call_id}")
        audio = db.scalars(select(AudioFile).where(AudioFile.call_id == call_id)).first()
        if audio is None:
            raise ValueError(f"no audio registered for call: {call_id}")
        standardized = Path((audio.quality_metrics or {}).get("standardized_path", ""))
        if not standardized.is_file():
            raise FileNotFoundError(f"standardized WAV not found: {standardized}")
        duration = float((audio.quality_metrics or {}).get("duration_seconds", 0))
        identity = (audio.quality_metrics or {}).get("speaker_alignment_status", "unverified")
        aligned = db.scalars(select(AcousticFeature).where(
            AcousticFeature.call_id == call_id,
            AcousticFeature.audio_file_id == audio.id,
            AcousticFeature.quality_flag == "text_audio_aligned",
            AcousticFeature.segment_id.is_not(None),
            AcousticFeature.start_time.is_not(None),
            AcousticFeature.end_time.is_not(None))).all()
        by_segment = defaultdict(list)
        for feature in aligned:
            by_segment[feature.segment_id].append(feature)
        segments = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.id.in_(list(by_segment)) if by_segment else False)).all()
        management = [row for row in segments if row.speaker_role == "management"
                      and row.speaker_name and row.segment_type in segment_types]
        spans_by_speaker = defaultdict(list)
        for segment in management:
            values = by_segment[segment.id]
            start = min(float(value.start_time) for value in values)
            end = max(float(value.end_time) for value in values)
            end = min(end, duration)
            if end - start >= clip_seconds:
                spans_by_speaker[segment.speaker_name].append((standardized, start, end, {
                    "call_id": call_id, "segment_id": segment.id, "source_speaker_label": segment.speaker_name,
                    "segment_type": segment.segment_type, "speaker_identity_status": identity}))
    return spans_by_speaker


def agreed_intervals(labels: dict) -> list[dict]:
    if not labels.get("segments"):
        raise ValueError(f"{labels.get('call_id')}: labels file has no segments to check agreement; "
                         "rerun label_qa_speakers.py or pass --allow-disagreement")
    settings = labels.get("settings", {})
    return build_intervals(labels.get("segments", []), labels.get("participants", []),
                           float(labels.get("duration_seconds") or 0), settings.get("min_seconds", 8.0),
                           settings.get("trim_seconds", 1.0), edge_segments=settings.get("edge_segments", 1),
                           require_agreement=True)


def interval_spans(paths: list[str], clip_seconds: float, require_agreement: bool = True) -> dict:
    spans_by_speaker = defaultdict(list)
    for path in paths:
        labels = json.loads(Path(path).read_text(encoding="utf-8"))
        audio = Path(labels.get("audio_path") or "")
        if not audio.is_file():
            raise FileNotFoundError(f"standardized WAV not found for {labels.get('call_id')}: {audio}")
        duration = float(labels.get("duration_seconds") or 0)
        intervals = agreed_intervals(labels) if require_agreement else labels.get("intervals", [])
        for interval in intervals:
            start, end = float(interval["start_time"]), min(float(interval["end_time"]), duration)
            if end - start < clip_seconds:
                continue
            method = str(interval.get("method", "rules"))
            spans_by_speaker[f"{labels['call_id']}:{interval['speaker_code']}"].append((audio, start, end, {
                "call_id": labels["call_id"], "company": labels.get("company"), "ticker": labels.get("ticker"),
                "segment_type": "qa_executive_answer", "source_speaker_label": interval.get("speaker_label"),
                "label_method": method, "label_confidence": interval.get("confidence"),
                "speaker_identity_status": ("llm_labeled_unverified" if method.startswith("llm")
                                            else "rule_labeled_unverified")}))
    return spans_by_speaker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--intervals-file", action="append", default=[],
                        help="Q&A labels JSON from label_qa_speakers.py (repeatable; mixes calls in one batch)")
    parser.add_argument("--qa-only", action="store_true",
                        help="Transcript path only: use management_answer segments, not prepared_remarks")
    parser.add_argument("--allow-disagreement", action="store_true",
                        help="Use the labels file's intervals as written, even where LLM and rules disagree")
    parser.add_argument("--clips-per-speaker", type=int, default=6)
    parser.add_argument("--clip-seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.clips_per_speaker < 1 or args.clip_seconds < 3:
        parser.error("clips-per-speaker must be positive and clip-seconds must be at least 3")
    if args.intervals_file and args.qa_only:
        parser.error("--qa-only applies to the transcript path; intervals files are already Q&A-only")
    if args.intervals_file:
        spans_by_speaker = interval_spans(args.intervals_file, args.clip_seconds, not args.allow_disagreement)
        if not spans_by_speaker:
            raise ValueError("no executive-answer intervals long enough for a clip were found")
    else:
        spans_by_speaker = transcript_spans(args.call_id, args.clip_seconds, args.qa_only)
        if not spans_by_speaker:
            raise ValueError("no timed management turns with verified text/audio alignment are available")

    batch_id = "batch_" + uuid4().hex[:12]
    batch_root = ROOT / "data/processed/voice_annotation_batches" / batch_id
    clips_dir = batch_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    public_clips = []
    private_key = {}
    for speaker_index, speaker in enumerate(sorted(spans_by_speaker), start=1):
        possible = []
        for source, start, end, details in spans_by_speaker[speaker]:
            last_start = end - args.clip_seconds
            cursor = start
            while cursor <= last_start:
                possible.append((source, cursor, cursor + args.clip_seconds, details))
                cursor += args.clip_seconds
        rng.shuffle(possible)
        selected = possible[:args.clips_per_speaker]
        for source, start, end, details in selected:
            clip_id = secrets.token_hex(6)
            clip_name = f"{clip_id}.wav"
            extract_clip(source, clips_dir / clip_name, start, end)
            public_clips.append({"clip_id": clip_id, "audio_file": clip_name})
            private_key[clip_id] = {**details, "speaker_code": f"speaker_{speaker_index:02d}",
                                    "start_time": round(start, 3), "end_time": round(end, 3)}
    rng.shuffle(public_clips)
    public_manifest = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(),
                       "clip_seconds": args.clip_seconds, "clip_count": len(public_clips),
                       "instructions": "Rate vocal delivery only. Do not judge factual accuracy, truthfulness, or the business content.",
                       "clips": public_clips}
    (batch_root / "batch.json").write_text(json.dumps(public_manifest, indent=2), encoding="utf-8")
    sources = ({"source_call_ids": sorted({row["call_id"] for row in private_key.values()})}
               if args.intervals_file else {"source_call_id": args.call_id})
    (batch_root / "private_key.json").write_text(json.dumps({"batch_id": batch_id, **sources,
                                                                "speaker_identity_status": "unverified",
                                                                "clip_key": private_key}, indent=2),
                                                  encoding="utf-8")
    (batch_root / "ratings.json").write_text(json.dumps({"batch_id": batch_id, "ratings": []}, indent=2),
                                               encoding="utf-8")
    print(json.dumps({"batch_id": batch_id, "clip_count": len(public_clips),
                      "speaker_count": len(spans_by_speaker), "clip_seconds": args.clip_seconds,
                      "batch_path": str(batch_root),
                      "review_url": f"http://127.0.0.1:8000/annotate?batch={batch_id}",
                      "warning": ("Q&A speaker labels are agent output and have not been checked by a person"
                                  if args.intervals_file else
                                  "source transcript speaker labels have not been verified against voices")}, indent=2))


if __name__ == "__main__":
    main()
