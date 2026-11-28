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

from earnings_signal.audio.processing import extract_clip
from earnings_signal.config import load_config
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import AcousticFeature, AudioFile, EarningsCall, TranscriptSegment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-id", default="nvda-fy2027q3-20261117")
    parser.add_argument("--clips-per-speaker", type=int, default=6)
    parser.add_argument("--clip-seconds", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if args.clips_per_speaker < 1 or args.clip_seconds < 3:
        parser.error("clips-per-speaker must be positive and clip-seconds must be at least 3")
    config = load_config(ROOT / "configs/signal_config.yaml")
    db_url = config.paths.database_url
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_url = "sqlite:///" + str(ROOT / db_url.removeprefix("sqlite:///").removeprefix("./"))
    engine = create_db_engine(db_url)
    create_schema(engine)
    sessions = session_factory(engine)
    with sessions() as db:
        call = db.get(EarningsCall, args.call_id)
        if call is None:
            raise ValueError(f"call not found: {args.call_id}")
        audio = db.scalars(select(AudioFile).where(AudioFile.call_id == args.call_id)).first()
        if audio is None:
            raise ValueError(f"no audio registered for call: {args.call_id}")
        standardized = Path((audio.quality_metrics or {}).get("standardized_path", ""))
        if not standardized.is_file():
            raise FileNotFoundError(f"standardized WAV not found: {standardized}")
        duration = float((audio.quality_metrics or {}).get("duration_seconds", 0))
        aligned = db.scalars(select(AcousticFeature).where(
            AcousticFeature.call_id == args.call_id,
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
                      and row.speaker_name and row.segment_type in {"prepared_remarks", "management_answer"}]
        spans_by_speaker = defaultdict(list)
        segment_by_id = {row.id: row for row in management}
        for segment in management:
            values = by_segment[segment.id]
            start = min(float(value.start_time) for value in values)
            end = max(float(value.end_time) for value in values)
            end = min(end, duration)
            if end - start >= args.clip_seconds:
                spans_by_speaker[segment.speaker_name].append((segment.id, start, end))
    if not spans_by_speaker:
        raise ValueError("no timed management turns with verified text/audio alignment are available")

    batch_id = "batch_" + uuid4().hex[:12]
    batch_root = ROOT / "data/processed/voice_annotation_batches" / batch_id
    clips_dir = batch_root / "clips"
    clips_dir.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    public_clips = []
    private_key = {}
    for speaker_index, speaker_name in enumerate(sorted(spans_by_speaker), start=1):
        possible = []
        for segment_id, start, end in spans_by_speaker[speaker_name]:
            last_start = end - args.clip_seconds
            cursor = start
            while cursor <= last_start:
                possible.append((segment_id, cursor, cursor + args.clip_seconds))
                cursor += args.clip_seconds
        rng.shuffle(possible)
        selected = possible[:args.clips_per_speaker]
        for segment_id, start, end in selected:
            clip_id = secrets.token_hex(6)
            clip_name = f"{clip_id}.wav"
            extract_clip(standardized, clips_dir / clip_name, start, end)
            public_clips.append({"clip_id": clip_id, "audio_file": clip_name})
            private_key[clip_id] = {"call_id": args.call_id, "segment_id": segment_id,
                                    "speaker_code": f"speaker_{speaker_index:02d}",
                                    "source_speaker_label": speaker_name,
                                    "segment_type": segment_by_id[segment_id].segment_type,
                                    "start_time": round(start, 3), "end_time": round(end, 3),
                                    "speaker_identity_status": (audio.quality_metrics or {}).get(
                                        "speaker_alignment_status", "unverified")}
    rng.shuffle(public_clips)
    public_manifest = {"batch_id": batch_id, "created_at": datetime.now(timezone.utc).isoformat(),
                       "clip_seconds": args.clip_seconds, "clip_count": len(public_clips),
                       "instructions": "Rate vocal delivery only. Do not judge factual accuracy, truthfulness, or the business content.",
                       "clips": public_clips}
    (batch_root / "batch.json").write_text(json.dumps(public_manifest, indent=2), encoding="utf-8")
    (batch_root / "private_key.json").write_text(json.dumps({"batch_id": batch_id,
                                                                "source_call_id": args.call_id,
                                                                "speaker_identity_status": "unverified",
                                                                "clip_key": private_key}, indent=2),
                                                  encoding="utf-8")
    (batch_root / "ratings.json").write_text(json.dumps({"batch_id": batch_id, "ratings": []}, indent=2),
                                               encoding="utf-8")
    print(json.dumps({"batch_id": batch_id, "clip_count": len(public_clips),
                      "speaker_count": len(spans_by_speaker), "clip_seconds": args.clip_seconds,
                      "batch_path": str(batch_root),
                      "review_url": f"http://127.0.0.1:8000/annotate?batch={batch_id}",
                      "warning": "source transcript speaker labels have not been verified against voices"}, indent=2))


if __name__ == "__main__":
    main()
