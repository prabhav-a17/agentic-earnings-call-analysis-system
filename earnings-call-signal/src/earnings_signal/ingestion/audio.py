"""Register local audio provenance; signal-grade audio checks belong to Phase 3."""

import hashlib
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from earnings_signal.models import AudioFile, DataSource, EarningsCall
from earnings_signal.models.ids import stable_id
from earnings_signal.schemas import FixtureFile


def register_local_audio(Session: sessionmaker[Session], call_id: str, source: FixtureFile, path: str | Path) -> str:
    path = Path(path)
    with path.open("rb") as stream:
        digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != source.content_hash:
        raise ValueError("audio hash differs from source manifest")
    source_id = stable_id("source", call_id, digest)
    audio_id = stable_id("audio", call_id, digest)
    with Session.begin() as db:
        if db.get(EarningsCall, call_id) is None:
            raise ValueError("call must be imported before audio registration")
        if db.get(AudioFile, audio_id) is not None:
            return audio_id
        db.add(DataSource(id=source_id, call_id=call_id, provider_name=source.provider_name,
                          source_url=source.source_url, local_path=str(path), file_type=source.file_type,
                          collected_at=source.collected_at, quality_status=source.quality_status,
                          content_hash=digest, licensing_notes=source.licensing_notes))
        db.add(AudioFile(id=audio_id, call_id=call_id, data_source_id=source_id,
                         duration_seconds=None, sample_rate_hz=None, channels=None,
                         quality_metrics={"status": "not_analyzed_phase_2"}))
    return audio_id
