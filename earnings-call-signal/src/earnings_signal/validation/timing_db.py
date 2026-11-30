"""Collect timing evidence for each call from a project database.

Per call:
* recording duration: the longest registered audio file (``audio_files.duration_seconds``);
* publisher time: the feed publication time stored with podcast imports
  (``audio_files.quality_metrics.rss_published_at``), with the provider as source;
* project import time: the earliest ``data_sources.collected_at`` for the call's
  audio or transcript (our download/import, never treated as public availability);
* signal-ready time: ``signals.created_at`` of the call's current signal.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select

from earnings_signal.models import AudioFile, DataSource, Signal


def _iso(value: datetime | None) -> str:
    if value is None:
        return ""
    if value.tzinfo is None:  # SQLite drops zones; the project stores UTC
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def evidence_from_database(db, call_ids: list[str]) -> dict[str, dict]:
    evidence = {}
    for call_id in call_ids:
        row = {"call_id": call_id}
        audio = db.execute(select(AudioFile, DataSource).join(DataSource, AudioFile.data_source_id == DataSource.id)
                           .where(AudioFile.call_id == call_id)).all()
        durations = [(a.duration_seconds, s.provider_name) for a, s in audio if a.duration_seconds]
        if durations:
            seconds, provider = max(durations)
            row.update(recording_duration_seconds=f"{seconds:.1f}",
                       recording_duration_source=f"audio_files.duration_seconds:{provider}")
        published = [((a.quality_metrics or {}).get("rss_published_at"), s.provider_name) for a, s in audio]
        published = [(value, provider) for value, provider in published if value]
        if published:
            row.update(publisher_published_at=str(published[0][0]),
                       publisher_source=f"audio_files.quality_metrics.rss_published_at:{published[0][1]}")
        sources = db.scalars(select(DataSource).where(DataSource.call_id == call_id)).all()
        if sources:
            first = min(sources, key=lambda s: _iso(s.collected_at))
            row.update(project_imported_at=_iso(first.collected_at),
                       project_import_source=f"data_sources.collected_at:{first.provider_name}")
        signals = [s for s in db.scalars(select(Signal).where(Signal.call_id == call_id)).all()
                   if s.validation_status != "superseded"]
        if signals:
            latest = max(signals, key=lambda s: _iso(s.created_at))
            row.update(signal_ready_at=_iso(latest.created_at), signal_ready_source="signals.created_at")
        evidence[call_id] = row
    return evidence
