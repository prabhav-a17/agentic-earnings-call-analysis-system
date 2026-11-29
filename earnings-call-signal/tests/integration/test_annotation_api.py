"""Local upload and blinded annotation API safeguards."""

import json
import asyncio
from io import BytesIO
from pathlib import Path
import wave
from zipfile import ZipFile

import numpy as np
import httpx
import pytest
from sqlalchemy import select

from earnings_signal.api import app as api
from earnings_signal.database import create_db_engine, create_schema, session_factory
from earnings_signal.models import (AcousticFeature, AnalystQuestion, AudioFile, AuditLog,
                                    Company, DataSource, EarningsCall, EvidenceSpan,
                                    ManagementAnswer, Speaker, Transcript, Signal,
                                    TranscriptSegment)


class APIClient:
    """Small synchronous adapter that avoids Starlette/httpx TestClient version coupling."""
    def __init__(self):
        self.transport = httpx.ASGITransport(app=api.app)

    def post(self, url, **kwargs):
        async def request():
            async with httpx.AsyncClient(transport=self.transport, base_url="http://testserver") as client:
                return await client.post(url, **kwargs)
        return asyncio.run(request())

    def get(self, url, **kwargs):
        async def request():
            async with httpx.AsyncClient(transport=self.transport, base_url="http://testserver") as client:
                return await client.get(url, **kwargs)
        return asyncio.run(request())

    def put(self, url, **kwargs):
        async def request():
            async with httpx.AsyncClient(transport=self.transport, base_url="http://testserver") as client:
                return await client.put(url, **kwargs)
        return asyncio.run(request())


def wav_bytes(seconds: float = 16.0) -> bytes:
    from io import BytesIO
    rate = 16_000
    samples = (np.sin(np.arange(round(rate * seconds)) * 2 * np.pi * 220 / rate) * 9000)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype("<i2").tobytes())
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ROOT", tmp_path)
    monkeypatch.setattr(api, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(api, "ANNOTATION_ROOT", tmp_path / "batches")
    monkeypatch.setattr(api, "OFFLINE_TEMPLATE", Path(api.__file__).parent / "static/annotate_offline_template.html")
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1024 * 1024)
    engine = create_db_engine(f"sqlite:///{tmp_path / 'annotation.db'}")
    create_schema(engine)
    monkeypatch.setattr(api, "Sessions", session_factory(engine))
    yield APIClient()
    engine.dispose()


def upload(client, content=None, filename="earnings-call.wav", transcript=None):
    files = {"audio": (filename, content if content is not None else wav_bytes(), "audio/wav")}
    if transcript is not None:
        files["transcript"] = ("transcript.txt", transcript, "text/plain")
    return client.post("/api/annotation-calls", files=files,
        data={"internal_label": "Private NVDA FY27 Q3 label",
              "company_name": "NVIDIA Corporation", "ticker": "NVDA",
              "fiscal_quarter": "FY2027 Q3", "call_date": "2026-11-17",
              "source_url": "https://example.invalid/call",
              "licensing_notes": "Private research use; team has permission"})


def test_upload_rejects_unsupported_format(client):
    response = upload(client, wav_bytes(), "call.exe")
    assert response.status_code == 415
    assert not list(api.UPLOAD_ROOT.glob("call_*"))


def test_upload_rejects_size_over_limit_and_cleans_partial_directory(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 128)
    response = upload(client, b"x" * 1024)
    assert response.status_code == 413
    assert not list(api.UPLOAD_ROOT.glob("call_*"))


def test_upload_rejects_corrupted_audio_and_cleans_files(client):
    response = upload(client, b"not a wave")
    assert response.status_code == 422
    assert not list(api.UPLOAD_ROOT.glob("call_*"))


def test_uploaded_audio_uses_configured_sample_rate_and_quality_thresholds(client, monkeypatch):
    audio_settings = api.config.audio.model_copy(update={
        "target_sample_rate": 8000, "minimum_duration_seconds": 20.0,
        "maximum_silence_fraction": 0.5,
    })
    monkeypatch.setattr(api, "config", api.config.model_copy(update={"audio": audio_settings}))
    response = upload(client)
    assert response.status_code == 200, response.text
    assert response.json()["audio_quality"] == "warning"
    assert "too_short" in response.json()["warnings"]
    call_root, metadata = api._uploaded_call(response.json()["call_id"])
    assert Path(metadata["standardized_path"]).name == "standardized_8000hz_mono.wav"
    waveform = client.get(f"/api/annotation-calls/{response.json()['call_id']}/waveform")
    assert waveform.status_code == 200
    assert waveform.json()["sample_rate_hz"] == 8000


def test_upload_rejects_calls_longer_than_configured_maximum_and_cleans_files(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_CALL_SECONDS", 10)
    response = upload(client)
    assert response.status_code == 413
    assert "3 hours" in response.json()["detail"]
    assert not list(api.UPLOAD_ROOT.glob("call_*"))


def test_uploaded_call_metadata_is_required_and_duplicate_calls_are_rejected(client):
    incomplete = client.post("/api/annotation-calls", files={
        "audio": ("call.wav", wav_bytes(), "audio/wav")},
        data={"company_name": "NVIDIA", "ticker": "NVDA", "fiscal_quarter": "FY2027 Q3",
              "call_date": "not-a-date", "licensing_notes": "Research use"})
    assert incomplete.status_code == 422
    first = upload(client)
    assert first.status_code == 200
    duplicate = upload(client)
    assert duplicate.status_code == 409
    assert len(list(api.UPLOAD_ROOT.glob("call_*"))) == 1


def test_uploaded_transcript_is_prevalidated_before_call_registration(client):
    response = client.post("/api/annotation-calls", files={
        "audio": ("call.wav", wav_bytes(), "audio/wav"),
        "transcript": ("transcript.pdf", b"not a valid PDF", "application/pdf")},
        data={"company_name": "NVIDIA", "ticker": "NVDA", "fiscal_quarter": "FY2027 Q3",
              "call_date": "2026-11-17", "licensing_notes": "Private research use"})
    assert response.status_code == 422
    assert not list(api.UPLOAD_ROOT.glob("call_*"))


def test_human_review_advances_call_workflow_state(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    with api.Sessions() as db:
        assert db.get(EarningsCall, call_id).workflow_state == "downloaded"
    signal_id = "test_signal_review"
    with api.Sessions.begin() as db:
        db.add(Signal(id=signal_id, call_id=call_id, composite_score=None,
                      research_score=0.125, research_score_version="candidate-v1",
                      research_score_weights={"hedging": 1.0},
                      direction="unavailable", confidence=None, raw_features={},
                      standardized_features={}, feature_weights={}, warnings=[],
                      model_version="test", config_hash="test",
                      validation_status="warnings", review_status="needs_more_evidence"))
    detail = client.get(f"/api/signals/{signal_id}")
    assert detail.status_code == 200
    assert detail.json()["score"] is None
    assert detail.json()["research_score"] == 0.125
    assert detail.json()["research_score_version"] == "candidate-v1"
    assert detail.json()["research_score_weights"] == {"hedging": 1.0}
    response = client.post(f"/api/signals/{signal_id}/review", json={
        "reviewer": "reviewer_a", "decision": "approved", "notes": "Reviewed evidence"})
    assert response.status_code == 200
    with api.Sessions() as db:
        assert db.get(EarningsCall, call_id).workflow_state == "approved"


def test_speaker_identity_review_audits_change_and_invalidates_stale_signal(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    speaker_id = "speaker_review_candidate"
    with api.Sessions.begin() as db:
        audio = db.get(AudioFile, uploaded.json()["audio_file_id"])
        transcript_id = "transcript_for_speaker_review"
        db.add(Transcript(id=transcript_id, call_id=call_id, data_source_id=audio.data_source_id,
                          original_text="Executive segment", format="timestamped_json"))
        db.add(Speaker(id=speaker_id, call_id=call_id, name="Transcript Candidate",
                       role="management", identity_confidence=None))
        db.add(TranscriptSegment(id="speaker_review_segment", call_id=call_id,
                                 transcript_id=transcript_id, speaker_id=speaker_id,
                                 speaker_name="Transcript Candidate", speaker_role="management",
                                 segment_type="management_answer", start_time=2, end_time=6,
                                 text="Revenue grew during this quarter.", source="test",
                                 sequence_number=0))
        db.add(Signal(id="stale_speaker_signal", call_id=call_id, composite_score=None,
                      direction="unavailable", confidence=None, raw_features={},
                      standardized_features={}, feature_weights={}, warnings=[],
                      model_version="test", config_hash="test", validation_status="warnings",
                      review_status="needs_more_evidence"))

    listed = client.get(f"/api/calls/{call_id}/speakers")
    assert listed.status_code == 200
    speaker = listed.json()["speakers"][0]
    assert speaker["identity_confidence"] is None
    assert speaker["segments"][0]["audio_url"]
    clip = client.get(speaker["segments"][0]["audio_url"])
    assert clip.status_code == 200
    with wave.open(BytesIO(clip.content), "rb") as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(4.0)

    role_mismatch = client.post(f"/api/calls/{call_id}/speakers/{speaker_id}/review", json={
        "reviewer": "organizer", "decision": "verified",
        "confirmed_name": "Jordan Lee", "confirmed_role": "analyst",
        "notes": "Transcript currently classifies this person as management.",
    })
    assert role_mismatch.status_code == 409

    reviewed = client.post(f"/api/calls/{call_id}/speakers/{speaker_id}/review", json={
        "reviewer": "organizer", "decision": "verified",
        "confirmed_name": "Jordan Lee", "confirmed_role": "management",
        "notes": "Compared transcript turn with the audio speaker.",
    })
    assert reviewed.status_code == 200, reviewed.text
    assert reviewed.json()["identity_confidence"] == 1.0
    assert reviewed.json()["invalidated_signal_count"] == 1
    with api.Sessions() as db:
        speaker = db.get(Speaker, speaker_id)
        segment = db.get(TranscriptSegment, "speaker_review_segment")
        assert (speaker.name, speaker.role, speaker.identity_confidence) == (
            "Jordan Lee", "management", 1.0)
        assert segment.speaker_name == "Jordan Lee"
        assert db.get(Signal, "stale_speaker_signal").validation_status == "superseded"
        audit = db.scalar(select(AuditLog).where(AuditLog.action == "speaker_identity_reviewed"))
        assert audit.details["decision"] == "verified"
        assert audit.details["before"]["identity_confidence"] is None


def test_speaker_review_can_assign_role_to_audio_only_unknown_cluster(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    speaker_id = "audio_only_cluster"
    with api.Sessions.begin() as db:
        audio = db.get(AudioFile, uploaded.json()["audio_file_id"])
        db.add(Transcript(id="audio_only_transcript", call_id=call_id,
                          data_source_id=audio.data_source_id, original_text="mock transcript",
                          format="whisper_json"))
        db.add(Speaker(id=speaker_id, call_id=call_id, name="SPEAKER_00", role="unknown",
                       identity_confidence=None))
        db.add(TranscriptSegment(id="audio_only_segment", call_id=call_id,
                                 transcript_id="audio_only_transcript", speaker_id=speaker_id,
                                 speaker_name="SPEAKER_00", speaker_role="unknown",
                                 segment_type="unknown", start_time=1, end_time=5,
                                 text="Audio-only speech segment.", source="whisper", sequence_number=0))
    response = client.post(f"/api/calls/{call_id}/speakers/{speaker_id}/review", json={
        "reviewer": "organizer", "decision": "verified", "confirmed_name": "Jordan Lee",
        "confirmed_role": "management", "notes": "Matched this cluster to the executive voice.",
    })
    assert response.status_code == 200, response.text
    with api.Sessions() as db:
        speaker = db.get(Speaker, speaker_id)
        segment = db.get(TranscriptSegment, "audio_only_segment")
        assert (speaker.name, speaker.role, speaker.identity_confidence) == (
            "Jordan Lee", "management", 1.0)
        assert segment.speaker_role == "management"


def test_human_alignment_review_recalculates_features_and_supersedes_signal(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    audio_id = uploaded.json()["audio_file_id"]
    speaker_id, segment_id = "alignment_speaker", "alignment_segment"
    with api.Sessions.begin() as db:
        audio = db.get(AudioFile, audio_id)
        db.add(Transcript(id="alignment_transcript", call_id=call_id,
                          data_source_id=audio.data_source_id, original_text="Revenue grew this quarter.",
                          format="timestamped_json"))
        db.add(Speaker(id=speaker_id, call_id=call_id, name="Executive",
                       role="management", identity_confidence=1.0))
        db.add(TranscriptSegment(id=segment_id, call_id=call_id, transcript_id="alignment_transcript",
                                 speaker_id=speaker_id, speaker_name="Executive",
                                 speaker_role="management", segment_type="management_answer",
                                 start_time=1, end_time=5, text="Revenue grew this quarter.",
                                 source="factset_pdf", confidence=0.9, sequence_number=0))
        db.add(Signal(id="alignment_stale_signal", call_id=call_id, composite_score=None,
                      direction="unavailable", confidence=None, raw_features={},
                      standardized_features={}, feature_weights={}, warnings=[],
                      model_version="test", config_hash="test", validation_status="warnings",
                      review_status="needs_more_evidence"))
        db.add(AcousticFeature(id="old_alignment_feature", call_id=call_id,
                               segment_id=segment_id, audio_file_id=audio_id,
                               name="rms_energy", value=0.1, unit="normalized_amplitude",
                               method="numpy_fft_v1+text_alignment_v1", start_time=1, end_time=5,
                               quality_flag="text_audio_aligned"))
        db.add(EvidenceSpan(id="alignment_evidence", call_id=call_id,
                            segment_id=segment_id, exact_text="Revenue grew",
                            char_start=0, char_end=12, start_time=1, end_time=5,
                            quality_flag="aligned_turn_window"))

    response = client.post(f"/api/calls/{call_id}/segments/{segment_id}/alignment-review", json={
        "reviewer": "reviewer_a", "start_time": 3.25, "end_time": 9.75,
        "notes": "Listened to the turn and corrected the beginning and ending boundaries.",
    })
    assert response.status_code == 200, response.text
    assert response.json()["acoustic_features_written"] == 13
    assert response.json()["superseded_feature_count"] == 1
    assert response.json()["invalidated_signal_count"] == 1
    with api.Sessions() as db:
        segment = db.get(TranscriptSegment, segment_id)
        old_feature = db.get(AcousticFeature, "old_alignment_feature")
        evidence = db.get(EvidenceSpan, "alignment_evidence")
        features = db.scalars(select(AcousticFeature).where(
            AcousticFeature.segment_id == segment_id,
            AcousticFeature.method == "numpy_fft_v1+human_alignment_review_v1")).all()
        signal = db.get(Signal, "alignment_stale_signal")
        audit = db.scalar(select(AuditLog).where(
            AuditLog.action == "transcript_audio_alignment_reviewed"))
        assert (segment.start_time, segment.end_time) == (3.25, 9.75)
        assert old_feature.quality_flag == "alignment_review_superseded"
        assert (evidence.start_time, evidence.end_time, evidence.quality_flag) == (
            3.25, 9.75, "human_turn_alignment_reviewed")
        assert len(features) == 13
        assert all(row.start_time == 3.25 and row.end_time == 9.75 for row in features)
        assert signal.validation_status == "superseded"
        assert audit.details["before"] == {"start_time": 1.0, "end_time": 5.0}
        assert audit.details["after"] == {"start_time": 3.25, "end_time": 9.75}
        from earnings_signal.baselines.pipeline import _feature_value
        aligned_value, aligned_audio, late = _feature_value(
            db, call_id, speaker_id, "acoustic", "rms_energy", None)
        reviewed_rms = next(row.value for row in features if row.name == "rms_energy")
        assert aligned_value == pytest.approx(reviewed_rms)
        assert len(aligned_audio) == 1
        assert late is False


def test_human_alignment_review_rejects_invalid_audio_bounds(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    full_audio = client.get(f"/api/calls/{call_id}/review-audio")
    assert full_audio.status_code == 200
    with wave.open(BytesIO(full_audio.content), "rb") as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(16.0)
    with api.Sessions.begin() as db:
        audio = db.get(AudioFile, uploaded.json()["audio_file_id"])
        db.add(Transcript(id="bounds_transcript", call_id=call_id,
                          data_source_id=audio.data_source_id, original_text="A turn.",
                          format="timestamped_json"))
        db.add(TranscriptSegment(id="bounds_segment", call_id=call_id,
                                 transcript_id="bounds_transcript", speaker_id=None,
                                 speaker_name=None, speaker_role="unknown",
                                 segment_type="unknown", start_time=None, end_time=None,
                                 text="A turn.", source="whisper", sequence_number=0))
    response = client.post(f"/api/calls/{call_id}/segments/bounds_segment/alignment-review", json={
        "reviewer": "reviewer_a", "start_time": 10, "end_time": 17,
        "notes": "Attempted a window past the end of the call.",
    })
    assert response.status_code == 422
    with api.Sessions() as db:
        assert db.get(TranscriptSegment, "bounds_segment").start_time is None


def test_batch_validates_interval_and_blinds_reviewer_zip(client, tmp_path):
    transcript = (b"Prepared Remarks\nJordan Lee (CEO): Revenue grew in this quarter.\n"
                  b"Questions And Answers\nTaylor Reed (Analyst): What is demand doing?\n"
                  b"Jordan Lee (CEO): We expect demand to remain strong.")
    uploaded = upload(client, transcript=transcript)
    assert uploaded.status_code == 200, uploaded.text
    call_id = uploaded.json()["call_id"]
    waveform = client.get(f"/api/annotation-calls/{call_id}/waveform")
    assert waveform.status_code == 200
    assert waveform.json()["duration_seconds"] == pytest.approx(16)
    assert 1 <= len(waveform.json()["peaks"]) <= 2400
    invalid = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 8, "speaker_code": "voice_1"},
                      {"start_time": 7, "end_time": 15, "speaker_code": "voice_2"}]})
    assert invalid.status_code == 422

    saved_draft = client.put(f"/api/annotation-calls/{call_id}/draft", json={
        "intervals": [{"start_time": 0, "end_time": 16, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 2,
    })
    assert saved_draft.status_code == 200
    created = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 16, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 2})
    assert created.status_code == 200, created.text
    batch_id = created.json()["batch_id"]
    batch_root = api.ANNOTATION_ROOT / batch_id
    manifest = json.loads((batch_root / "batch.json").read_text())
    assert manifest["annotation_protocol_version"] == api.ANNOTATION_PROTOCOL_VERSION
    private = json.loads((batch_root / "private_key.json").read_text())
    assert len(private["clip_key"]) == created.json()["clip_count"]
    bundle = api.ROOT / "data/outputs" / f"voice_annotation_{batch_id}.zip"
    with ZipFile(bundle) as archive:
        names = archive.namelist()
        assert "private_key.json" not in names
        assert "draft.json" not in names
        assert all("private" not in name and "metadata" not in name for name in names)
        content = b"\n".join(archive.read(name) for name in names)
        assert b"vocal_delivery_uncertainty_v1" in content
        assert b"Private NVDA FY27 Q3 label" not in content
        assert b"earnings-call.wav" not in content
        assert b"voice_1" not in content
        assert b"We expect demand to remain strong" not in content
        for private_value in (
            b"https://example.invalid/call", b"2026-11-17", str(tmp_path).encode(),
            b"standardized_16000hz_mono.wav", b"transcript.txt",
        ):
            assert private_value not in content
    with api.Sessions() as db:
        call = db.get(EarningsCall, call_id)
        company = db.get(Company, call.company_id)
        source = db.get(DataSource, created.json().get("data_source_id", uploaded.json()["data_source_id"]))
        audio = db.get(AudioFile, uploaded.json()["audio_file_id"])
        assert (company.name, company.ticker) == ("NVIDIA Corporation", "NVDA")
        assert call.fiscal_quarter == "FY2027 Q3"
        assert call.call_date.isoformat().startswith("2026-11-17")
        assert source.source_url == "https://example.invalid/call"
        assert "permission" in source.licensing_notes
        assert audio.data_source_id == source.id and audio.duration_seconds == pytest.approx(16)
        transcript_row = db.get(Transcript, uploaded.json()["transcript_id"])
        transcript_source = db.get(DataSource, transcript_row.data_source_id)
        turns = db.scalars(select(TranscriptSegment).where(
            TranscriptSegment.transcript_id == transcript_row.id)).all()
        assert transcript_source.file_type == "text/plain"
        assert len(turns) == uploaded.json()["transcript_segments"] == 3
        assert db.query(AnalystQuestion).filter_by(call_id=call_id).count() == 1
        assert db.query(ManagementAnswer).filter_by(call_id=call_id).count() == 1


def test_organizer_batch_index_shows_progress_without_private_mapping(client):
    call_id = upload(client).json()["call_id"]
    created = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 16, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 2,
    })
    assert created.status_code == 200
    batch_id = created.json()["batch_id"]
    listed = client.get("/api/annotation-batches")
    assert listed.status_code == 200
    item = listed.json()["batches"][0]
    assert item["batch_id"] == batch_id
    assert item["clip_count"] == 2
    assert item["rating_count"] == 0
    assert item["reviewer_count"] == 0
    assert item["merge_status"] == "not_merged"
    assert item["bundle_available"] is True
    assert "call_id" not in item
    assert "speaker_code" not in item

    batch_root = api.ANNOTATION_ROOT / batch_id
    (batch_root / "merged_ratings.json").write_text("{", encoding="utf-8")
    (batch_root / "interrater_report.json").write_text("not valid json", encoding="utf-8")
    malformed = client.get("/api/annotation-batches").json()["batches"]
    assert len(malformed) == 1
    assert malformed[0]["merge_status"] == "not_merged"
    (batch_root / "merged_ratings.json").write_text("[]", encoding="utf-8")
    (batch_root / "interrater_report.json").write_text("[]", encoding="utf-8")
    malformed_shape = client.get("/api/annotation-batches")
    assert malformed_shape.status_code == 200
    assert malformed_shape.json()["batches"][0]["merge_status"] == "not_merged"
    (batch_root / "merged_ratings.json").write_text(json.dumps({"report": {
        "batch_id": batch_id,
    }}), encoding="utf-8")
    (batch_root / "interrater_report.json").write_text(json.dumps({
        "batch_id": batch_id,
        "rating_count": 6, "usable_rating_count": 5, "rater_count": 3,
        "mean_pairwise_quadratic_weighted_kappa": 0.61,
    }), encoding="utf-8")
    merged = client.get("/api/annotation-batches").json()["batches"][0]
    assert merged["merge_status"] == "merged"
    assert merged["rating_count"] == 6
    assert merged["usable_rating_count"] == 5
    assert merged["reviewer_count"] == 3
    assert merged["mean_pairwise_quadratic_weighted_kappa"] == 0.61


def test_organizer_interval_draft_can_be_saved_resumed_and_validated(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    payload = {"intervals": [{"start_time": 1.25, "end_time": 9.25, "speaker_code": "voice_1"}],
               "clip_seconds": 8, "clips_per_speaker": 4}
    saved = client.put(f"/api/annotation-calls/{call_id}/draft", json=payload)
    assert saved.status_code == 200, saved.text
    resumed = client.get(f"/api/annotation-calls/{call_id}/draft")
    assert resumed.status_code == 200
    assert resumed.json()["intervals"] == payload["intervals"]
    assert resumed.json()["clips_per_speaker"] == 4
    assert resumed.json()["audio_url"].endswith(f"/{call_id}/audio")

    invalid = client.put(f"/api/annotation-calls/{call_id}/draft", json={
        **payload, "intervals": [
            {"start_time": 0, "end_time": 8, "speaker_code": "voice_1"},
            {"start_time": 7, "end_time": 15, "speaker_code": "voice_2"},
        ],
    })
    assert invalid.status_code == 422
    assert client.get(f"/api/annotation-calls/{call_id}/draft").json()["intervals"] == payload["intervals"]

    listed = client.get("/api/annotation-drafts")
    assert listed.status_code == 200
    item = listed.json()["drafts"][0]
    assert item["call_id"] == call_id
    assert item["interval_count"] == 1
    assert "speaker_code" not in item
    assert "source_url" not in item


def test_batch_rejects_more_than_maximum_clips(client, monkeypatch):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    monkeypatch.setattr(api, "MAX_CLIPS_PER_BATCH", 1)
    response = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 16, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 2})
    assert response.status_code == 422
    assert not list(api.ANNOTATION_ROOT.glob("batch_*"))


def test_batch_clip_boundaries_are_exact_and_out_of_range_intervals_are_rejected(client):
    call_id = upload(client).json()["call_id"]
    out_of_range = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 8, "end_time": 16.001, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 1,
    })
    assert out_of_range.status_code == 422

    response = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 1.25, "end_time": 9.25, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 1,
    })
    assert response.status_code == 200, response.text
    batch_id = response.json()["batch_id"]
    private = json.loads((api.ANNOTATION_ROOT / batch_id / "private_key.json").read_text())
    clip = next(iter(private["clip_key"].values()))
    assert (clip["start_time"], clip["end_time"]) == (1.25, 9.25)
    clip_path = api.ANNOTATION_ROOT / batch_id / "clips" / next(
        item["audio_file"] for item in json.loads(
            (api.ANNOTATION_ROOT / batch_id / "batch.json").read_text())["clips"])
    with wave.open(str(clip_path), "rb") as wav:
        assert wav.getnframes() / wav.getframerate() == pytest.approx(8.0)


def test_rating_api_rejects_invalid_values_duplicate_clips_and_unknown_ids(client):
    call_id = upload(client).json()["call_id"]
    created = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 8, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 1,
    })
    batch_id = created.json()["batch_id"]
    clip_id = json.loads((api.ANNOTATION_ROOT / batch_id / "batch.json").read_text())["clips"][0]["clip_id"]
    invalid_submissions = [
        {"annotator_code": "rater", "ratings": [{"clip_id": clip_id, "rating": 6}]},
        {"annotator_code": "rater", "ratings": [{"clip_id": clip_id, "rating": 3,
                                                       "audio_quality": "poor"}]},
        {"annotator_code": "rater", "ratings": [{"clip_id": "unknown", "rating": 3}]},
        {"annotator_code": "rater", "ratings": [
            {"clip_id": clip_id, "rating": 2}, {"clip_id": clip_id, "rating": 4}]},
    ]
    for payload in invalid_submissions:
        assert client.post(f"/api/annotation-batches/{batch_id}/ratings", json=payload).status_code == 422
    assert not (api.ANNOTATION_ROOT / batch_id / "ratings.json").read_text().count("rater")


def test_revised_rating_keeps_an_immutable_submission_history(client):
    uploaded = upload(client)
    call_id = uploaded.json()["call_id"]
    created = client.post(f"/api/annotation-calls/{call_id}/batches", json={
        "intervals": [{"start_time": 0, "end_time": 8, "speaker_code": "voice_1"}],
        "clip_seconds": 8, "clips_per_speaker": 1})
    batch_id = created.json()["batch_id"]
    clip_id = json.loads((api.ANNOTATION_ROOT / batch_id / "batch.json").read_text())["clips"][0]["clip_id"]

    first = client.post(f"/api/annotation-batches/{batch_id}/ratings", json={
        "annotator_code": "reviewer_a", "ratings": [{"clip_id": clip_id, "rating": 2}]})
    second = client.post(f"/api/annotation-batches/{batch_id}/ratings", json={
        "annotator_code": "reviewer_a", "ratings": [{"clip_id": clip_id, "rating": 4}]})
    assert first.status_code == second.status_code == 200
    saved = json.loads((api.ANNOTATION_ROOT / batch_id / "ratings.json").read_text())
    assert len(saved["submission_history"]) == 2
    assert [row["perceived_uncertainty_rating"] for row in saved["ratings"]] == [4]
    assert saved["submission_history"][0]["ratings"][0]["rating"] == 2
