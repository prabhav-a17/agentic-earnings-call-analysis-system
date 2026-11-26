import json
import hashlib
from pathlib import Path
import wave

from earnings_signal.schemas import FixtureManifest


ROOT = Path(__file__).resolve().parents[2]


def test_single_local_call_fixture_is_complete():
    manifest = FixtureManifest.model_validate_json((ROOT / "data/fixtures/manifest.json").read_text())
    assert manifest.company.ticker == "ACME"
    assert manifest.call.fiscal_quarter == "2026Q3"
    transcript = ROOT / manifest.transcript.path
    audio = ROOT / manifest.audio.path
    assert transcript.exists() and audio.exists()
    for item in (manifest.transcript, manifest.audio):
        data = (ROOT / item.path).read_bytes()
        assert item.content_hash == "sha256:" + hashlib.sha256(data).hexdigest()
    payload = json.loads(transcript.read_text())
    assert payload["call_id"] == manifest.call.id
    assert any(s["segment_type"] == "prepared_remarks" for s in payload["segments"])
    assert any(s["segment_type"] == "analyst_question" for s in payload["segments"])
    with wave.open(str(audio)) as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getnframes() > 0
