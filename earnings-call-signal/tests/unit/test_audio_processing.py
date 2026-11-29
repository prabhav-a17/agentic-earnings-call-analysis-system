from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from earnings_signal.audio.processing import (
    AudioFormatError, extract_clip, inspect_wav, plot_audio_overview, standardize_audio,
    waveform_peaks,
)
from earnings_signal.transcription.adapters import MockTranscriptAdapter
from earnings_signal.diarization.fallback import from_transcript_labels
from earnings_signal.schemas import TranscriptSegmentSchema


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 8000, channels: int = 1):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.astype("<i2").tobytes())


def test_audio_format_validation_rejects_bad_wav(tmp_path):
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not a wav")
    with pytest.raises(AudioFormatError):
        inspect_wav(path)


def test_audio_quality_flags_excessive_silence(tmp_path):
    path = tmp_path / "silent.wav"
    write_wav(path, np.zeros(16000, dtype=np.int16), sample_rate=16000)
    quality = inspect_wav(path, minimum_duration_seconds=0.5, maximum_silence_fraction=0.8)
    assert quality.duration_seconds == pytest.approx(1.0)
    assert quality.silence_fraction == pytest.approx(1.0)
    assert quality.status == "warning"
    assert "excessive_silence" in quality.warnings


def test_waveform_peaks_are_bounded_and_keep_amplitude_extrema(tmp_path):
    path = tmp_path / "waveform.wav"
    samples = np.concatenate([np.full(4000, -12000), np.full(4000, 16000)]).astype(np.int16)
    write_wav(path, samples, sample_rate=8000)
    result = waveform_peaks(path, maximum_points=4)
    assert result["duration_seconds"] == pytest.approx(1.0)
    assert len(result["peaks"]) <= 4
    assert min(point[0] for point in result["peaks"]) == pytest.approx(-12000 / 32768)
    assert max(point[1] for point in result["peaks"]) == pytest.approx(16000 / 32768)


def test_standardization_clip_and_plots(tmp_path):
    rate = 8000
    samples = (np.sin(np.arange(rate * 2) * 2 * np.pi * 220 / rate) * 8000).astype(np.int16)
    source = tmp_path / "source.wav"
    target = tmp_path / "standard.wav"
    write_wav(source, samples, sample_rate=rate)
    standardize_audio(source, target, target_sample_rate=16000)
    quality = inspect_wav(target)
    assert quality.sample_rate_hz == 16000
    assert quality.channels == 1
    assert quality.duration_seconds == pytest.approx(2.0, abs=0.01)
    clip = tmp_path / "clip.wav"
    extract_clip(target, clip, 0.5, 1.25)
    assert inspect_wav(clip, minimum_duration_seconds=0).duration_seconds == pytest.approx(0.75, abs=0.01)
    plots = plot_audio_overview(target, tmp_path / "plots")
    assert Path(plots["waveform"]).exists()
    assert Path(plots["spectrogram"]).exists()


def test_clip_rejects_invalid_range(tmp_path):
    source = tmp_path / "source.wav"
    write_wav(source, np.zeros(16000, dtype=np.int16), sample_rate=16000)
    with pytest.raises(ValueError):
        extract_clip(source, tmp_path / "clip.wav", 2.0, 3.0)


def test_mp3_decoder_converts_to_standard_wav(tmp_path):
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    rate = 8000
    samples = (np.sin(np.arange(rate * 2) * 2 * np.pi * 220 / rate) * 8000).astype(np.int16)
    source = tmp_path / "source.wav"
    mp3 = tmp_path / "source.mp3"
    target = tmp_path / "standard.wav"
    write_wav(source, samples, sample_rate=rate)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", str(source), str(mp3)], check=True)
    standardize_audio(mp3, target)
    quality = inspect_wav(target)
    assert quality.sample_rate_hz == 16000
    assert quality.channels == 1
    assert quality.duration_seconds == pytest.approx(2.0, abs=0.1)


def test_mock_transcription_preserves_unknown_audio_alignment():
    segment = TranscriptSegmentSchema(id="s1", call_id="c1", segment_type="unknown", text="Hello", source="fixture")
    result = MockTranscriptAdapter().transcribe("audio.wav", [segment])
    assert result.segments[0].start_time is None
    assert result.transcription_confidence is None
    assert result.mode == "existing_transcript_unaligned"
    assignment = from_transcript_labels([segment])[0]
    assert assignment.speaker_identification_confidence is None
    assert assignment.method == "unknown"
