"""Per-turn acoustic descriptors. Values describe sound patterns, not deception."""

import math
import re
from pathlib import Path
import wave

import numpy as np

from earnings_signal.schemas import FeatureValue, TranscriptSegmentSchema


METHOD = "numpy_fft_v1"
UNITS = {
    "segment_duration": "seconds", "words_per_minute": "words/minute",
    "speaking_rate": "words/minute", "pause_count": "count",
    "average_pause_duration": "seconds", "long_pause_count": "count",
    "pitch_mean": "Hz", "pitch_variance": "Hz^2", "pitch_range": "Hz",
    "rms_energy": "normalized_amplitude", "vocal_energy": "normalized_amplitude^2",
    "jitter": "fraction", "shimmer": "fraction",
}


def _pitch_samples(signal: np.ndarray, rate: int) -> np.ndarray:
    frame_length = int(0.04 * rate)
    if len(signal) < frame_length:
        return np.array([], dtype=float)
    starts = np.linspace(0, len(signal) - frame_length, num=min(20, max(1, len(signal) // frame_length)), dtype=int)
    pitches = []
    low_lag, high_lag = max(1, rate // 400), min(frame_length - 1, rate // 75)
    for start in starts:
        frame = signal[start:start + frame_length]
        if float(np.sqrt(np.mean(frame * frame))) < 0.015:
            continue
        centered = (frame - frame.mean()) * np.hanning(len(frame))
        nfft = 1 << (2 * frame_length - 1).bit_length()
        spectrum = np.fft.rfft(centered, n=nfft)
        autocorrelation = np.fft.irfft(spectrum * np.conj(spectrum), n=nfft)
        if autocorrelation[0] <= 0:
            continue
        lag = low_lag + int(np.argmax(autocorrelation[low_lag:high_lag + 1]))
        if autocorrelation[lag] / autocorrelation[0] >= 0.25:
            pitches.append(rate / lag)
    return np.asarray(pitches, dtype=float)


def _pause_lengths(signal: np.ndarray, rate: int) -> list[float]:
    window = max(1, round(0.1 * rate))
    silent = []
    for offset in range(0, len(signal), window):
        block = signal[offset:offset + window]
        silent.append(float(np.sqrt(np.mean(block * block))) < 0.015)
    lengths = []
    run = 0
    for is_silent in silent + [False]:
        if is_silent:
            run += 1
        elif run:
            seconds = run * window / rate
            if seconds >= 0.2:
                lengths.append(seconds)
            run = 0
    return lengths


def extract_turn_features(audio_path: str | Path, segment: TranscriptSegmentSchema) -> dict[str, FeatureValue]:
    """Extract features only when the segment's full time range is inside audio."""
    with wave.open(str(audio_path), "rb") as wav:
        rate, channels, duration = wav.getframerate(), wav.getnchannels(), wav.getnframes() / wav.getframerate()
        if wav.getsampwidth() != 2 or channels != 1:
            raise ValueError("acoustic extractor requires 16-bit mono WAV")
        if (segment.start_time is None or segment.end_time is None or segment.start_time < 0
                or segment.end_time <= segment.start_time or segment.end_time > duration):
            return {name: FeatureValue(name=name, value=None, unit=unit, method=METHOD,
                                       quality_flag="timestamp_invalid", error_message="segment time range is missing or outside audio")
                    for name, unit in UNITS.items()}
        first, last = int(segment.start_time * rate), int(segment.end_time * rate)
        wav.setpos(first)
        signal = np.frombuffer(wav.readframes(last - first), dtype="<i2").astype(np.float32) / 32768.0
    seconds = (last - first) / rate
    if seconds <= 0 or signal.size == 0:
        return {name: FeatureValue(name=name, value=None, unit=unit, method=METHOD,
                                   quality_flag="timestamp_invalid", error_message="empty audio interval")
                for name, unit in UNITS.items()}
    word_count = len(re.findall(r"\b[\w'-]+\b", segment.text))
    pauses = _pause_lengths(signal, rate)
    pitch = _pitch_samples(signal, rate)
    values = {
        "segment_duration": seconds,
        "words_per_minute": word_count * 60 / seconds,
        "speaking_rate": word_count * 60 / max(0.001, seconds - sum(pauses)),
        "pause_count": float(len(pauses)),
        "average_pause_duration": float(np.mean(pauses)) if pauses else 0.0,
        "long_pause_count": float(sum(p >= 0.5 for p in pauses)),
        "pitch_mean": float(np.mean(pitch)) if len(pitch) >= 3 else None,
        "pitch_variance": float(np.var(pitch)) if len(pitch) >= 3 else None,
        "pitch_range": float(np.max(pitch) - np.min(pitch)) if len(pitch) >= 3 else None,
        "rms_energy": float(np.sqrt(np.mean(signal * signal))),
        "vocal_energy": float(np.mean(signal * signal)),
        "jitter": None,
        "shimmer": None,
    }
    output = {}
    for name, value in values.items():
        flag = "unavailable" if name in {"jitter", "shimmer"} else (
            "low_voiced_coverage" if name.startswith("pitch_") and value is None else
            "speaker_unaligned" if segment.speaker_role == "unknown" else "ok"
        )
        error = "Reliable voiced-period tracking is not implemented" if name in {"jitter", "shimmer"} else None
        output[name] = FeatureValue(name=name, value=value, unit=UNITS[name], method=METHOD,
                                    quality_flag=flag, error_message=error)
    return output


def extract_annotation_clip_features(audio_path: str | Path) -> dict[str, float | None]:
    """Extract audio-only, reproducible features for a manually rated clip.

    Transcript-dependent speech rate is intentionally excluded: annotation
    bundles do not contain transcript text, and adding it would break blinding.
    """
    with wave.open(str(audio_path), "rb") as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if channels != 1 or width != 2 or rate <= 0:
            raise ValueError("annotation clip features require positive-rate, 16-bit mono WAV")
        frames = wav.getnframes()
        if frames <= 0:
            raise ValueError("annotation clip WAV contains no frames")
        signal = np.frombuffer(wav.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0
    seconds = len(signal) / rate
    pauses = _pause_lengths(signal, rate)
    pitch = _pitch_samples(signal, rate)
    frame_length = max(1, round(0.04 * rate))
    pitch_frame_count = min(20, max(1, len(signal) // frame_length))
    return {
        "duration_seconds": float(seconds),
        "pause_count": float(len(pauses)),
        "average_pause_duration": float(np.mean(pauses)) if pauses else 0.0,
        "long_pause_count": float(sum(pause >= 0.5 for pause in pauses)),
        "pitch_mean": float(np.mean(pitch)) if len(pitch) >= 3 else None,
        "pitch_variance": float(np.var(pitch)) if len(pitch) >= 3 else None,
        "pitch_range": float(np.ptp(pitch)) if len(pitch) >= 3 else None,
        "pitch_observed_fraction": float(len(pitch) / pitch_frame_count),
        "rms_energy": float(np.sqrt(np.mean(signal * signal))),
        "vocal_energy": float(np.mean(signal * signal)),
    }
