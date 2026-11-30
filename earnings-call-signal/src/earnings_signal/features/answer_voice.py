"""Voice features over one executive's Q&A answer intervals in a call, normalized for recording gain."""

import re
from pathlib import Path
import wave

import numpy as np

from earnings_signal.features.acoustic import _pause_lengths, _pitch_samples

METHOD = "answer_voice_v1"
REFERENCE_LEVEL = 0.1
CHUNK_SECONDS = 1.0
VOICE_FEATURES = ("pause_rate", "mean_pause_seconds", "speech_rate", "pitch_mean_hz", "pitch_variability_st",
                  "energy_variability_db")


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def read_interval(wav: wave.Wave_read, start: float, end: float) -> np.ndarray:
    rate = wav.getframerate()
    first, last = int(start * rate), min(int(end * rate), wav.getnframes())
    if last <= first:
        return np.array([], dtype=np.float32)
    wav.setpos(first)
    return np.frombuffer(wav.readframes(last - first), dtype="<i2").astype(np.float32) / 32768.0


def frame_levels(signal: np.ndarray, rate: int, seconds: float = 0.1) -> np.ndarray:
    window = max(1, round(seconds * rate))
    count = len(signal) // window
    if count == 0:
        return np.array([], dtype=float)
    frames = signal[:count * window].reshape(count, window)
    return np.sqrt(np.mean(frames * frames, axis=1))


def normalize_gain(signal: np.ndarray, rate: int) -> np.ndarray:
    levels = frame_levels(signal, rate)
    if levels.size == 0 or float(np.percentile(levels, 90)) <= 0:
        return signal
    return signal * (REFERENCE_LEVEL / float(np.percentile(levels, 90)))


def interval_voice(audio_path: str | Path, intervals: list[dict]) -> dict[str, float | None]:
    """intervals: [{start_time, end_time, words}], already trimmed to one executive's answer speech."""
    pauses, pitches, levels, seconds, words = [], [], [], 0.0, 0
    with wave.open(str(audio_path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("answer voice features require 16-bit mono WAV")
        rate = wav.getframerate()
        for interval in intervals:
            signal = read_interval(wav, float(interval["start_time"]), float(interval["end_time"]))
            if signal.size < rate:
                continue
            signal = normalize_gain(signal, rate)
            seconds += signal.size / rate
            words += int(interval.get("words") or 0)
            pauses.extend(_pause_lengths(signal, rate))
            step = int(CHUNK_SECONDS * rate)
            for offset in range(0, signal.size - step + 1, step):
                pitches.extend(_pitch_samples(signal[offset:offset + step], rate).tolist())
            loud = frame_levels(signal, rate, 0.05)
            levels.extend(20 * np.log10(loud[loud > REFERENCE_LEVEL / 10]))
    if seconds <= 0:
        return {name: None for name in VOICE_FEATURES} | {"answer_seconds": 0.0, "answer_words": 0}
    speaking = max(1.0, seconds - sum(pauses))
    pitch = np.asarray(pitches, dtype=float)
    semitones = 12 * np.log2(pitch / np.median(pitch)) if pitch.size >= 10 else None
    return {
        "pause_rate": len(pauses) / (seconds / 60),
        "mean_pause_seconds": float(np.mean(pauses)) if pauses else 0.0,
        "speech_rate": words * 60 / speaking if words else None,
        "pitch_mean_hz": float(np.median(pitch)) if pitch.size >= 10 else None,
        "pitch_variability_st": (float(np.median(np.abs(semitones - np.median(semitones))) * 1.4826)
                                 if semitones is not None else None),
        "energy_variability_db": float(np.std(levels)) if len(levels) >= 10 else None,
        "answer_seconds": seconds,
        "answer_words": words,
    }
