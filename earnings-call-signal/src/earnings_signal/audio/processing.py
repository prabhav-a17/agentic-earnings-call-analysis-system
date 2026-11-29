"""Local audio conversion, quality checks, plots, and timestamped clips."""

import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample_poly, spectrogram

from earnings_signal.schemas import AudioQualitySchema
from earnings_signal.schemas import TranscriptSegmentSchema


class AudioFormatError(ValueError):
    pass


def _open_pcm(path: str | Path):
    try:
        wav = wave.open(str(path), "rb")
        if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2 or wav.getnchannels() < 1:
            wav.close()
            raise AudioFormatError("WAV must contain 16-bit uncompressed PCM")
        return wav
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioFormatError(f"invalid or corrupted WAV: {path}") from exc


def inspect_wav(
    path: str | Path, minimum_duration_seconds: float = 1.0,
    maximum_silence_fraction: float = 0.8, silence_amplitude: float = 0.01,
) -> AudioQualitySchema:
    with _open_pcm(path) as wav:
        rate, channels, expected = wav.getframerate(), wav.getnchannels(), wav.getnframes()
        total = clipped = silent_frames = observed_frames = 0
        squared = 0.0
        peak = 0.0
        while True:
            frames = wav.readframes(rate)
            if not frames:
                break
            values = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
            total += len(values)
            mono = values.reshape(-1, channels).mean(axis=1)
            window = max(1, int(rate * 0.02))
            for offset in range(0, len(mono), window):
                block = mono[offset:offset + window]
                observed_frames += len(block)
                if math.sqrt(float(np.mean(block * block))) < silence_amplitude:
                    silent_frames += len(block)
            clipped += int(np.count_nonzero(np.abs(values) >= 0.999))
            squared += float(np.dot(values, values))
            peak = max(peak, float(np.max(np.abs(values))))
        if total != expected * channels:
            raise AudioFormatError("WAV data is truncated")
        duration = expected / rate
    warnings = []
    if duration < minimum_duration_seconds:
        warnings.append("too_short")
    silence_fraction = silent_frames / observed_frames if observed_frames else 1.0
    if silence_fraction > maximum_silence_fraction:
        warnings.append("excessive_silence")
    clipping_fraction = clipped / total if total else 0.0
    if clipping_fraction > 0.01:
        warnings.append("clipping")
    return AudioQualitySchema(
        duration_seconds=duration, sample_rate_hz=rate, channels=channels,
        rms=math.sqrt(squared / total) if total else 0.0, peak=peak,
        silence_fraction=silence_fraction, clipping_fraction=clipping_fraction,
        status="warning" if warnings else "ok", warnings=warnings,
    )


def waveform_peaks(path: str | Path, maximum_points: int = 2000) -> dict:
    """Return compact per-window extrema for a timeline without loading the full call."""
    if maximum_points < 1:
        raise ValueError("maximum_points must be positive")
    with _open_pcm(path) as wav:
        sample_rate, channels, frame_count = wav.getframerate(), wav.getnchannels(), wav.getnframes()
        frames_per_point = max(1, math.ceil(frame_count / maximum_points))
        peaks = []
        while True:
            frames = wav.readframes(frames_per_point)
            if not frames:
                break
            values = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if values.size % channels:
                raise AudioFormatError("WAV data contains an incomplete audio frame")
            mono = values.reshape(-1, channels).mean(axis=1)
            peaks.append([float(np.min(mono)), float(np.max(mono))])
    return {"duration_seconds": frame_count / sample_rate,
            "sample_rate_hz": sample_rate, "peaks": peaks}


def _decoder() -> tuple[str, str]:
    try:
        import imageio_ffmpeg
        return "ffmpeg", imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        return "ffmpeg", shutil.which("ffmpeg")
    if shutil.which("afconvert"):
        return "afconvert", shutil.which("afconvert")
    raise AudioFormatError("MP3/M4A decoding requires ffmpeg (recommended) or macOS afconvert")


def _normalize_pcm(source: Path, target: Path, target_peak: float = 0.8) -> None:
    quality = inspect_wav(source, minimum_duration_seconds=0, maximum_silence_fraction=1)
    scale = target_peak / quality.peak if quality.peak > 0 else 1.0
    with _open_pcm(source) as incoming, wave.open(str(target), "wb") as outgoing:
        outgoing.setnchannels(incoming.getnchannels())
        outgoing.setsampwidth(2)
        outgoing.setframerate(incoming.getframerate())
        while True:
            frames = incoming.readframes(incoming.getframerate())
            if not frames:
                break
            values = np.frombuffer(frames, dtype="<i2").astype(np.float32) * scale
            outgoing.writeframes(np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes())


def standardize_audio(source: str | Path, target: str | Path, target_sample_rate: int = 16000) -> Path:
    """Write mono 16-bit PCM WAV atomically; never change the source file."""
    source, target = Path(source), Path(target)
    if source.suffix.lower() not in {".wav", ".mp3", ".m4a", ".mp4", ".aac"}:
        raise AudioFormatError(f"unsupported audio extension: {source.suffix}")
    if target.exists():
        existing = inspect_wav(target)
        if existing.sample_rate_hz != target_sample_rate or existing.channels != 1:
            raise AudioFormatError("existing standardized output has incompatible format")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix=".wav", prefix="audio_decode_", dir=target.parent)
    os.close(fd)
    decode_path = Path(temporary)
    fd, temporary = tempfile.mkstemp(suffix=".wav", prefix="audio_normalize_", dir=target.parent)
    os.close(fd)
    normalized_path = Path(temporary)
    try:
        if source.suffix.lower() == ".wav":
            with _open_pcm(source) as wav:
                channels, rate = wav.getnchannels(), wav.getframerate()
                values = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
                if channels > 1:
                    values = values.reshape(-1, channels).mean(axis=1)
                if rate != target_sample_rate:
                    divisor = math.gcd(rate, target_sample_rate)
                    values = resample_poly(values, target_sample_rate // divisor, rate // divisor)
                with wave.open(str(decode_path), "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(target_sample_rate)
                    out.writeframes(np.clip(np.rint(values), -32768, 32767).astype("<i2").tobytes())
        else:
            kind, decoder = _decoder()
            if kind == "ffmpeg":
                command = [decoder, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                           "-ac", "1", "-ar", str(target_sample_rate), "-c:a", "pcm_s16le", str(decode_path)]
            else:
                command = [decoder, str(source), "-o", str(decode_path), "-f", "WAVE", "-d", f"LEI16@{target_sample_rate}", "-c", "1"]
            result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
            if result.returncode:
                raise AudioFormatError(f"audio decoding failed: {result.stderr[-500:]}")
        _normalize_pcm(decode_path, normalized_path)
        quality = inspect_wav(normalized_path, minimum_duration_seconds=0)
        if quality.sample_rate_hz != target_sample_rate or quality.channels != 1:
            raise AudioFormatError("decoder did not produce requested format")
        normalized_path.replace(target)
        return target
    finally:
        decode_path.unlink(missing_ok=True)
        normalized_path.unlink(missing_ok=True)


def extract_clip(source: str | Path, target: str | Path, start_time: float, end_time: float) -> Path:
    source, target = Path(source), Path(target)
    with _open_pcm(source) as wav:
        duration = wav.getnframes() / wav.getframerate()
        if start_time < 0 or end_time <= start_time or end_time > duration:
            raise ValueError("clip timestamps must be ordered and within audio duration")
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        first = int(start_time * wav.getframerate())
        last = int(end_time * wav.getframerate())
        wav.setpos(first)
        frames = wav.readframes(last - first)
        with wave.open(str(target), "wb") as out:
            out.setparams(wav.getparams())
            out.writeframes(frames)
    return target


def plot_audio_overview(source: str | Path, output_dir: str | Path) -> dict[str, str]:
    """Make bounded-memory whole-call waveform and coarse spectrogram plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem
    wave_path = output_dir / f"{stem}_waveform.png"
    spec_path = output_dir / f"{stem}_spectrogram.png"
    if wave_path.exists() and spec_path.exists():
        return {"waveform": str(wave_path), "spectrogram": str(spec_path)}
    times, minima, maxima, powers = [], [], [], []
    with _open_pcm(source) as wav:
        rate = wav.getframerate()
        step = rate
        index = 0
        while True:
            frames = wav.readframes(step)
            if not frames:
                break
            samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if samples.size == 0:
                break
            times.append(index + len(samples) / (2 * rate))
            minima.append(float(samples.min()))
            maxima.append(float(samples.max()))
            analysis = samples if len(samples) >= 1024 else np.pad(samples, (0, 1024 - len(samples)))
            _, _, spec = spectrogram(analysis, fs=rate, nperseg=1024)
            powers.append(np.mean(spec, axis=1))
            index += len(samples) / rate
    if not times:
        raise AudioFormatError("audio has no samples")
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.fill_between(times, minima, maxima, color="#2563eb", alpha=0.7)
    ax.set(xlabel="Time (seconds)", ylabel="Amplitude", title="Whole-call waveform envelope")
    fig.tight_layout()
    fig.savefig(wave_path, dpi=120)
    plt.close(fig)
    spectrum = np.stack(powers, axis=1)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.imshow(10 * np.log10(np.maximum(spectrum, 1e-12)), origin="lower", aspect="auto",
              extent=[0, times[-1], 0, rate / 2], cmap="magma")
    ax.set(xlabel="Time (seconds)", ylabel="Frequency (Hz)", title="Whole-call spectrogram (1-second bins)")
    fig.tight_layout()
    fig.savefig(spec_path, dpi=120)
    plt.close(fig)
    return {"waveform": str(wave_path), "spectrogram": str(spec_path)}


def plot_speaker_timeline(segments: list[TranscriptSegmentSchema], target: str | Path) -> Path:
    """Plot timestamped transcript labels; omitted turns retain unknown timing."""
    timed = [s for s in segments if s.start_time is not None and s.end_time is not None]
    if not timed:
        raise ValueError("speaker timeline requires timestamped turns")
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(s.speaker_name or "Unknown" for s in timed))
    positions = {name: index for index, name in enumerate(names)}
    colors = {"management": "#2563eb", "analyst": "#f59e0b", "operator": "#64748b", "unknown": "#a855f7"}
    fig, ax = plt.subplots(figsize=(12, max(2.5, len(names) * 0.55)))
    for segment in timed:
        name = segment.speaker_name or "Unknown"
        ax.broken_barh([(segment.start_time, max(0.01, segment.end_time - segment.start_time))],
                       (positions[name] - 0.35, 0.7), facecolors=colors.get(segment.speaker_role or "unknown", "#a855f7"))
    ax.set_yticks(list(positions.values()), names)
    ax.set(xlabel="Time (seconds)", title="Transcript-labeled speaker turns")
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target
