"""Work out which executive gives each answer in a podcast-sourced (Whisper) call.

Whisper gives words and times but no speaker names. Names come only from places that state them:

1. the episode's chapter markers for the prepared remarks ("2:10 Colette Kress, EVP and CFO");
2. hand-offs in the prepared remarks ("I'll turn the call over to Colette"), which name whoever
   speaks next until the following hand-off;
3. hand-offs inside answers ("Harvey, anything to add?").

Each named stretch is a voice sample. The company's samples are pooled across its sourced calls,
and an unnamed answer is matched on the speaker's typical voice pitch (median fundamental
frequency over the answer): it takes a name only when that person's pitch is close (within
``NEAR`` semitones) and every other executive on the call is clearly further away (``GAP``
semitones more). Pitch separates voices that differ a lot (most often a man and a woman); two
executives with similar voices stay "Management" unless a hand-off names them. When the analyst
addresses one executive by name and the voice does not contradict it, that executive is used.
Across a company's calls, voice names must also agree with whom analysts addressed by name
(``voice_check``); if they don't, they are withdrawn and those answers stay "Management".
Nothing is guessed: on the NVIDIA calls checked against FactSet transcripts every name given was
right (see ``scripts/validate_sourced_calls.py``).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import wave

import numpy as np

from earnings_signal.brief.sourced import Sentence, Span, handoff_name, sentences

MANAGEMENT = "Management"
CHUNK_SECONDS = 20.0
MAX_CHUNKS = 30
MIN_SAMPLES = 3
NEAR = 4.0  # semitones: an answer's pitch must be this close to the person's samples
GAP = 1.5  # semitones: and every other candidate this much further away
MIN_CHECKS, MIN_AGREEMENT = 3, 0.75  # voice names are kept only if they agree with whom analysts addressed
_DIRECTED = re.compile(r"(?:^|[.?!]\s+|\b(?:for|to|ask)\s+)(?P<n>[A-Z][a-z]+)(?:,|\s+(?:I|if|can|could|would|maybe))")


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate, width, channels = handle.getframerate(), handle.getsampwidth(), handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    if width != 2:
        raise ValueError("expected 16-bit PCM audio")
    signal = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        signal = signal.reshape(-1, channels).mean(axis=1)
    return signal, rate


def pitch_track(signal: np.ndarray, rate: int) -> np.ndarray:
    """Fundamental frequency (Hz) of the louder, clearly voiced 40 ms frames (autocorrelation)."""
    frame, hop = int(0.04 * rate), int(0.02 * rate)
    if len(signal) < frame * 4:
        return np.array([])
    signal = np.ascontiguousarray(signal)
    count = 1 + (len(signal) - frame) // hop
    frames = np.lib.stride_tricks.as_strided(signal, shape=(count, frame), strides=(signal.strides[0] * hop, signal.strides[0]))
    rms = np.sqrt((frames ** 2).mean(axis=1))
    frames = frames[rms > np.percentile(rms, 50)]
    frames = (frames - frames.mean(axis=1, keepdims=True)) * np.hanning(frame)
    nfft = 1 << (2 * frame - 1).bit_length()
    spectrum = np.fft.rfft(frames, n=nfft, axis=1)
    auto = np.fft.irfft(spectrum * np.conj(spectrum), n=nfft, axis=1)
    low, high = rate // 400, rate // 70
    lag = low + np.argmax(auto[:, low:high + 1], axis=1)
    strength = auto[np.arange(len(auto)), lag] / np.maximum(auto[:, 0], 1e-9)
    return (rate / lag)[strength >= 0.35]


class Recording:
    def __init__(self, audio_path: Path):
        self.signal, self.rate = _read_wav(Path(audio_path))

    def pitch(self, start: float, end: float) -> float | None:
        """Median pitch (Hz) over a window, or None when it has too little clear voice."""
        a, b = int(max(start, 0) * self.rate), int(min(end * self.rate, len(self.signal)))
        f0 = pitch_track(self.signal[a:b], self.rate)
        return float(np.median(f0)) if len(f0) >= 25 else None


def semitones(a: float, b: float) -> float:
    return abs(12.0 * np.log2(a / b))


def _chunks(start: float, end: float) -> list[tuple[float, float]]:
    out, t = [], start
    while t < end - 2.0:
        out.append((t, min(t + CHUNK_SECONDS, end)))
        t += CHUNK_SECONDS
    if len(out) > MAX_CHUNKS:
        step = len(out) / MAX_CHUNKS
        out = [out[int(i * step)] for i in range(MAX_CHUNKS)]
    return out


def prepared_samples(prepared: list[Sentence], roster, chapter_windows: list[tuple[float, float, str]]) -> list[tuple[float, float, str, str]]:
    """(start, end, name, how) for stretches of the prepared remarks whose speaker is stated."""
    samples = [(a, b, name, "chapter") for a, b, name in chapter_windows]
    current, begun = None, None
    for i, sentence in enumerate(prepared):
        heard = handoff_name(sentence.text)
        if heard:
            if current and begun is not None:
                samples.append((begun, sentence.end, current, "hand-off"))
            current = roster.executive(heard)
            begun = prepared[i + 1].start if i + 1 < len(prepared) else None
    if current and begun is not None and prepared:
        samples.append((begun, prepared[-1].end, current, "hand-off"))
    return samples


def call_samples(spans: list[Span], prepared_rows: list[dict], audio_path: Path | None, roster,
                 chapter_windows: list[tuple[float, float, str]] = ()) -> dict[str, list[float]]:
    """Pitch samples (Hz, one per 20-second chunk) for every executive whose speech this call names."""
    for span in spans:
        if span.kind == "executive":
            span.speaker = (roster.executive(span.handoff) if span.handoff else None) or MANAGEMENT
    if not audio_path or not Path(audio_path).is_file():
        return {}
    prepared = sentences([dict(row, role="prepared") for row in prepared_rows])
    stretches = prepared_samples(prepared, roster, list(chapter_windows))
    stretches += [(s.start, s.end, s.speaker, "hand-off") for s in spans if s.kind == "executive" and s.speaker != MANAGEMENT]
    recording = Recording(Path(audio_path))
    out: dict[str, list[float]] = defaultdict(list)
    for start, end, name, _ in stretches:
        for a, b in _chunks(start, end):
            f0 = recording.pitch(a, b)
            if f0:
                out[name].append(round(f0, 1))
    return dict(out)


def call_candidates(order: list[str], index: int, samples: dict[str, dict[str, list[float]]],
                    listed: list[str] | None, roster) -> list[str]:
    """Executives who could be speaking on call ``order[index]``: the episode's own list when the
    publisher gives one, otherwise anyone named on this call or on the sourced calls just before and
    after it."""
    if listed:
        return sorted({roster.executive(n) or n for n in listed} - roster.relations)
    names: set[str] = set()
    for k in (index - 1, index, index + 1):
        if 0 <= k < len(order):
            names |= set(samples.get(order[k], {}))
    return sorted(names - roster.relations)


def voice_check(spans: list[Span]) -> dict:
    """Do the voice-named answers agree with whom the analyst's question addressed by name?

    An addressed executive usually answers first, so on a company where voice naming works the two
    mostly agree (NVIDIA: see the README). When they disagree, pitch is not telling these executives
    apart on this company's recordings (their voices may sound different in the Q&A than in the
    prepared remarks), and voice names are withdrawn."""
    checks = [(s.addressed_to, s.speaker) for s in spans if s.kind == "executive" and s.how == "voice" and s.addressed_to]
    agree = sum(a == b for a, b in checks)
    trusted = len(checks) < MIN_CHECKS or agree / len(checks) >= MIN_AGREEMENT
    return {"checked": len(checks), "agreed": agree, "trusted": trusted}


def withdraw_voice_names(spans: list[Span]) -> int:
    count = 0
    for span in spans:
        if span.kind == "executive" and span.how in ("voice", "addressed + voice"):
            span.speaker, span.how = MANAGEMENT, None
            count += 1
    return count


def directed_to(question: str, roster) -> str | None:
    """The one executive an analyst's question addresses by name ("Jensen, I'm curious..."), if any."""
    names = {roster.executive(m.group("n")) for m in _DIRECTED.finditer(question or "")}
    names.discard(None)
    return names.pop() if len(names) == 1 else None


def name_executives(spans: list[Span], audio_path: Path | None, roster, profiles: dict[str, list[float]],
                    candidates: list[str] | None = None) -> dict:
    """Name every executive span still called "Management" (after ``call_samples``).

    ``profiles``: pitch samples per executive, pooled over the company's calls. ``candidates``: the
    executives listed for this call, when the episode lists them (otherwise everyone in ``profiles``)."""
    centre = {name: float(np.median(v)) for name, v in profiles.items() if len(v) >= MIN_SAMPLES}
    allowed = set(candidates or centre)
    centre = {n: f for n, f in centre.items() if n in allowed}
    everyone_heard = allowed <= set(centre)  # voice alone may name someone only if every candidate has samples
    recording = Recording(Path(audio_path)) if audio_path and Path(audio_path).is_file() else None
    method, question = {}, ""
    answers = [s for s in spans if s.kind == "executive"]
    for span in spans:
        if span.kind == "analyst":
            question = span.text
            continue
        if span.kind != "executive":
            question = ""
            continue
        directed = directed_to(question, roster)
        span.addressed_to = directed
        if span.speaker != MANAGEMENT:
            method[id(span)] = span.how = "hand-off"
            question = ""
            continue
        pitches = [p for a, b in _chunks(span.start, span.end) if recording and (p := recording.pitch(a, b))]
        if pitches and centre:
            f0 = float(np.median(pitches))
            scores = sorted((semitones(f0, c), n) for n, c in centre.items())
            near = [n for d, n in scores if d <= NEAR]
            best, name = scores[0]
            clear = best <= NEAR and (len(scores) == 1 or scores[1][0] - best >= GAP)
            if clear and everyone_heard and (len(scores) > 1 or directed in (None, name)):
                span.speaker, method[id(span)] = name, "voice"
            elif directed and directed in near:
                span.speaker, method[id(span)] = directed, "addressed + voice"
            span.how = method.get(id(span))
        question = ""  # only the first answer after a question can be the person it addresses
    return {"answers": len(answers), "named": sum(1 for s in answers if s.speaker != MANAGEMENT),
            "by_method": {m: sum(1 for v in method.values() if v == m) for m in ("hand-off", "voice", "addressed + voice")},
            "pitch_profiles": {n: round(c) for n, c in centre.items()}}
