"""Work out which executive gives each answer in a podcast-sourced (Whisper) call, in three tiers.

1. Named (certain): someone states the name. A hand-off in the call ("I'll turn it over to
   Colette", "Harvey, anything to add?") names whoever speaks next, and an executive who introduces
   themselves ("This is Colette") names themselves. A name a person types in on the page counts too.
2. Best guess (shown as a guess): no one states it, but something points to one person. In order:
   the analyst addressed that executive by name ("Satya, ...") and this is the first answer; the
   speaker refers to every other executive on the call as someone else ("Let me start, and Satya
   can add", so it's Amy); the voice's pitch matches that executive's samples from the company's
   calls (only when, across the company, voice picks agree with whom analysts addressed); or only
   one executive is on the call. A guess never names someone the speaker referred to as someone else.
3. "Management": nothing points to anyone.

Voice samples come only from named stretches: the episode's chapter markers for the prepared
remarks, hand-offs in the prepared remarks, and named Q&A answers. A best guess never feeds a
person's samples or their usual on the page.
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
LOW_PERCENTILE = 20  # see Recording.pitch
MIN_CHECKS, MIN_AGREEMENT = 3, 0.75  # voice guesses are used only if they agree with whom analysts addressed
CONFIRMED = ("transcript", "hand-off", "introduced", "user")
GUESSES = ("addressed", "the other executive", "voice", "only executive")
_INTRODUCED = re.compile(r"^(?i:(?:(?:hi|hello|yes|yeah|sure|okay|so|and),?\s+)*(?:this is|it's|it is))\s+"
                         r"(?P<n>[A-Z][a-z]+)\b(?!['\u2019]s)(?!\s+(?:a|an|the|our|very|really|not|just|is|was)\b)"
                         r"|^(?P<m>[A-Z][a-z]+)\s+here\b(?!['\u2019]s)")
_NAME = r"(?P<n>[A-Z][a-z]+)"
# The speaker talking about another executive, so not them: "Satya can add", "I'll let Amy talk",
# "Maybe I'll start, Satya", "as Jensen said", "Colette and I", "Amy, anything to add?".
_OTHERS = [re.compile(p) for p in (
    rf"\b(?:I'll|I will|I'd|[Ll]et me|I'm going to|I want to)\s+(?:let|have|ask|pass it to|hand it (?:over )?to|turn it (?:over )?to)\s+{_NAME}\b",
    rf"\b{_NAME},?\s+(?:you\s+)?(?:can|could|will|may|might|should|would|wants? to)\s+(?:also\s+)?"
    r"(?:add|talk|speak|comment|take|follow|chime|jump|fill|cover|address|expand|elaborate|weigh)\b",
    rf"\bI'll start(?: off)?,?\s+{_NAME}\b",
    rf"\b(?:[Aa]s|[Ll]ike)\s+{_NAME}\s+(?:just\s+)?(?:said|mentioned|noted|talked|described|outlined|referenced|pointed out|alluded)",
    rf"\b{_NAME}\s+and I\b",
    rf"\b{_NAME}(?:'s| has)\s+(?:already\s+)?(?:talked|mentioned|said|covered)\b",
    rf"\b{_NAME},\s+(?:do you want|did you want|anything|feel free|why don't you|maybe you|you want|go ahead|over to you)",
)]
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
        """Typical low pitch (Hz) over a window: the 20th percentile of its voiced frames, or None when
        it has too little clear voice.

        Not the median: on phone-quality audio a low voice's fundamental is faint, and the tracker
        often lands an octave up. On Microsoft's calls that put Satya Nadella's Q&A answers at a median
        of 165-213 Hz, overlapping Amy Hood's 205-216; their 20th percentiles are 122-140 and 180-190."""
        a, b = int(max(start, 0) * self.rate), int(min(end * self.rate, len(self.signal)))
        f0 = pitch_track(self.signal[a:b], self.rate)
        return float(np.percentile(f0, LOW_PERCENTILE)) if len(f0) >= 25 else None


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


def introduced(span: Span, roster) -> tuple[str, str] | None:
    """(name, sentence) when an executive names themselves in the first two sentences of their turn
    ("This is Colette." / "Thanks for the question. Jensen here.")."""
    for sentence in span.sentences[:2]:
        match = _INTRODUCED.match(sentence.text.strip())
        name = roster.executive(match.group("n") or match.group("m")) if match else None
        if name:
            return name, sentence.text.strip()
    return None


def call_samples(spans: list[Span], prepared_rows: list[dict], audio_path: Path | None, roster,
                 chapter_windows: list[tuple[float, float, str]] = (),
                 labeled: dict[str, str] | None = None) -> dict[str, list[float]]:
    """Name the turns whose speaker is stated, then take pitch samples (Hz, one per 20-second chunk)
    for every executive whose speech this call names.

    ``labeled``: {start of a turn's text: name} typed in on the page; a label beats everything else."""
    for span in spans:
        if span.kind != "executive":
            continue
        user = next((name for start, name in (labeled or {}).items() if start and span.text.startswith(start)), None)
        handed = roster.executive(span.handoff) if span.handoff else None
        self_named = None if handed else introduced(span, roster)
        if user:
            span.speaker = MANAGEMENT if user == MANAGEMENT else roster.executive(user) or user
            span.how = "user"
            span.note = "Marked as unknown on this page" if user == MANAGEMENT else "Labeled on this page"
        elif handed:
            span.speaker, span.how = handed, "hand-off"
            span.note = f'Named when the turn was handed over: "{(span.handoff_text or "").strip()[:140]}"'
        elif self_named:
            span.speaker, span.how = self_named[0], "introduced"
            span.note = f'Introduced themselves: "{self_named[1][:140]}"'
        else:
            span.speaker, span.how, span.note = MANAGEMENT, None, None
    if not audio_path or not Path(audio_path).is_file():
        return {}
    prepared = sentences([dict(row, role="prepared") for row in prepared_rows])
    stretches = prepared_samples(prepared, roster, list(chapter_windows))
    stretches += [(s.start, s.end, s.speaker, s.how) for s in spans
                  if s.kind == "executive" and s.how in CONFIRMED and s.speaker != MANAGEMENT]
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
    """Do voice picks agree with whom the analyst's question addressed by name?

    An addressed executive usually answers first, so on a company where pitch tells the executives
    apart the two mostly agree; when they don't, voice is not used even as a guess. An answer whose
    speaker refers to the addressed executive as someone else ("I'll let Satya talk about this") is
    left out: the analyst's choice of addressee is wrong there, not the voice."""
    checks = [(s.addressed_to, s.voice_pick) for s in spans
              if s.kind == "executive" and s.voice_pick and s.addressed_to and s.addressed_to not in s.others]
    agree = sum(a == b for a, b in checks)
    trusted = len(checks) < MIN_CHECKS or agree / len(checks) >= MIN_AGREEMENT
    return {"checked": len(checks), "agreed": agree, "trusted": trusted}


def others_named(span: Span, roster) -> dict[str, str]:
    """Executives the speaker of ``span`` talks about as someone else, with the words that show it."""
    found: dict[str, str] = {}
    for sentence in span.sentences:
        for pattern in _OTHERS:
            for match in pattern.finditer(sentence.text):
                name = roster.executive(match.group("n"))
                if name and name not in found:
                    found[name] = sentence.text.strip()
    return found


def directed_to(question: str, roster) -> str | None:
    """The one executive an analyst's question addresses by name ("Jensen, I'm curious..."), if any."""
    names = {roster.executive(m.group("n")) for m in _DIRECTED.finditer(question or "")}
    names.discard(None)
    return names.pop() if len(names) == 1 else None


def name_executives(spans: list[Span], audio_path: Path | None, roster, profiles: dict[str, list[float]],
                    candidates: list[str] | None = None) -> dict:
    """Collect the evidence for every turn not yet named (after ``call_samples``): whom the analyst
    addressed, and whom the voice clearly matches. ``finalize_names`` turns it into best guesses.

    ``profiles``: pitch samples per executive, pooled over the company's calls. ``candidates``: the
    executives listed for this call, when the episode lists them (otherwise everyone in ``profiles``)."""
    centre = {name: float(np.median(v)) for name, v in profiles.items() if len(v) >= MIN_SAMPLES}
    allowed = set(candidates or centre)
    centre = {n: f for n, f in centre.items() if n in allowed}
    everyone_heard = allowed <= set(centre)  # a voice pick needs samples for every candidate
    recording = Recording(Path(audio_path)) if audio_path and Path(audio_path).is_file() else None
    question = ""
    for span in spans:
        if span.kind == "analyst":
            question = span.text
            continue
        if span.kind != "executive":
            question = ""
            continue
        span.addressed_to = directed_to(question, roster)
        question = ""  # only the first answer after a question can be the person it addresses
        span.others = others_named(span, roster)
        if span.how in CONFIRMED:
            continue
        pitches = [p for a, b in _chunks(span.start, span.end) if recording and (p := recording.pitch(a, b))]
        if pitches and centre and everyone_heard:
            f0 = float(np.median(pitches))
            scores = sorted((semitones(f0, c), n) for n, c in centre.items())
            best, name = scores[0]
            if best <= NEAR and (len(scores) == 1 or scores[1][0] - best >= GAP):
                span.voice_pick = name
    return {"pitch_profiles": {n: round(c) for n, c in centre.items()}}


def finalize_names(spans: list[Span], candidates: list[str], voice_trusted: bool) -> dict:
    """Give every turn not named in the call a best guess, or "Management" when nothing points to anyone."""
    for span in spans:
        if span.kind != "executive" or span.how in CONFIRMED:
            continue
        rest = [c for c in candidates if c not in span.others]
        if span.addressed_to and span.addressed_to not in span.others:
            first = span.addressed_to.split()[0]
            span.speaker, span.how = span.addressed_to, "addressed"
            span.note = f"Best guess: the analyst addressed {first} by name and this is the first answer"
        elif span.others and len(rest) == 1:
            other, words = next(iter(span.others.items()))
            span.speaker, span.how = rest[0], "the other executive"
            span.note = (f'Best guess: the speaker refers to {other.split()[0]} as someone else ("{words[:120]}"), '
                         f"and {rest[0]} is the only other executive on this call")
        elif voice_trusted and span.voice_pick and span.voice_pick not in span.others:
            span.speaker, span.how = span.voice_pick, "voice"
            span.note = f"Best guess: the voice's pitch matches {span.voice_pick} on this company's calls"
        elif len(candidates) == 1 and candidates[0] not in span.others:
            span.speaker, span.how = candidates[0], "only executive"
            span.note = "Best guess: the only executive known to be on this call"
        else:
            span.speaker, span.how, span.note = MANAGEMENT, None, None
    answers = [s for s in spans if s.kind == "executive"]
    return {"answers": len(answers),
            "named": sum(1 for s in answers if s.how in CONFIRMED and s.speaker != MANAGEMENT),
            "guessed": sum(1 for s in answers if s.how in GUESSES),
            "unknown": sum(1 for s in answers if s.speaker == MANAGEMENT),
            "by_method": {m: sum(1 for s in answers if s.how == m) for m in CONFIRMED + GUESSES}}
