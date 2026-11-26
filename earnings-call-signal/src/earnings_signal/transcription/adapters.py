"""Structured transcription adapters. Whisper uses an explicitly local model file."""

from pathlib import Path
import wave

import numpy as np

from earnings_signal.models.ids import stable_id
from earnings_signal.schemas import TranscriptSegmentSchema, TranscriptionResult


class MockTranscriptAdapter:
    """Reuse provided transcript; never claim it was produced from audio."""

    def transcribe(self, audio_path: str | Path, reference_segments: list[TranscriptSegmentSchema]) -> TranscriptionResult:
        aligned = bool(reference_segments) and all(
            segment.start_time is not None and segment.end_time is not None for segment in reference_segments
        )
        return TranscriptionResult(
            mode="existing_transcript_timestamps" if aligned else "existing_transcript_unaligned",
            model_version="mock-v1", segments=reference_segments,
            transcription_confidence=None,
            warnings=["not_audio_transcribed", "audio_alignment_unverified"],
        )


class WhisperAdapter:
    """Run installed Whisper with a checkpoint already downloaded to disk."""

    def __init__(self, model_path: str | Path, device: str = "cpu"):
        self.model_path = Path(model_path)
        self.device = device
        if not self.model_path.is_file():
            raise FileNotFoundError(f"local Whisper model is missing: {self.model_path}")

    def transcribe(self, audio_path: str | Path, call_id: str) -> TranscriptionResult:
        import whisper

        model = whisper.load_model(str(self.model_path), device=self.device)
        with wave.open(str(audio_path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getframerate() != 16000 or wav.getsampwidth() != 2:
                raise ValueError("Whisper adapter expects standardized 16-kHz mono 16-bit WAV")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        raw = model.transcribe(samples, fp16=self.device != "cpu", verbose=None)
        segments = [
            TranscriptSegmentSchema(
                id=stable_id("whisper_segment", call_id, str(index), item["text"].strip()),
                call_id=call_id, speaker_id=None, speaker_name=None, speaker_role="unknown",
                segment_type="unknown", start_time=float(item["start"]), end_time=float(item["end"]),
                text=item["text"].strip(), source=f"whisper:{self.model_path.stem}", confidence=None,
            )
            for index, item in enumerate(raw.get("segments", [])) if item["text"].strip()
        ]
        return TranscriptionResult(mode="whisper", model_version=self.model_path.stem,
                                   segments=segments, transcription_confidence=None,
                                   warnings=["speaker_identity_unverified", "transcription_confidence_unavailable"])
