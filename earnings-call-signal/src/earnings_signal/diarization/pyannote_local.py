"""Optional, local-only adapter for a fully downloaded pyannote pipeline."""

from __future__ import annotations

import os
from pathlib import Path

from earnings_signal.schemas import DiarizationResult, DiarizedTurn
from earnings_signal.providers.interfaces import DiarizationProvider


class PyannoteLocalDiarizationProvider(DiarizationProvider):
    """Run an offline pyannote pipeline directory; remote model IDs are rejected."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        config_path = (self.checkpoint_path if self.checkpoint_path.is_file()
                       else self.checkpoint_path / "config.yaml")
        if not self.checkpoint_path.exists() or not config_path.is_file():
            raise ValueError("pyannote checkpoint must be a local directory containing config.yaml")
        self.device_name = device

        # This provider is deliberately offline and disables optional telemetry.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError("install the optional 'diarization' dependencies to use pyannote") from exc
        try:
            pipeline = Pipeline.from_pretrained(str(self.checkpoint_path))
            if pipeline is None:
                raise RuntimeError("pyannote did not load the local pipeline")
            pipeline.to(torch.device(device))
        except Exception as exc:
            raise RuntimeError(f"could not load offline pyannote checkpoint at {self.checkpoint_path}: {exc}") from exc
        self._pipeline = pipeline
        try:
            from importlib.metadata import version
            package_version = version("pyannote.audio")
        except Exception:
            package_version = "unknown"
        self.model_version = f"{self.checkpoint_path.name}:pyannote.audio-{package_version}"

    def diarize(self, audio_path: str | Path) -> DiarizationResult:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"audio file not found: {path}")
        output = self._pipeline(str(path))
        annotation = getattr(output, "speaker_diarization", output)
        turns = []
        try:
            tracks = annotation.itertracks(yield_label=True)
            for turn, _track, speaker_label in tracks:
                turns.append(DiarizedTurn(start_time=float(turn.start), end_time=float(turn.end),
                                          speaker_label=str(speaker_label), confidence=None))
        except AttributeError as exc:
            raise RuntimeError("pyannote output did not expose a speaker_diarization annotation") from exc
        return DiarizationResult(
            provider="pyannote_local", model_version=self.model_version, turns=turns,
            warnings=["speaker_cluster_is_not_person_identity", "management_or_analyst_role_not_inferred",
                      "diarization_confidence_unavailable"],
        )
