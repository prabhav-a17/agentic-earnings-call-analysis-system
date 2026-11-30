"""Validated, file-based configuration with environment overrides for local paths."""

from pathlib import Path
import os

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml


class Thresholds(BaseModel):
    positive: float = -0.5
    negative: float = 0.5

    @model_validator(mode="after")
    def check_order(self):
        if self.positive >= self.negative:
            raise ValueError("positive threshold must be below negative threshold")
        return self


class SignalSettings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    weights: dict[str, float]
    thresholds: Thresholds
    model_version: str = "local-rules-v0"

    @model_validator(mode="after")
    def check_weights(self):
        if not self.weights or any(value < 0 for value in self.weights.values()):
            raise ValueError("signal weights must be nonnegative and nonempty")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("signal weights must sum to 1")
        return self


class BaselineSettings(BaseModel):
    minimum_observations: int = Field(default=3, ge=2)
    max_silence_fraction_delta: float = Field(default=0.2, ge=0, le=1)


class ProcessingSettings(BaseModel):
    max_retries: int = Field(default=3, ge=0)


class ReviewSettings(BaseModel):
    minimum_confidence: float = Field(default=0.6, ge=0, le=1)


class AudioSettings(BaseModel):
    target_sample_rate: int = Field(default=16000, gt=0)
    minimum_duration_seconds: float = Field(default=1.0, ge=0)
    maximum_silence_fraction: float = Field(default=0.8, ge=0, le=1)


class ProviderSettings(BaseModel):
    transcript: str = "local_file"
    audio: str = "local_file"
    market_data: str = "mock"
    earnings_calendar: str = "mock"


class ModelSettings(BaseModel):
    transcription: str = "mock"
    diarization: str = "transcript_labels"
    linguistic: str = "local_rules"
    linguistic_model: str = "qwen3.5:9b"
    ollama_base_url: str = "http://127.0.0.1:11434"
    linguistic_timeout_seconds: float = Field(default=180.0, gt=0)
    llm: str = "anthropic"
    llm_model: str = "claude-haiku-5-5"


class PathSettings(BaseModel):
    data_root: str = "data"
    database_url: str = "sqlite:///data/processed/earnings_signal.db"


class AppConfig(BaseModel):
    signal: SignalSettings
    baseline: BaselineSettings = BaselineSettings()
    processing: ProcessingSettings = ProcessingSettings()
    review: ReviewSettings = ReviewSettings()
    audio: AudioSettings = AudioSettings()
    providers: ProviderSettings = ProviderSettings()
    models: ModelSettings = ModelSettings()
    paths: PathSettings = PathSettings()


def load_config(path: str | Path) -> AppConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("configuration must be a YAML mapping")
    paths = data.setdefault("paths", {})
    if "EARNINGS_SIGNAL_DATABASE_URL" in os.environ:
        paths["database_url"] = os.environ["EARNINGS_SIGNAL_DATABASE_URL"]
    if "EARNINGS_SIGNAL_DATA_ROOT" in os.environ:
        paths["data_root"] = os.environ["EARNINGS_SIGNAL_DATA_ROOT"]
    return AppConfig.model_validate(data)
