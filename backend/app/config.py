"""Centralised app config sourced from environment variables."""
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "agileworld"

    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expires_minutes: int = 60

    model_path: str = "ml/checkpoints/mental_health_cnn.keras"
    model_input_size: int = 224
    prediction_cache_size: int = 512

    allowed_origins: str = "http://localhost:3000"
    max_upload_bytes: int = 8 * 1024 * 1024

    # Anthropic API — used by the clinical-note drafter.
    anthropic_api_key: str = ""
    # Default to Haiku 4.5: fast, cheap (~$0.001 / draft), plenty capable for
    # templated SOAP-note generation. Bump to claude-opus-4-7 for richer
    # drafts at ~10x the cost.
    note_drafter_model: str = "claude-haiku-4-5"

    # Local Whisper transcription (faster-whisper / CTranslate2).
    # Default to `tiny` (~40 MB) — small enough to coexist with
    # tensorflow-cpu on a basic-xs (1 GB RAM) droplet. Bump to `base`
    # (~150 MB) or `small` (~250 MB) for better accuracy if your
    # instance has 2 GB+ RAM.
    whisper_model: str = "tiny"
    whisper_device: str = "cpu"           # "cpu" | "cuda" | "auto"
    whisper_compute_type: str = "int8"    # "int8" | "float16" | "float32"
    # Master switch — set to false to refuse audio transcription entirely.
    # The /transcribe endpoint returns a clean 503 with a clear message
    # so the frontend can hide the audio toggle. Useful when running on
    # a memory-constrained instance where Whisper risks OOM-killing the
    # whole backend.
    enable_transcription: bool = True
    # Hard cap on audio size accepted by the transcribe endpoint. 60 min
    # of WebM/Opus at 32 kbps ≈ 14 MB; we leave generous headroom.
    max_audio_bytes: int = 100 * 1024 * 1024  # 100 MB
    # Maximum session audio length (seconds) — refuse longer to bound
    # transcription cost. 90 min covers any realistic therapy session.
    max_audio_seconds: int = 90 * 60

    @field_validator("allowed_origins")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip()

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
