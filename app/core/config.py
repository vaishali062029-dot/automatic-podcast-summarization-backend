"""Application configuration loaded from environment variables (and an optional .env file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE_DEV_SECRET = "dev-insecure-secret-change-me-in-production"

ALLOWED_AUDIO_EXTENSIONS = (
    "mp3", "wav", "m4a", "aac", "ogg", "oga", "opus", "flac", "webm", "mp4", "mpga", "mpeg",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- General -----------------------------------------------------------------------
    environment: Literal["development", "production", "test"] = "development"
    app_name: str = "Podcast Summarizer API"
    app_version: str = "1.0.0"
    log_level: str = "INFO"

    # --- Database ----------------------------------------------------------------------
    database_url: str = "sqlite:///./data/app.db"

    # --- Auth --------------------------------------------------------------------------
    jwt_secret: str = INSECURE_DEV_SECRET
    jwt_expire_minutes: int = 60 * 24
    auth_rate_limit_per_minute: int = 10

    # --- HTTP --------------------------------------------------------------------------
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    public_base_url: str = "http://localhost:8000"

    # --- Storage -----------------------------------------------------------------------
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_dir: str = "./data/storage"
    s3_endpoint_url: str | None = None
    s3_bucket: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_region: str = "auto"
    media_url_ttl_seconds: int = 3600

    # --- Uploads / audio limits ---------------------------------------------------------
    max_upload_mb: int = 200
    max_duration_minutes: int = 240
    download_timeout_seconds: float = 300.0

    # --- Transcription -----------------------------------------------------------------
    transcription_provider: Literal["deepgram", "groq"] = "deepgram"
    deepgram_api_key: str | None = None
    deepgram_model: str = "nova-3"
    deepgram_language: str | None = None  # e.g. "en"; empty = automatic language detection
    deepgram_base_url: str = "https://api.deepgram.com"
    groq_api_key: str | None = None
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_chunk_seconds: int = 600

    # --- Summarization (LLM) -----------------------------------------------------------
    llm_provider: Literal["gemini", "openai_compatible"] = "gemini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: str = "gemini-3.1-flash-lite,gemini-2.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 8192
    summary_single_pass_max_tokens: int = 100_000
    summary_chunk_tokens: int = 24_000

    # --- Background processing ----------------------------------------------------------
    run_worker_in_process: bool = True
    worker_concurrency: int = Field(default=1, ge=1, le=8)
    worker_poll_seconds: float = 2.0
    job_heartbeat_seconds: float = 15.0
    job_stale_seconds: int = 90  # > several heartbeat intervals; heartbeats continue during long provider calls
    job_max_attempts: int = 3
    provider_max_retries: int = 4
    provider_max_inline_wait_seconds: float = 90.0
    http_timeout_seconds: float = 600.0

    @field_validator("database_url")
    @classmethod
    def _normalize_db_url(cls, value: str) -> str:
        # Render/Neon/Heroku style URLs -> SQLAlchemy psycopg3 driver.
        if value.startswith("postgres://"):
            value = "postgresql://" + value[len("postgres://"):]
        if value.startswith("postgresql://"):
            value = "postgresql+psycopg://" + value[len("postgresql://"):]
        return value

    @model_validator(mode="after")
    def _check_production(self) -> "Settings":
        if self.environment == "production":
            if self.jwt_secret == INSECURE_DEV_SECRET or len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must be set to a random value of at least 32 characters in production")
            if self.storage_backend == "s3" and not all(
                [self.s3_endpoint_url, self.s3_bucket, self.s3_access_key_id, self.s3_secret_access_key]
            ):
                raise ValueError("S3_* settings are required when STORAGE_BACKEND=s3")
        return self

    # --- Derived helpers ------------------------------------------------------------------
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def gemini_models(self) -> list[str]:
        fallbacks = [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        return [self.gemini_model, *[m for m in fallbacks if m != self.gemini_model]]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def transcription_configured(self) -> bool:
        if self.transcription_provider == "deepgram":
            return bool(self.deepgram_api_key)
        return bool(self.groq_api_key)

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "gemini":
            return bool(self.gemini_api_key)
        return bool(self.openai_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
