"""
Core configuration using Pydantic Settings.
All values are environment-driven — no hardcoded secrets.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────
    APP_NAME: str = "AI Knowledge Assistant"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # ── API ──────────────────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"
    ALLOWED_HOSTS: list[str] = ["*"]
    API_KEY_HEADER: str = "X-API-Key"
    API_KEYS: str = ""  # Comma-separated in env, e.g. "key1,key2"

    # ── LLM — Primary (Claude) ────────────────────────────────────────────
    ANTHROPIC_API_KEY: str = ""
    CLAUDE_MODEL: str = "claude-sonnet-4-20250514"
    CLAUDE_MAX_TOKENS: int = 4096
    CLAUDE_TEMPERATURE: float = 0.1
    CLAUDE_TIMEOUT_SECONDS: int = 30
    CLAUDE_MAX_RETRIES: int = 3

    # ── LLM — Fallback (Ollama) ───────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"
    OLLAMA_TIMEOUT_SECONDS: int = 60
    OLLAMA_MAX_RETRIES: int = 2

    # ── LLM Router ───────────────────────────────────────────────────────
    LLM_PRIMARY_PROVIDER: Literal["claude", "ollama"] = "claude"
    LLM_FALLBACK_ENABLED: bool = True
    LLM_CIRCUIT_BREAKER_THRESHOLD: int = 5   # failures before opening circuit
    LLM_CIRCUIT_BREAKER_TIMEOUT: int = 60    # seconds before half-open retry

    # ── Embeddings ────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    EMBEDDING_BATCH_SIZE: int = 32

    # ── Vector Store ──────────────────────────────────────────────────────
    VECTOR_STORE_TYPE: Literal["faiss", "chroma"] = "faiss"
    VECTOR_STORE_PATH: str = "./data/vector_store"
    CHROMA_HOST: str = "localhost"
    CHROMA_PORT: int = 8000

    # ── RAG Pipeline ─────────────────────────────────────────────────────
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    TOP_K_RETRIEVAL: int = 6
    TOP_K_RERANK: int = 3
    MIN_RELEVANCE_SCORE: float = 0.3
    MAX_CONTEXT_LENGTH: int = 8000

    # ── Database ──────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/knowledge_db"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20

    # ── Redis (cache + session) ────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    SESSION_TTL_SECONDS: int = 3600
    CACHE_TTL_SECONDS: int = 300

    # ── Storage ───────────────────────────────────────────────────────────
    UPLOAD_DIR: str = "./data/uploads"
    MAX_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: str = "pdf,txt,md,docx"

    # ── Observability ─────────────────────────────────────────────────────
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    SENTRY_DSN: str = ""
    TRACE_SAMPLE_RATE: float = 1.0


    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def api_keys_list(self) -> list[str]:
        return [k.strip() for k in self.API_KEYS.split(",") if k.strip()]

    @property
    def allowed_extensions_list(self) -> list[str]:
        return [e.strip().lower() for e in self.ALLOWED_EXTENSIONS.split(",") if e.strip()]
    
    @property
    def upload_path(self) -> str:
        os.makedirs(self.UPLOAD_DIR, exist_ok=True)
        return self.UPLOAD_DIR

    @property
    def vector_store_path(self) -> str:
        os.makedirs(self.VECTOR_STORE_PATH, exist_ok=True)
        return self.VECTOR_STORE_PATH


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton — call this everywhere."""
    return Settings()


settings = get_settings()
