"""
Domain-specific exceptions.
Keeps error semantics explicit — no bare Exception raises anywhere in the codebase.
"""
from __future__ import annotations

from typing import Any


class AppBaseError(Exception):
    """Root exception — all custom errors inherit from this."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, **context: Any) -> None:
        super().__init__(message)
        self.message = message
        self.context = context

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.error_code,
            "message": self.message,
            **self.context,
        }


# ── LLM Errors ────────────────────────────────────────────────────────────────

class LLMError(AppBaseError):
    status_code = 502
    error_code = "LLM_ERROR"


class LLMTimeoutError(LLMError):
    error_code = "LLM_TIMEOUT"


class LLMRateLimitError(LLMError):
    status_code = 429
    error_code = "LLM_RATE_LIMIT"


class LLMAllProvidersFailedError(LLMError):
    error_code = "LLM_ALL_PROVIDERS_FAILED"


class CircuitOpenError(LLMError):
    error_code = "CIRCUIT_BREAKER_OPEN"


# ── RAG / Document Errors ─────────────────────────────────────────────────────

class DocumentError(AppBaseError):
    status_code = 400
    error_code = "DOCUMENT_ERROR"


class DocumentNotFoundError(DocumentError):
    status_code = 404
    error_code = "DOCUMENT_NOT_FOUND"


class DocumentParseError(DocumentError):
    error_code = "DOCUMENT_PARSE_ERROR"


class UnsupportedFileTypeError(DocumentError):
    error_code = "UNSUPPORTED_FILE_TYPE"


class EmbeddingError(AppBaseError):
    status_code = 500
    error_code = "EMBEDDING_ERROR"


# ── Agent Errors ──────────────────────────────────────────────────────────────

class AgentError(AppBaseError):
    status_code = 500
    error_code = "AGENT_ERROR"


class AgentMaxIterationsError(AgentError):
    error_code = "AGENT_MAX_ITERATIONS"


class ToolExecutionError(AgentError):
    error_code = "TOOL_EXECUTION_ERROR"


class ToolNotFoundError(AgentError):
    status_code = 404
    error_code = "TOOL_NOT_FOUND"


# ── Auth / Validation ─────────────────────────────────────────────────────────

class AuthenticationError(AppBaseError):
    status_code = 401
    error_code = "AUTHENTICATION_FAILED"


class AuthorizationError(AppBaseError):
    status_code = 403
    error_code = "AUTHORIZATION_FAILED"


class ValidationError(AppBaseError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


# ── Infrastructure ────────────────────────────────────────────────────────────

class DatabaseError(AppBaseError):
    status_code = 503
    error_code = "DATABASE_ERROR"


class VectorStoreError(AppBaseError):
    status_code = 503
    error_code = "VECTOR_STORE_ERROR"


class CacheError(AppBaseError):
    """Non-fatal — callers should handle gracefully."""
    status_code = 503
    error_code = "CACHE_ERROR"
