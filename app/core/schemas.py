"""
Shared Pydantic schemas used across API routes and service layer.
Strict validation everywhere — no untyped dicts crossing layer boundaries.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ── Enums ─────────────────────────────────────────────────────────────────────

class LLMProvider(str, Enum):
    CLAUDE = "claude"
    OLLAMA = "ollama"


class DocumentStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


# ── Base ──────────────────────────────────────────────────────────────────────

class AppModel(BaseModel):
    model_config = ConfigDict(
        from_attributes=True,
        populate_by_name=True,
        use_enum_values=True,
    )


# ── Chat / Completion ─────────────────────────────────────────────────────────

class ChatMessage(AppModel):
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(AppModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    use_rag: bool = True
    use_agent: bool = False
    stream: bool = False
    llm_provider: LLMProvider | None = None  # None = use router default
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()


class ChatResponse(AppModel):
    answer: str
    session_id: str
    request_id: str
    llm_provider: LLMProvider
    model_used: str
    latency_ms: float
    sources: list[SourceChunk] = Field(default_factory=list)
    agent_steps: list[AgentStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── RAG / Documents ───────────────────────────────────────────────────────────

class SourceChunk(AppModel):
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    score: float
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIngestRequest(AppModel):
    source_name: str = Field(..., min_length=1, max_length=255)
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    chunk_size: int | None = None   # Override global default
    chunk_overlap: int | None = None


class DocumentResponse(AppModel):
    document_id: str
    source_name: str
    status: DocumentStatus
    chunk_count: int
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentListResponse(AppModel):
    documents: list[DocumentResponse]
    total: int
    page: int
    page_size: int


# ── Agent ─────────────────────────────────────────────────────────────────────

class AgentStep(AppModel):
    step_number: int
    tool_name: str
    tool_input: dict[str, Any]
    tool_output: str
    reasoning: str
    latency_ms: float


class AgentRequest(AppModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    max_iterations: int = Field(default=5, ge=1, le=15)
    available_tools: list[str] | None = None  # None = all tools enabled


class AgentResponse(AppModel):
    answer: str
    session_id: str
    request_id: str
    steps: list[AgentStep]
    total_iterations: int
    llm_provider: LLMProvider
    model_used: str
    latency_ms: float


# ── Health / Metrics ──────────────────────────────────────────────────────────

class HealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class ComponentHealth(AppModel):
    name: str
    status: HealthStatus
    latency_ms: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(AppModel):
    status: HealthStatus
    version: str
    environment: str
    components: list[ComponentHealth]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Error responses ───────────────────────────────────────────────────────────

class ErrorResponse(AppModel):
    error: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
