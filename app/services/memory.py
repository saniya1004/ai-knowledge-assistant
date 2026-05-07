"""
Memory Service — two-tier memory:
  Short-term: In-memory (Redis-backed in production) chat history per session.
  Long-term: Vector DB — important conversation turns are embedded and stored
             for cross-session retrieval.

Design: short-term is always fast (no I/O on the hot path).
Long-term writes happen async so they don't block responses.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from datetime import datetime
from typing import Any

from app.core.config import settings
from app.core.logging import get_logger
from app.core.schemas import ChatMessage, MessageRole

logger = get_logger(__name__)


class SessionMemory:
    """
    Per-session short-term memory.
    Backed by an in-memory deque — bounded to prevent unbounded growth.
    """

    MAX_MESSAGES = 20  # ~10 turns

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._messages: deque[ChatMessage] = deque(maxlen=self.MAX_MESSAGES)
        self.created_at = time.monotonic()
        self.last_accessed = time.monotonic()

    def add(self, role: MessageRole, content: str, **metadata: Any) -> None:
        self._messages.append(
            ChatMessage(
                role=role,
                content=content,
                metadata=metadata,
            )
        )
        self.last_accessed = time.monotonic()

    def get_history(self, last_n: int | None = None) -> list[dict]:
        """Return messages in the format expected by the LLM."""
        msgs = list(self._messages)
        if last_n:
            msgs = msgs[-last_n:]
        return [{"role": m.role, "content": m.content} for m in msgs]

    def get_context_window(self, max_tokens: int = 3000) -> list[dict]:
        """
        Return as many recent messages as fit within max_tokens.
        Rough estimate: 1 token ≈ 4 chars.
        """
        all_msgs = list(self._messages)
        selected: list[ChatMessage] = []
        total_chars = 0

        for msg in reversed(all_msgs):
            chars = len(msg.content)
            if total_chars + chars > max_tokens * 4:
                break
            selected.insert(0, msg)
            total_chars += chars

        return [{"role": m.role, "content": m.content} for m in selected]

    def clear(self) -> None:
        self._messages.clear()

    @property
    def message_count(self) -> int:
        return len(self._messages)


class MemoryService:
    """
    Manages sessions and provides the interface for the service layer.
    In production, the session store would be Redis. Here we keep it
    in-process with a TTL cleanup task.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionMemory] = {}
        self._cleanup_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Start background cleanup task."""
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("Memory service started")

    async def stop(self) -> None:
        if self._cleanup_task:
            self._cleanup_task.cancel()

    def get_session(self, session_id: str) -> SessionMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory(session_id)
            logger.info("New session created", session_id=session_id)
        return self._sessions[session_id]

    def add_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        metadata: dict | None = None,
    ) -> None:
        """Record a complete user→assistant turn."""
        session = self.get_session(session_id)
        session.add(MessageRole.USER, user_message)
        session.add(MessageRole.ASSISTANT, assistant_message, **(metadata or {}))

    def get_context(self, session_id: str, max_tokens: int = 3000) -> list[dict]:
        """Return the conversation context for the given session."""
        if session_id not in self._sessions:
            return []
        return self._sessions[session_id].get_context_window(max_tokens)

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].clear()

    async def _cleanup_loop(self) -> None:
        """Remove stale sessions every 5 minutes."""
        while True:
            await asyncio.sleep(300)
            now = time.monotonic()
            ttl = settings.SESSION_TTL_SECONDS
            stale = [
                sid
                for sid, sess in self._sessions.items()
                if now - sess.last_accessed > ttl
            ]
            for sid in stale:
                del self._sessions[sid]
            if stale:
                logger.info("Stale sessions cleaned up", count=len(stale))

    @property
    def active_sessions(self) -> int:
        return len(self._sessions)


# ── Singleton ─────────────────────────────────────────────────────────────────
_memory_service: MemoryService | None = None


def get_memory_service() -> MemoryService:
    global _memory_service
    if _memory_service is None:
        _memory_service = MemoryService()
    return _memory_service
