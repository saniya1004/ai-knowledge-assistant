"""
Chat Service — the primary business logic layer.
Wires together: Memory → RAG → LLM Router → Response assembly.

This is the single entry point for all chat functionality.
Routes and agents call this; they don't know about RAG or LLM directly.
"""
from __future__ import annotations

import time
import uuid

from app.core.config import settings
from app.core.logging import Timer, get_logger
from app.core.schemas import ChatResponse, LLMProvider, SourceChunk
from app.services.llm_router import get_llm_router
from app.services.memory import get_memory_service
from app.services.rag_pipeline import get_rag_pipeline

logger = get_logger(__name__)

RAG_SYSTEM_PROMPT = """\
You are a knowledgeable AI assistant. Answer questions accurately and concisely.

When context is provided, base your answer primarily on that context.
If the context doesn't contain enough information, say so and answer from general knowledge.
Always be helpful, clear, and precise.

If you reference specific information from the context, mention which source it came from.
"""


class ChatService:
    def __init__(self) -> None:
        self._router = get_llm_router()
        self._rag = get_rag_pipeline()
        self._memory = get_memory_service()

    async def chat(
        self,
        query: str,
        session_id: str,
        request_id: str,
        use_rag: bool = True,
        preferred_provider: LLMProvider | None = None,
    ) -> ChatResponse:
        start = time.perf_counter()

        # 1. Retrieve context (RAG)
        sources: list[SourceChunk] = []
        context_block = ""
        if use_rag:
            with Timer(logger, "rag_retrieval"):
                sources = await self._rag.retrieve(query)
                if sources:
                    context_block = self._rag.build_context(sources)

        # 2. Build messages with history + context
        history = self._memory.get_context(session_id, max_tokens=2000)
        user_content = query
        if context_block:
            user_content = (
                f"Context from knowledge base:\n\n{context_block}\n\n"
                f"---\n\nQuestion: {query}"
            )

        messages = history + [{"role": "user", "content": user_content}]

        # 3. LLM call
        with Timer(logger, "llm_complete"):
            llm_response = await self._router.complete(
                messages=messages,
                system=RAG_SYSTEM_PROMPT,
                preferred_provider=preferred_provider,
            )

        # 4. Persist turn to memory
        self._memory.add_turn(
            session_id=session_id,
            user_message=query,
            assistant_message=llm_response.content,
            metadata={
                "model": llm_response.model,
                "provider": llm_response.provider,
                "sources": len(sources),
            },
        )

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "Chat complete",
            session_id=session_id,
            request_id=request_id,
            provider=llm_response.provider,
            model=llm_response.model,
            sources=len(sources),
            latency_ms=round(latency_ms, 1),
        )

        return ChatResponse(
            answer=llm_response.content,
            session_id=session_id,
            request_id=request_id,
            llm_provider=LLMProvider(llm_response.provider),
            model_used=llm_response.model,
            latency_ms=round(latency_ms, 1),
            sources=sources,
        )


_chat_service: ChatService | None = None


def get_chat_service() -> ChatService:
    global _chat_service
    if _chat_service is None:
        _chat_service = ChatService()
    return _chat_service
