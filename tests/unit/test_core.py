"""
Unit tests — LLM Router, Circuit Breaker, RAG chunking.
Uses mocking so tests run without API keys or GPU.
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest


# ── Circuit Breaker ────────────────────────────────────────────────────────────

class TestCircuitBreaker:
    def _make_cb(self, threshold=3, timeout=60):
        from app.services.llm_router import CircuitBreaker, CircuitState
        return CircuitBreaker(name="test", threshold=threshold, timeout=timeout)

    def test_starts_closed(self):
        from app.services.llm_router import CircuitState
        cb = self._make_cb()
        assert cb.state == CircuitState.CLOSED
        assert cb.is_available()

    def test_opens_after_threshold_failures(self):
        from app.services.llm_router import CircuitState
        cb = self._make_cb(threshold=3)
        for _ in range(3):
            cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert not cb.is_available()

    def test_success_resets_failure_count(self):
        from app.services.llm_router import CircuitState
        cb = self._make_cb(threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        cb.record_failure()  # Only 1 failure after reset
        assert cb.state == CircuitState.CLOSED

    def test_transitions_to_half_open_after_timeout(self):
        from app.services.llm_router import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test", threshold=1, timeout=0)  # Instant timeout
        cb.record_failure()
        assert cb.state == CircuitState.OPEN
        # Force last_failure_time to be old
        cb._last_failure_time = time.monotonic() - 1
        assert cb.state == CircuitState.HALF_OPEN

    def test_half_open_to_closed_on_success(self):
        from app.services.llm_router import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test", threshold=1, timeout=0)
        cb.record_failure()
        cb._last_failure_time = time.monotonic() - 1  # Expire timeout
        assert cb.state == CircuitState.HALF_OPEN
        cb.record_success()
        assert cb.state == CircuitState.CLOSED


# ── Smart Chunker ──────────────────────────────────────────────────────────────

class TestSmartChunker:
    def _make_chunker(self, chunk_size=50, chunk_overlap=10):
        from app.services.rag_pipeline import SmartChunker
        return SmartChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def _make_doc(self, content: str):
        from app.services.rag_pipeline import ParsedDocument
        return ParsedDocument(
            document_id="test-doc-id",
            source_name="test.txt",
            content=content,
        )

    def test_single_sentence_fits_in_one_chunk(self):
        chunker = self._make_chunker(chunk_size=100)
        doc = self._make_doc("This is a short sentence.")
        chunks = chunker.chunk(doc)
        assert len(chunks) == 1
        assert "short sentence" in chunks[0].content

    def test_long_text_produces_multiple_chunks(self):
        # 200 words across multiple sentences
        text = ". ".join(["Word " * 20] * 10)
        chunker = self._make_chunker(chunk_size=50)
        doc = self._make_doc(text)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1

    def test_chunk_ids_are_unique(self):
        text = ". ".join([f"This is sentence number {i}" for i in range(50)])
        chunker = self._make_chunker(chunk_size=30)
        doc = self._make_doc(text)
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_document_id_propagated(self):
        chunker = self._make_chunker()
        doc = self._make_doc("Some content. Another sentence.")
        chunks = chunker.chunk(doc)
        for chunk in chunks:
            assert chunk.document_id == doc.document_id

    def test_empty_content_returns_no_chunks(self):
        chunker = self._make_chunker()
        doc = self._make_doc("")
        chunks = chunker.chunk(doc)
        assert chunks == []

    def test_chunk_index_is_sequential(self):
        text = ". ".join([f"Sentence {i} has some words in it" for i in range(30)])
        chunker = self._make_chunker(chunk_size=20)
        doc = self._make_doc(text)
        chunks = chunker.chunk(doc)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))


# ── RAG Context Builder ───────────────────────────────────────────────────────

class TestRAGContextBuilder:
    def _make_pipeline(self):
        from app.services.rag_pipeline import RAGPipeline
        with patch("app.services.rag_pipeline.FAISSVectorStore"):
            return RAGPipeline()

    def _make_chunk(self, content: str, score: float = 0.9, name: str = "doc.pdf"):
        from app.core.schemas import SourceChunk
        return SourceChunk(
            chunk_id="test-chunk",
            document_id="test-doc",
            document_name=name,
            content=content,
            score=score,
        )

    def test_context_assembles_multiple_chunks(self):
        pipeline = self._make_pipeline()
        chunks = [
            self._make_chunk("Content A", name="doc1.pdf"),
            self._make_chunk("Content B", name="doc2.pdf"),
        ]
        context = pipeline.build_context(chunks)
        assert "Content A" in context
        assert "Content B" in context
        assert "doc1.pdf" in context

    def test_context_respects_max_length(self):
        pipeline = self._make_pipeline()
        # Very long chunk
        chunks = [self._make_chunk("Word " * 5000)]
        context = pipeline.build_context(chunks, max_length=100)
        assert len(context) <= 200  # Some overhead for header

    def test_empty_chunks_returns_empty_string(self):
        pipeline = self._make_pipeline()
        assert pipeline.build_context([]) == ""


# ── LLM Router Integration ─────────────────────────────────────────────────────

class TestLLMRouterIntegration:
    """Tests that the router falls back correctly without real LLM calls."""

    @pytest.mark.asyncio
    async def test_falls_back_to_ollama_when_claude_fails(self):
        from app.services.llm_router import LLMProvider, LLMResponse, LLMRouter

        router = LLMRouter()

        # Mock Claude to always fail
        claude_mock = AsyncMock(side_effect=Exception("Claude unavailable"))
        # Mock Ollama to succeed
        ollama_response = LLMResponse(
            content="Fallback answer",
            provider=LLMProvider.OLLAMA,
            model="llama3.2",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=100.0,
        )
        ollama_mock = AsyncMock(return_value=ollama_response)

        router._providers[LLMProvider.CLAUDE].complete = claude_mock
        router._providers[LLMProvider.OLLAMA].complete = ollama_mock

        result = await router.complete(messages=[{"role": "user", "content": "test"}])

        assert result.provider == LLMProvider.OLLAMA
        assert result.content == "Fallback answer"

    @pytest.mark.asyncio
    async def test_raises_when_all_providers_fail(self):
        from app.core.exceptions import LLMAllProvidersFailedError
        from app.services.llm_router import LLMProvider, LLMRouter

        router = LLMRouter()

        fail_mock = AsyncMock(side_effect=Exception("All down"))
        router._providers[LLMProvider.CLAUDE].complete = fail_mock
        router._providers[LLMProvider.OLLAMA].complete = fail_mock

        with pytest.raises(LLMAllProvidersFailedError):
            await router.complete(messages=[{"role": "user", "content": "test"}])

    @pytest.mark.asyncio
    async def test_circuit_breaker_skips_open_provider(self):
        from app.services.llm_router import LLMProvider, LLMResponse, LLMRouter

        router = LLMRouter()

        # Force Claude circuit open
        for _ in range(10):
            router._circuit_breakers[LLMProvider.CLAUDE].record_failure()

        ollama_response = LLMResponse(
            content="Ollama direct",
            provider=LLMProvider.OLLAMA,
            model="llama3.2",
            prompt_tokens=5,
            completion_tokens=5,
            latency_ms=50.0,
        )
        router._providers[LLMProvider.OLLAMA].complete = AsyncMock(return_value=ollama_response)

        result = await router.complete(messages=[{"role": "user", "content": "test"}])
        assert result.provider == LLMProvider.OLLAMA


# ── Memory Service ─────────────────────────────────────────────────────────────

class TestMemoryService:
    def test_new_session_created_on_first_access(self):
        from app.services.memory import MemoryService
        svc = MemoryService()
        session = svc.get_session("session-abc")
        assert session.session_id == "session-abc"
        assert session.message_count == 0

    def test_add_turn_stores_both_messages(self):
        from app.services.memory import MemoryService
        svc = MemoryService()
        svc.add_turn("s1", "Hello", "Hi there!")
        context = svc.get_context("s1")
        assert len(context) == 2
        assert context[0]["content"] == "Hello"
        assert context[1]["content"] == "Hi there!"

    def test_context_respects_max_tokens(self):
        from app.services.memory import MemoryService
        svc = MemoryService()
        # Add many long turns
        for i in range(10):
            svc.add_turn("s2", "x" * 500, "y" * 500)
        context = svc.get_context("s2", max_tokens=100)
        # Should only return recent messages
        total_chars = sum(len(m["content"]) for m in context)
        assert total_chars <= 100 * 4 + 500  # Some tolerance

    def test_clear_session_removes_messages(self):
        from app.services.memory import MemoryService
        svc = MemoryService()
        svc.add_turn("s3", "Q", "A")
        svc.clear_session("s3")
        assert svc.get_context("s3") == []
