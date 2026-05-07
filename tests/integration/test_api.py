"""
Integration tests — spins up the FastAPI test client and exercises routes.
LLM and embedding calls are mocked to keep tests fast and CI-safe.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def mock_llm_response():
    from app.services.llm_router import LLMProvider, LLMResponse
    return LLMResponse(
        content="This is a test answer.",
        provider=LLMProvider.CLAUDE,
        model="claude-sonnet-4-20250514",
        prompt_tokens=50,
        completion_tokens=20,
        latency_ms=250.0,
    )


@pytest.fixture
def client(mock_llm_response):
    """Test client with LLM and embedding mocked."""
    import numpy as np

    with (
        patch("app.services.llm_router.ClaudeProvider.complete", AsyncMock(return_value=mock_llm_response)),
        patch("app.services.rag_pipeline.EmbeddingService.embed_query", AsyncMock(return_value=np.zeros(384))),
        patch("app.services.rag_pipeline.EmbeddingService.embed_texts", AsyncMock(return_value=[np.zeros(384)])),
        patch("app.services.rag_pipeline.FAISSVectorStore.search", AsyncMock(return_value=[])),
        patch("app.services.rag_pipeline.FAISSVectorStore.add_chunks", AsyncMock()),
    ):
        from app.main import create_app
        app = create_app()
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


class TestHealthEndpoints:
    def test_liveness(self, client):
        r = client.get("/api/v1/health/live")
        assert r.status_code == 200
        assert r.json()["status"] == "alive"

    def test_health_check_returns_status(self, client):
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data
        assert "components" in data
        assert "version" in data


class TestChatEndpoints:
    def test_basic_chat(self, client):
        r = client.post(
            "/api/v1/chat",
            json={
                "query": "What is machine learning?",
                "session_id": "test-session-1",
                "use_rag": False,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data
        assert data["answer"] == "This is a test answer."
        assert "session_id" in data
        assert "latency_ms" in data

    def test_chat_with_rag(self, client):
        r = client.post(
            "/api/v1/chat",
            json={
                "query": "Explain neural networks",
                "session_id": "test-session-2",
                "use_rag": True,
            },
        )
        assert r.status_code == 200
        assert r.json()["answer"] == "This is a test answer."

    def test_chat_returns_request_id_header(self, client):
        r = client.post(
            "/api/v1/chat",
            json={"query": "Hello", "session_id": "session-hdr"},
        )
        assert r.status_code == 200
        assert "x-request-id" in r.headers
        assert "x-response-time" in r.headers

    def test_chat_validates_empty_query(self, client):
        r = client.post(
            "/api/v1/chat",
            json={"query": "", "session_id": "session-val"},
        )
        assert r.status_code == 422

    def test_multi_turn_uses_same_session(self, client):
        session_id = "multi-turn-session"
        r1 = client.post("/api/v1/chat", json={"query": "Turn 1", "session_id": session_id})
        r2 = client.post("/api/v1/chat", json={"query": "Turn 2", "session_id": session_id})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json()["session_id"] == r2.json()["session_id"]


class TestDocumentEndpoints:
    def test_upload_txt_document(self, client, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("This is a test document with some content about AI and machine learning.")

        with open(txt_file, "rb") as f:
            r = client.post(
                "/api/v1/documents",
                files={"file": ("test.txt", f, "text/plain")},
                data={"source_name": "Test Document"},
            )

        assert r.status_code == 201
        data = r.json()
        assert "document_id" in data
        assert data["status"] == "ready"

    def test_upload_unsupported_type_rejected(self, client, tmp_path):
        bad_file = tmp_path / "script.exe"
        bad_file.write_bytes(b"MZ\x00\x00")

        with open(bad_file, "rb") as f:
            r = client.post(
                "/api/v1/documents",
                files={"file": ("script.exe", f, "application/octet-stream")},
            )

        assert r.status_code == 415
