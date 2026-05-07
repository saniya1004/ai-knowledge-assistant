# 🧠 AI Knowledge Assistant

> A production-grade, agent-based AI platform with Advanced RAG, multi-step tool reasoning, LLM routing with automatic fallback, and full DevOps infrastructure.

[![CI/CD](https://github.com/YOUR_USERNAME/ai-knowledge-assistant/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/YOUR_USERNAME/ai-knowledge-assistant/actions)
[![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Problem Statement

Enterprise teams accumulate knowledge in PDFs, documents, and internal wikis that are hard to query. Generic LLM chatbots lack grounding in company-specific data and hallucinate when knowledge is absent.

This platform solves that by combining:
- **Advanced RAG** to ground answers in real documents
- **Agent reasoning** to decompose complex queries into multi-step tool calls
- **LLM routing** so the system degrades gracefully when the primary API is unavailable
- **Production DevOps** so it can actually be shipped, not just demoed

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Client (REST / SDK)                   │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│          FastAPI Gateway (async, middleware stack)        │
│     Auth · Rate Limiting · Request Tracing · Metrics     │
└──────┬───────────────────────────────────────────┬───────┘
       │                                           │
┌──────▼──────────────────────────────────────────▼───────┐
│              Agent Orchestration Layer                    │
│    Planner Agent → Tool Executor → Result Synthesizer    │
└──────┬─────────────────┬─────────────────┬──────────────┘
       │                 │                 │
┌──────▼──────┐  ┌───────▼───────┐  ┌─────▼─────────────┐
│ RAG Pipeline│  │ Memory Service│  │   LLM Router       │
│             │  │               │  │                    │
│ ingest ──► │  │ Short-term:   │  │ Primary: Claude    │
│ chunk  ──► │  │ chat history  │  │    │               │
│ embed  ──► │  │               │  │    ▼ on failure    │
│ retrieve   │  │ Long-term:    │  │ Fallback: Ollama   │
│ rerank     │  │ vector store  │  │ Retry + circuit    │
└──────┬──────┘  └───────┬───────┘  └─────┬─────────────┘
       │                 │                 │
┌──────▼─────────────────▼─────────────────▼─────────────┐
│                    Infrastructure                        │
│  FAISS/ChromaDB · PostgreSQL · Redis · S3/Local Store   │
└─────────────────────────────────────────────────────────┘
```

### Layer Breakdown

| Layer | Technology | Responsibility |
|-------|-----------|----------------|
| **API Gateway** | FastAPI (async) | Routing, auth, request tracing, middleware |
| **Agent** | ReAct pattern | Multi-step reasoning, tool selection & execution |
| **RAG Pipeline** | FAISS + sentence-transformers | Document ingest, chunking, embedding, retrieval, reranking |
| **LLM Router** | Anthropic SDK + httpx | Provider selection, retries, circuit breaker, fallback |
| **Memory** | In-process + Redis | Short-term chat context, session management |
| **DevOps** | Docker, K8s, GHA | Containerization, orchestration, CI/CD |

---

## Features

### Advanced RAG Pipeline
- **Smart chunking** — sentence-boundary-aware, configurable size + overlap
- **Batched embedding** — sentence-transformers (all-MiniLM-L6-v2), normalized for cosine similarity
- **FAISS vector store** — CPU-friendly ANN search, persistent index
- **Cross-encoder re-ranking** — improves precision beyond bi-encoder retrieval alone
- **Context assembly** — assembles top-K chunks into structured prompt context with truncation

### LLM Router (Critical Component)
- **Primary provider**: Anthropic Claude (claude-sonnet-4-20250514)
- **Fallback provider**: Ollama (local LLM — llama3.2 default)
- **Exponential backoff** retries per provider (configurable)
- **Circuit breaker** — opens after N failures, auto-recovers after timeout
- **Per-provider logging** — every call logged with provider, model, latency, token counts
- **Config-driven** — swap providers via environment variables, zero code change

### Agent System (ReAct Pattern)
- **Planner + executor** architecture
- **Built-in tools**: knowledge retrieval, file reader, text summarizer, calculator
- **Structured JSON output** from LLM — reliable tool call parsing
- **Hard iteration cap** — prevents runaway loops
- **Full step logging** — every reasoning + tool call step recorded for observability

### Observability
- **Structured JSON logging** (structlog) with request ID propagation via contextvars
- **Request tracing** — X-Request-ID header on every response
- **Latency tracking** — per-component timing (embed, retrieve, rerank, LLM)
- **Health endpoints** — `/health/live`, `/health/ready`, `/health` (deep probe)
- **Circuit breaker state** — visible in health check

---

## Project Structure

```
ai-knowledge-assistant/
├── app/
│   ├── api/v1/              # Route handlers
│   │   ├── chat.py          # Chat + agent endpoints
│   │   ├── documents.py     # Document ingest/delete
│   │   ├── health.py        # Health probes
│   │   └── deps.py          # FastAPI dependency injection
│   ├── services/
│   │   ├── llm_router.py    # LLM routing + circuit breaker
│   │   ├── rag_pipeline.py  # Full RAG implementation
│   │   ├── chat_service.py  # Business logic orchestrator
│   │   └── memory.py        # Session memory management
│   ├── agents/
│   │   ├── executor.py      # ReAct agent loop
│   │   └── tools.py         # Tool implementations + registry
│   ├── core/
│   │   ├── config.py        # Pydantic settings
│   │   ├── schemas.py       # Shared Pydantic models
│   │   ├── exceptions.py    # Domain exceptions
│   │   └── logging.py       # Structured logging setup
│   └── main.py              # App factory + middleware
├── tests/
│   ├── unit/                # Fast tests, no external deps
│   └── integration/         # API-level tests (mocked LLM)
├── k8s/
│   ├── deployment.yaml      # K8s Deployment with probes + HPA
│   └── resources.yaml       # Namespace, Service, ConfigMap, Secret, PVC, Ingress
├── .github/workflows/
│   └── ci-cd.yml            # Lint → Test → Build → Push → Deploy
├── Dockerfile               # Multi-stage build
├── docker-compose.yml       # Full local stack (app + postgres + redis + ollama)
├── pyproject.toml           # Ruff, mypy, pytest config
└── .env.example             # Environment variable template
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Docker + Docker Compose
- An Anthropic API key (get one at https://console.anthropic.com)
- (Optional) Ollama for local LLM fallback: https://ollama.ai

### 1. Clone and configure

```bash
git clone https://github.com/YOUR_USERNAME/ai-knowledge-assistant.git
cd ai-knowledge-assistant

cp .env.example .env
# Edit .env — at minimum, set ANTHROPIC_API_KEY
```

### 2. Local development (no Docker)

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create data directories
mkdir -p data/uploads data/vector_store

# Run the server
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the interactive Swagger UI.

### 3. Docker Compose (full stack)

```bash
# Build and start all services
docker-compose up --build

# With monitoring (Prometheus + Grafana)
docker-compose --profile monitoring up --build
```

Services:
| Service | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Ollama | http://localhost:11434 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### 4. Run tests

```bash
# Unit tests only (fast, no external deps)
pytest tests/unit/ -v

# All tests with coverage
pytest --cov=app --cov-report=term-missing -v

# Integration tests
pytest tests/integration/ -v
```

---

## API Reference

### Chat

```bash
# Simple RAG-augmented chat
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the refund policy?",
    "session_id": "user-session-123",
    "use_rag": true
  }'

# Agentic mode (multi-step tool use)
curl -X POST http://localhost:8000/api/v1/chat/agent \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Find information about Q3 revenue and summarize it",
    "session_id": "user-session-123"
  }'
```

### Documents

```bash
# Upload a document
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@report.pdf" \
  -F "source_name=Q3 Report"

# Delete a document
curl -X DELETE http://localhost:8000/api/v1/documents/{document_id}
```

### Health

```bash
curl http://localhost:8000/api/v1/health
```

---

## Kubernetes Deployment

```bash
# Create namespace and resources
kubectl apply -f k8s/resources.yaml

# Create secrets (replace with real values)
kubectl create secret generic ai-ka-secrets \
  --from-literal=anthropic-api-key=sk-ant-... \
  --from-literal=database-url=postgresql+asyncpg://... \
  --from-literal=redis-url=redis://... \
  -n ai-ka

# Deploy the application
kubectl apply -f k8s/deployment.yaml

# Check status
kubectl get pods -n ai-ka
kubectl rollout status deployment/ai-knowledge-assistant -n ai-ka
```

---

## Configuration Reference

See `.env.example` for the full list. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Required. Your Claude API key |
| `LLM_FALLBACK_ENABLED` | `true` | Enable Ollama fallback |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `CHUNK_SIZE` | `512` | Token budget per chunk |
| `TOP_K_RETRIEVAL` | `6` | Candidates before re-ranking |
| `TOP_K_RERANK` | `3` | Final chunks after re-ranking |
| `LLM_CIRCUIT_BREAKER_THRESHOLD` | `5` | Failures before circuit opens |
| `VECTOR_STORE_TYPE` | `faiss` | `faiss` or `chroma` |

---

## Design Decisions

**Why FAISS over ChromaDB?** FAISS needs no external service, has lower latency for <1M vectors, and runs on CPU. ChromaDB is included as an alternative (via compose profile) for teams wanting a managed vector DB with a REST API.

**Why ReAct over function calling?** ReAct works across all LLM providers including Ollama. Function calling is provider-specific. The structured JSON output format provides the same reliability with broader provider support.

**Why sentence-transformers locally?** No per-token embedding cost, no API latency, no data leaving the instance. For production scale, swap `EmbeddingService` with OpenAI/Cohere embeddings by implementing the same interface.

**Why circuit breaker per provider?** A flaky Claude shouldn't block Ollama calls. Per-provider isolation means a partial outage at Anthropic doesn't take down local inference.

---

## License

MIT License — see [LICENSE](LICENSE).
