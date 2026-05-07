# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System deps for building Python packages (faiss, sentence-transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install dependencies in isolation
COPY requirements.txt .
RUN pip install --upgrade pip wheel && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ─────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Metadata
LABEL org.opencontainers.image.title="AI Knowledge Assistant"
LABEL org.opencontainers.image.description="Production-grade AI Knowledge Assistant with RAG"
LABEL org.opencontainers.image.version="1.0.0"

# Runtime system deps only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN groupadd --gid 1001 appgroup && \
    useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY app/ ./app/

# Create data directories with correct ownership
RUN mkdir -p data/uploads data/vector_store && \
    chown -R appuser:appgroup /app

USER appuser

# Environment defaults (override in docker-compose / k8s)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PORT=8000

EXPOSE 8000

# Health check for Docker / compose
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health/live || exit 1

# Uvicorn with sensible production defaults
# - 2 workers per CPU core (adjust via UVICORN_WORKERS env)
# - Access log disabled (handled by our middleware)
CMD ["sh", "-c", "uvicorn app.main:app \
    --host 0.0.0.0 \
    --port ${PORT} \
    --workers ${UVICORN_WORKERS:-2} \
    --loop uvloop \
    --http httptools \
    --no-access-log \
    --proxy-headers \
    --forwarded-allow-ips='*'"]
