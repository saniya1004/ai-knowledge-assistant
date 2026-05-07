"""
Health routes — /api/v1/health
Liveness + readiness probes and deep health checks.
"""
from __future__ import annotations

import time

from fastapi import APIRouter

from app.core.config import settings
from app.core.schemas import ComponentHealth, HealthResponse, HealthStatus

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", include_in_schema=False)
async def liveness() -> dict:
    """Kubernetes liveness probe."""
    return {"status": "alive"}


@router.get("/ready", include_in_schema=False)
async def readiness() -> dict:
    """Kubernetes readiness probe."""
    return {"status": "ready"}


@router.get("", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Deep health check — probes all components and returns aggregated status.
    """
    components: list[ComponentHealth] = []

    # ── Check LLM Router ──────────────────────────────────────────────────
    try:
        from app.services.llm_router import get_llm_router
        llm_router = get_llm_router()
        circuit_status = llm_router.get_circuit_status()
        for provider, state in circuit_status.items():
            components.append(ComponentHealth(
                name=f"llm_{provider}",
                status=HealthStatus.HEALTHY if state == "closed" else HealthStatus.DEGRADED,
                details={"circuit_state": state},
            ))
    except Exception as e:
        components.append(ComponentHealth(
            name="llm_router",
            status=HealthStatus.DEGRADED,
            details={"error": str(e)},
        ))

    # ── Check Embedding Model ─────────────────────────────────────────────
    vs_start = time.perf_counter()
    try:
        from app.services.rag_pipeline import get_rag_pipeline
        pipeline = get_rag_pipeline()
        await pipeline._embedder.embed_query("health check")
        components.append(ComponentHealth(
            name="embedding_model",
            status=HealthStatus.HEALTHY,
            latency_ms=round((time.perf_counter() - vs_start) * 1000, 1),
        ))
    except Exception as e:
        components.append(ComponentHealth(
            name="embedding_model",
            status=HealthStatus.DEGRADED,
            details={"error": str(e)},
        ))

    # ── Check Memory Service ──────────────────────────────────────────────
    try:
        from app.services.memory import get_memory_service
        mem = get_memory_service()
        components.append(ComponentHealth(
            name="memory",
            status=HealthStatus.HEALTHY,
            details={"active_sessions": mem.active_sessions},
        ))
    except Exception as e:
        components.append(ComponentHealth(
            name="memory",
            status=HealthStatus.DEGRADED,
            details={"error": str(e)},
        ))

    # ── Aggregate ─────────────────────────────────────────────────────────
    statuses = [c.status for c in components]
    if HealthStatus.UNHEALTHY in statuses:
        overall = HealthStatus.UNHEALTHY
    elif HealthStatus.DEGRADED in statuses:
        overall = HealthStatus.DEGRADED
    else:
        overall = HealthStatus.HEALTHY

    from datetime import datetime
    return HealthResponse(
        status=overall,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        components=components,
        timestamp=datetime.utcnow(),
    )