"""
Application factory — creates and configures the FastAPI app.
All middleware, exception handlers, and startup/shutdown hooks live here.
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import chat, documents, health
from app.core.config import settings
from app.core.exceptions import AppBaseError
from app.core.logging import get_logger, setup_logging
from app.core.schemas import ErrorResponse

logger = get_logger(__name__)


# ── Lifespan (replaces on_event startup/shutdown) ──────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup → yield → shutdown."""
    logger.info(
        "Application starting",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
    )

    # Start memory service cleanup task
    from app.services.memory import get_memory_service
    mem = get_memory_service()
    await mem.start()

    # Pre-warm embedding model (avoids cold start on first request)
    try:
        from app.services.rag_pipeline import get_rag_pipeline
        pipeline = get_rag_pipeline()
        await pipeline._embedder.embed_query("warmup")
        logger.info("Embedding model pre-warmed")
    except Exception as e:
        logger.warning("Embedding warmup failed — will load on first request", error=str(e))

    logger.info("Application ready")
    yield

    # Shutdown
    await mem.stop()
    logger.info("Application shutdown complete")


# ── Factory ────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    # Setup structured logging first
    setup_logging(
        log_level=settings.LOG_LEVEL,
        json_logs=settings.is_production,
    )

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Production-grade AI Knowledge Assistant with RAG and Agent capabilities.",
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )

    # ── Middleware ─────────────────────────────────────────────────────────

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_HOSTS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Response-Time"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next) -> Response:
        """
        Log every request with timing.
        Adds X-Request-ID and X-Response-Time to all responses.
        """
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        start = time.perf_counter()

        logger.info(
            "Request started",
            method=request.method,
            path=request.url.path,
            request_id=request_id,
            client_ip=request.client.host if request.client else "unknown",
        )

        response = await call_next(request)

        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{elapsed_ms}ms"

        logger.info(
            "Request completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            request_id=request_id,
        )

        return response

    # ── Exception handlers ─────────────────────────────────────────────────

    @app.exception_handler(AppBaseError)
    async def app_error_handler(request: Request, exc: AppBaseError) -> JSONResponse:
        logger.error(
            "Application error",
            error_code=exc.error_code,
            message=exc.message,
            context=exc.context,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR", "message": "An unexpected error occurred"},
        )

    # ── Routes ─────────────────────────────────────────────────────────────

    prefix = settings.API_V1_PREFIX
    app.include_router(health.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)

    return app


app = create_app()
