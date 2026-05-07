"""
Chat routes — /api/v1/chat
"""
from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.api.v1.deps import get_request_id, verify_api_key
from app.core.exceptions import AppBaseError, LLMAllProvidersFailedError
from app.core.logging import get_logger, set_request_context
from app.core.schemas import AgentResponse, ChatRequest, ChatResponse, ErrorResponse
from app.services.chat_service import get_chat_service
from app.agents.executor import AgentExecutor

logger = get_logger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post(
    "",
    response_model=ChatResponse,
    responses={
        502: {"model": ErrorResponse, "description": "LLM unavailable"},
        422: {"model": ErrorResponse, "description": "Validation error"},
    },
)
async def chat(
    request: ChatRequest,
    req: Request,
    request_id: str = Depends(get_request_id),
    _: None = Depends(verify_api_key),
) -> ChatResponse:
    """
    Send a message to the AI assistant.
    Supports RAG-augmented responses and multi-turn conversation history.
    """
    set_request_context(request_id=request_id, session_id=request.session_id)

    logger.info(
        "Chat request received",
        session_id=request.session_id,
        use_rag=request.use_rag,
        use_agent=request.use_agent,
        query_len=len(request.query),
    )

    service = get_chat_service()

    try:
        response = await service.chat(
            query=request.query,
            session_id=request.session_id,
            request_id=request_id,
            use_rag=request.use_rag,
            preferred_provider=request.llm_provider,
        )
        return response
    except LLMAllProvidersFailedError as e:
        logger.error("All LLM providers failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=e.to_dict(),
        )
    except AppBaseError as e:
        raise HTTPException(status_code=e.status_code, detail=e.to_dict())


@router.post(
    "/agent",
    response_model=AgentResponse,
    responses={
        502: {"model": ErrorResponse, "description": "Agent/LLM failure"},
    },
)
async def agent_chat(
    request: ChatRequest,
    request_id: str = Depends(get_request_id),
    _: None = Depends(verify_api_key),
) -> AgentResponse:
    """
    Run an agentic query with multi-step tool use.
    The agent will autonomously decide which tools to invoke to answer the query.
    """
    import time

    set_request_context(request_id=request_id, session_id=request.session_id)
    start = time.perf_counter()

    executor = AgentExecutor(max_iterations=5)

    try:
        answer, steps = await executor.run(
            query=request.query,
            session_id=request.session_id,
        )
        from app.core.schemas import LLMProvider
        from app.services.llm_router import get_llm_router

        router = get_llm_router()
        status_info = router.get_circuit_status()
        provider = LLMProvider.CLAUDE if status_info.get("claude") != "open" else LLMProvider.OLLAMA

        return AgentResponse(
            answer=answer,
            session_id=request.session_id,
            request_id=request_id,
            steps=steps,
            total_iterations=len(steps),
            llm_provider=provider,
            model_used="see steps",
            latency_ms=round((time.perf_counter() - start) * 1000, 1),
        )
    except AppBaseError as e:
        raise HTTPException(status_code=e.status_code, detail=e.to_dict())
