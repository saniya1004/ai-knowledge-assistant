"""
FastAPI dependency injection — auth, tracing, rate limiting.
All routes declare these via Depends() — keeps route handlers clean.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from app.core.config import settings
from app.core.logging import get_logger, set_request_context

logger = get_logger(__name__)


def get_request_id(
    x_request_id: str | None = Header(default=None, alias="X-Request-ID")
) -> str:
    """
    Use caller-supplied request ID if provided (for distributed tracing),
    otherwise generate a new one. Always inject into logging context.
    """
    request_id = x_request_id or str(uuid.uuid4())
    set_request_context(request_id=request_id)
    return request_id


async def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """
    Validate API key from header.
    If no keys are configured (development mode), allow all requests.
    """
    if not settings.api_keys_list:
        return  # Dev mode — no auth required

    if not x_api_key or x_api_key not in settings.api_keys_list:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "INVALID_API_KEY", "message": "Missing or invalid API key"},
            headers={"WWW-Authenticate": "ApiKey"},
        )
