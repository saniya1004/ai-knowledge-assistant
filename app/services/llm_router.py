"""
LLM Router — production-grade routing with:
  • Primary: Anthropic Claude
  • Fallback: Ollama (local)
  • Exponential backoff retries per provider
  • Timeout enforcement
  • Circuit breaker (opens after N failures, auto-recovers)
  • Per-provider logging with latency tracking

Design decision: the circuit breaker is provider-scoped, not global.
This means a flaky Claude doesn't block Ollama calls.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import AsyncIterator

import anthropic
import httpx

from app.core.config import settings
from app.core.exceptions import (
    CircuitOpenError,
    LLMAllProvidersFailedError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.core.logging import Timer, get_logger
from app.core.schemas import LLMProvider

logger = get_logger(__name__)


# ── Circuit Breaker ────────────────────────────────────────────────────────────

class CircuitState(str, Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Blocking calls; provider is down
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class CircuitBreaker:
    """
    Provider-scoped circuit breaker.
    CLOSED → OPEN after `threshold` failures.
    OPEN → HALF_OPEN after `timeout` seconds.
    HALF_OPEN → CLOSED on success, OPEN on failure.
    """
    name: str
    threshold: int
    timeout: int  # seconds before attempting recovery
    _state: CircuitState = field(default=CircuitState.CLOSED, init=False)
    _failure_count: int = field(default=0, init=False)
    _last_failure_time: float = field(default=0.0, init=False)

    @property
    def state(self) -> CircuitState:
        if (
            self._state == CircuitState.OPEN
            and time.monotonic() - self._last_failure_time >= self.timeout
        ):
            logger.info("Circuit breaker half-open", provider=self.name)
            self._state = CircuitState.HALF_OPEN
        return self._state

    def record_success(self) -> None:
        self._failure_count = 0
        if self._state in (CircuitState.HALF_OPEN, CircuitState.OPEN):
            logger.info("Circuit breaker closed", provider=self.name)
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.threshold:
            if self._state != CircuitState.OPEN:
                logger.warning(
                    "Circuit breaker opened",
                    provider=self.name,
                    failure_count=self._failure_count,
                )
            self._state = CircuitState.OPEN

    def is_available(self) -> bool:
        return self.state in (CircuitState.CLOSED, CircuitState.HALF_OPEN)


# ── Provider base ──────────────────────────────────────────────────────────────

@dataclass
class LLMResponse:
    content: str
    provider: LLMProvider
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class BaseProvider:
    provider: LLMProvider
    model: str

    async def complete(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        raise NotImplementedError

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        raise NotImplementedError
        yield  # Make it a generator


# ── Claude Provider ────────────────────────────────────────────────────────────

class ClaudeProvider(BaseProvider):
    provider = LLMProvider.CLAUDE

    def __init__(self) -> None:
        self.model = settings.CLAUDE_MODEL
        self._client: anthropic.AsyncAnthropic | None = None

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic(
                api_key=settings.ANTHROPIC_API_KEY,
                timeout=settings.CLAUDE_TIMEOUT_SECONDS,
                max_retries=0,
            )
        return self._client

    async def complete(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            kwargs: dict = dict(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            if system:
                kwargs["system"] = system

            response = await self._get_client().messages.create(**kwargs)
            latency_ms = (time.perf_counter() - start) * 1000

            return LLMResponse(
                content=response.content[0].text,
                provider=LLMProvider.CLAUDE,
                model=self.model,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                latency_ms=latency_ms,
            )
        except anthropic.RateLimitError as e:
            raise LLMRateLimitError(f"Claude rate limit: {e}") from e
        except anthropic.APITimeoutError as e:
            raise LLMTimeoutError(f"Claude timeout: {e}") from e
        except anthropic.APIError as e:
            raise LLMAllProvidersFailedError(f"Claude API error: {e}") from e

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if system:
            kwargs["system"] = system

        async with self._get_client().messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

# ── Ollama Provider ────────────────────────────────────────────────────────────

class OllamaProvider(BaseProvider):
    provider = LLMProvider.OLLAMA

    def __init__(self) -> None:
        self.model = settings.OLLAMA_MODEL
        self._base_url = settings.OLLAMA_BASE_URL
        self._timeout = settings.OLLAMA_TIMEOUT_SECONDS

    def _build_prompt(self, messages: list[dict], system: str) -> str:
        """
        Ollama /api/generate expects a flat prompt string.
        We construct a structured prompt that preserves turn order.
        """
        parts: list[str] = []
        if system:
            parts.append(f"[SYSTEM]\n{system}\n")
        for msg in messages:
            role = msg["role"].upper()
            content = msg["content"]
            parts.append(f"[{role}]\n{content}")
        parts.append("[ASSISTANT]")
        return "\n\n".join(parts)

    async def complete(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> LLMResponse:
        start = time.perf_counter()
        prompt = self._build_prompt(messages, system)

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            try:
                response = await client.post(
                    f"{self._base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": temperature,
                            "num_predict": max_tokens,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                latency_ms = (time.perf_counter() - start) * 1000

                return LLMResponse(
                    content=data["response"],
                    provider=LLMProvider.OLLAMA,
                    model=self.model,
                    prompt_tokens=data.get("prompt_eval_count", 0),
                    completion_tokens=data.get("eval_count", 0),
                    latency_ms=latency_ms,
                )
            except httpx.TimeoutException as e:
                raise LLMTimeoutError(f"Ollama timeout: {e}") from e
            except httpx.HTTPStatusError as e:
                raise LLMAllProvidersFailedError(
                    f"Ollama HTTP error {e.response.status_code}: {e}"
                ) from e

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> AsyncIterator[str]:
        import json as _json

        prompt = self._build_prompt(messages, system)
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                    "options": {"temperature": temperature, "num_predict": max_tokens},
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line:
                        chunk = _json.loads(line)
                        if token := chunk.get("response"):
                            yield token
                        if chunk.get("done"):
                            break


# ── LLM Router ────────────────────────────────────────────────────────────────

class LLMRouter:
    """
    Routes LLM calls to the primary provider (Claude) with automatic
    fallback to Ollama. Each provider has an independent circuit breaker
    and retry budget.
    """

    def __init__(self) -> None:
        self._providers: dict[LLMProvider, BaseProvider] = {
            LLMProvider.CLAUDE: ClaudeProvider(),
            LLMProvider.OLLAMA: OllamaProvider(),
        }
        self._circuit_breakers: dict[LLMProvider, CircuitBreaker] = {
            LLMProvider.CLAUDE: CircuitBreaker(
                name="claude",
                threshold=settings.LLM_CIRCUIT_BREAKER_THRESHOLD,
                timeout=settings.LLM_CIRCUIT_BREAKER_TIMEOUT,
            ),
            LLMProvider.OLLAMA: CircuitBreaker(
                name="ollama",
                threshold=settings.LLM_CIRCUIT_BREAKER_THRESHOLD,
                timeout=settings.LLM_CIRCUIT_BREAKER_TIMEOUT,
            ),
        }

    def _provider_order(
        self, preferred: LLMProvider | None = None
    ) -> list[LLMProvider]:
        """Build the provider trial order respecting circuit state."""
        primary = preferred or LLMProvider(settings.LLM_PRIMARY_PROVIDER)
        order = [primary]
        if settings.LLM_FALLBACK_ENABLED:
            for p in LLMProvider:
                if p not in order:
                    order.append(p)
        return [p for p in order if self._circuit_breakers[p].is_available()]

    async def _call_with_retry(
        self,
        provider: LLMProvider,
        messages: list[dict],
        system: str,
        temperature: float,
        max_tokens: int,
        max_retries: int,
    ) -> LLMResponse:
        """Call a single provider with exponential backoff."""
        cb = self._circuit_breakers[provider]
        p = self._providers[provider]

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            if attempt > 0:
                # Exponential backoff: 1s, 2s, 4s …
                await asyncio.sleep(min(2 ** (attempt - 1), 10))

            try:
                result = await p.complete(
                    messages=messages,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                cb.record_success()
                logger.info(
                    "LLM call succeeded",
                    provider=provider,
                    model=result.model,
                    latency_ms=round(result.latency_ms, 1),
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    attempt=attempt,
                )
                return result

            except LLMRateLimitError:
                # Rate limit → don't retry, open circuit
                cb.record_failure()
                raise

            except LLMTimeoutError as e:
                cb.record_failure()
                last_exc = e
                logger.warning(
                    "LLM timeout, retrying",
                    provider=provider,
                    attempt=attempt,
                    max_retries=max_retries,
                )

            except Exception as e:
                cb.record_failure()
                last_exc = e
                logger.warning(
                    "LLM call failed, retrying",
                    provider=provider,
                    attempt=attempt,
                    error=str(e),
                )

        raise LLMAllProvidersFailedError(
            f"Provider {provider} exhausted {max_retries + 1} attempts"
        ) from last_exc

    async def complete(
        self,
        messages: list[dict],
        system: str = "",
        temperature: float | None = None,
        max_tokens: int | None = None,
        preferred_provider: LLMProvider | None = None,
    ) -> LLMResponse:
        """
        Attempt providers in order. Falls back automatically on circuit open
        or exhausted retries.
        """
        _temp = temperature if temperature is not None else settings.CLAUDE_TEMPERATURE
        _max_tok = max_tokens if max_tokens is not None else settings.CLAUDE_MAX_TOKENS

        provider_order = self._provider_order(preferred_provider)
        if not provider_order:
            raise LLMAllProvidersFailedError(
                "All providers have open circuit breakers"
            )

        errors: list[str] = []
        for provider in provider_order:
            max_retries = (
                settings.CLAUDE_MAX_RETRIES
                if provider == LLMProvider.CLAUDE
                else settings.OLLAMA_MAX_RETRIES
            )
            try:
                return await self._call_with_retry(
                    provider=provider,
                    messages=messages,
                    system=system,
                    temperature=_temp,
                    max_tokens=_max_tok,
                    max_retries=max_retries,
                )
            except (LLMAllProvidersFailedError, LLMTimeoutError) as e:
                errors.append(f"{provider}: {e}")
                logger.warning("Falling back to next provider", failed=provider, error=str(e))

        raise LLMAllProvidersFailedError(
            "All providers failed", errors=errors
        )

    async def stream(
        self,
        messages: list[dict],
        system: str = "",
        preferred_provider: LLMProvider | None = None,
    ) -> AsyncIterator[str]:
        """
        Streaming only attempts the primary provider — fallback streaming
        is complex and would require buffering; log + raise instead.
        """
        provider = self._provider_order(preferred_provider)[0] if self._provider_order(preferred_provider) else LLMProvider.CLAUDE
        async for token in self._providers[provider].stream(messages=messages, system=system):
            yield token

    def get_circuit_status(self) -> dict[str, str]:
        return {
            p.value: cb.state.value
            for p, cb in self._circuit_breakers.items()
        }


# ── Singleton ─────────────────────────────────────────────────────────────────
_router: LLMRouter | None = None


def get_llm_router() -> LLMRouter:
    global _router
    if _router is None:
        _router = LLMRouter()
    return _router
