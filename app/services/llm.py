"""Chat-model provider abstraction for RAG answers (/ask) and the LangGraph agent.

Every provider is exposed as a LangChain :class:`BaseChatModel`, so the RAG
service and the agent graph are written once against one interface (``invoke``,
``stream``, ``bind_tools``) and tests can substitute LangChain's fake chat models.

``gemini`` *(default)*
    ``ChatGoogleGenerativeAI`` (``langchain-google-genai``), Gemini Flash.
``anthropic``
    ``ChatAnthropic`` (``langchain-anthropic``), Claude.

Provider failures are translated to :class:`LLMError` with an HTTP status using
LangChain's provider-agnostic error taxonomy (``langchain_core.exceptions``),
which both integrations raise: missing/rejected credentials or an unavailable
model 503, rate limits 429, other upstream failures 502.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.rate_limiters import InMemoryRateLimiter

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """A chat-model failure, carrying the HTTP status the API should return."""

    def __init__(self, message: str, *, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


_RATE_LIMITERS: dict[int, InMemoryRateLimiter] = {}
_RATE_LIMITERS_LOCK = threading.Lock()


def shared_chat_rate_limiter(per_minute: int) -> InMemoryRateLimiter | None:
    """One process-wide limiter per rate, so every request shares the quota."""
    if per_minute <= 0:
        return None
    with _RATE_LIMITERS_LOCK:
        if per_minute not in _RATE_LIMITERS:
            limiter = InMemoryRateLimiter(
                requests_per_second=per_minute / 60, check_every_n_seconds=0.1,
                max_bucket_size=1,
            )
            # The bucket starts empty, which would delay the first call after
            # startup by a full interval (12 s at 5/min); start it full instead.
            limiter.available_tokens = limiter.max_bucket_size
            _RATE_LIMITERS[per_minute] = limiter
        return _RATE_LIMITERS[per_minute]


def chat_model_name(settings: Settings | None = None) -> str:
    """``provider:model`` of the configured chat model, without building it."""
    cfg = settings or get_settings()
    model = cfg.gemini_chat_model if cfg.llm_provider == "gemini" else cfg.anthropic_chat_model
    return f"{cfg.llm_provider}:{model}"


def build_chat_model(settings: Settings | None = None) -> BaseChatModel:
    """Construct the chat model named by ``LLM_PROVIDER``.

    Raises:
        LLMError: (503) when the provider's API key is not configured.
    """
    cfg = settings or get_settings()

    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key:
            raise LLMError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set.", status_code=503
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        gemini_kwargs: dict[str, Any] = {
            "model": cfg.gemini_chat_model,
            "google_api_key": cfg.gemini_api_key,
            "max_output_tokens": cfg.llm_max_output_tokens,
            "timeout": cfg.llm_timeout_seconds,
            "max_retries": cfg.llm_max_retries,
            "reasoning_effort": cfg.gemini_thinking_level,
            "rate_limiter": shared_chat_rate_limiter(cfg.gemini_chat_requests_per_minute),
        }
        if cfg.llm_temperature is not None:
            gemini_kwargs["temperature"] = cfg.llm_temperature
        return ChatGoogleGenerativeAI(**gemini_kwargs)

    if cfg.llm_provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise LLMError(
                "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY to be set.", status_code=503
            )
        from langchain_anthropic import ChatAnthropic

        kwargs: dict[str, Any] = {
            "model": cfg.anthropic_chat_model,
            "api_key": cfg.anthropic_api_key,
            "max_tokens": cfg.llm_max_output_tokens,
            "timeout": cfg.llm_timeout_seconds,
            "max_retries": cfg.llm_max_retries,
        }
        if cfg.llm_temperature is not None:
            kwargs["temperature"] = cfg.llm_temperature
        return ChatAnthropic(**kwargs)

    raise LLMError(f"Unknown LLM provider: {cfg.llm_provider!r}", status_code=503)


def no_tool_choice(settings: Settings | None = None) -> str | dict[str, str]:
    """``tool_choice`` value that keeps tools declared but forbids calling them.

    Used when the agent's tool budget is spent: the history still contains tool
    calls, so tools stay declared, but the model must answer in text.
    ``langchain-anthropic`` reads the string ``"none"`` as a tool *named* none, so
    Claude gets the API's native ``{"type": "none"}``.
    """
    cfg = settings or get_settings()
    return {"type": "none"} if cfg.llm_provider == "anthropic" else "none"


def to_llm_error(exc: Exception) -> LLMError:
    """Map a provider exception onto an :class:`LLMError` with an HTTP status."""
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, ModelAuthenticationError | ModelPermissionDeniedError):
        return LLMError("The language model rejected the API key.", status_code=503)
    # Gemini reports an invalid key as 400 INVALID_ARGUMENT / API_KEY_INVALID.
    if isinstance(exc, ModelInvalidRequestError) and "API_KEY_INVALID" in str(exc):
        return LLMError("The language model rejected the API key.", status_code=503)
    if isinstance(exc, ModelNotFoundError):
        return LLMError(
            "The configured language model is not available to this key.", status_code=503
        )
    if isinstance(exc, ModelRateLimitError):
        if "PerDay" in str(exc):
            # Waiting seconds will not help; the free tier resets daily, per model.
            return LLMError(
                "The language model's daily quota is exhausted. Retry tomorrow, or set "
                "GEMINI_CHAT_MODEL to another model (free-tier quotas are per model).",
                status_code=429,
            )
        return LLMError(
            "The language model is rate limited; please retry shortly.", status_code=429
        )
    if isinstance(exc, ModelError):
        return LLMError(f"The language model request failed ({type(exc).__name__}).")
    logger.exception("Unexpected error from the language model", exc_info=exc)
    return LLMError("The language model request failed unexpectedly.")


@contextmanager
def llm_errors() -> Iterator[None]:
    """Re-raise any provider failure inside the block as an :class:`LLMError`."""
    try:
        yield
    except LLMError:
        raise
    except Exception as exc:  # noqa: BLE001 - translated, never swallowed
        raise to_llm_error(exc) from exc


def message_text(message: BaseMessage) -> str:
    """Plain text of a model reply.

    Gemini 3 and Claude may return content as a list of typed blocks (text,
    thinking, signatures); ``.text`` concatenates only the text blocks.
    """
    return message.text.strip()
