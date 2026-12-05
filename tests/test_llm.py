"""Chat-model provider abstraction: construction, defaults and error mapping."""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings
from app.main import llm_error_handler
from app.services.llm import (
    LLMError,
    build_chat_model,
    chat_model_name,
    llm_errors,
    message_text,
    to_llm_error,
)


def test_gemini_is_the_default_llm() -> None:
    fields = Settings.model_fields
    assert fields["llm_provider"].default == "gemini"
    settings = Settings(llm_provider="gemini")
    assert chat_model_name(settings) == f"gemini:{settings.gemini_chat_model}"


def test_builds_gemini_chat_model_with_low_thinking() -> None:
    model = build_chat_model(
        Settings(llm_provider="gemini", gemini_api_key="AIza-x", gemini_chat_model="gem-test",
                 gemini_thinking_level="low", llm_max_retries=1)
    )
    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.endswith("gem-test")
    assert model.reasoning_effort == "low"
    assert model.max_retries == 1
    # Temperature is only set when configured (Gemini 3 ignores it with a warning).
    assert "temperature" not in model.model_fields_set


def test_gemini_chat_calls_share_one_rate_limiter() -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="AIza-x",
                        gemini_chat_requests_per_minute=8)
    first, second = build_chat_model(settings), build_chat_model(settings)
    assert first.rate_limiter is not None
    assert first.rate_limiter is second.rate_limiter
    unlimited = build_chat_model(
        Settings(llm_provider="gemini", gemini_api_key="AIza-x", gemini_chat_requests_per_minute=0)
    )
    assert unlimited.rate_limiter is None


def test_chat_rate_limiter_lets_the_first_call_through() -> None:
    from app.services.llm import shared_chat_rate_limiter

    limiter = shared_chat_rate_limiter(7)
    assert limiter is not None
    assert limiter.acquire(blocking=False) is True  # no startup wait
    assert limiter.acquire(blocking=False) is False  # then spaced


def test_builds_anthropic_chat_model() -> None:
    model = build_chat_model(
        Settings(llm_provider="anthropic", anthropic_api_key="sk-ant-x",
                 anthropic_chat_model="claude-test", llm_temperature=0.2)
    )
    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-test"
    assert model.temperature == 0.2
    assert chat_model_name(Settings(llm_provider="anthropic", anthropic_chat_model="c")) == (
        "anthropic:c"
    )


@pytest.mark.parametrize(
    ("provider", "env_name"), [("gemini", "GEMINI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")]
)
def test_missing_key_is_503(provider: str, env_name: str) -> None:
    with pytest.raises(LLMError, match=env_name) as excinfo:
        build_chat_model(
            Settings(llm_provider=provider, gemini_api_key=None, anthropic_api_key=None)
        )
    assert excinfo.value.status_code == 503


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (ModelAuthenticationError("401"), 503),
        (ModelPermissionDeniedError("403"), 503),
        (ModelInvalidRequestError("400 INVALID_ARGUMENT ... 'reason': 'API_KEY_INVALID'"), 503),
        (ModelNotFoundError("404"), 503),
        (ModelRateLimitError("429"), 429),
        (ModelInvalidRequestError("400 bad request"), 502),
        (ModelAPIError("500"), 502),
        (ModelConnectionError("down"), 502),
        (RuntimeError("anything else"), 502),
    ],
)
def test_provider_errors_map_to_status(exc: Exception, status: int) -> None:
    assert to_llm_error(exc).status_code == status


def test_daily_quota_is_reported_as_such() -> None:
    error = to_llm_error(
        ModelRateLimitError("429 quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    )
    assert error.status_code == 429
    assert "daily quota" in str(error) and "GEMINI_CHAT_MODEL" in str(error)
    assert "retry shortly" in str(to_llm_error(ModelRateLimitError("429 per minute")))


def test_llm_errors_context_translates_and_chains() -> None:
    with pytest.raises(LLMError) as excinfo, llm_errors():
        raise ModelRateLimitError("slow down")
    assert excinfo.value.status_code == 429
    assert isinstance(excinfo.value.__cause__, ModelRateLimitError)


def test_llm_error_handler_uses_status() -> None:
    response = llm_error_handler(None, LLMError("quota", status_code=429))  # type: ignore[arg-type]
    assert response.status_code == 429


def test_message_text_joins_text_blocks_only() -> None:
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "Use EN 388 "},
            {"type": "text", "text": "level F gloves [3]."},
        ]
    )
    assert message_text(message) == "Use EN 388 level F gloves [3]."
    assert message_text(AIMessage(content="  plain  ")) == "plain"
