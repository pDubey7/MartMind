"""Gemini embedder: request shape, task types, batching, rate limits and errors.

The HTTP transport is replaced with ``httpx.MockTransport``, so no request
leaves the process; backoff sleeps are recorded instead of slept.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.deps import get_embedder
from app.main import app
from app.models import Product, Supplier
from app.services.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingRateLimitError,
    GeminiEmbedder,
    HashingEmbedder,
    LazyEmbedder,
    RateLimiter,
    build_embedder,
    embedder_name,
)
from app.services.ingest import index_product

Handler = Callable[[httpx.Request], httpx.Response]


def _mock_http(monkeypatch: pytest.MonkeyPatch, handler: Handler) -> list[httpx.Request]:
    """Route every ``httpx.Client`` through ``handler``; return the captured requests."""
    seen: list[httpx.Request] = []
    real_client = httpx.Client

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def client_factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(recording), **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    return seen


def _ok(request: httpx.Request) -> httpx.Response:
    """Echo one un-normalized vector per requested text, as Gemini does at 1536-d."""
    body = json.loads(request.content)
    return httpx.Response(
        200, json={"embeddings": [{"values": [3.0, 4.0, 0.0]} for _ in body["requests"]]}
    )


def _quota_error(*, daily: bool = False, retry_delay: str | None = None) -> httpx.Response:
    details: list[dict[str, Any]] = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [
                {
                    "quotaMetric": "generativelanguage.googleapis.com/embed_content_requests",
                    "quotaId": (
                        "EmbedContentRequestsPerDayPerProjectPerModel-FreeTier"
                        if daily
                        else "EmbedContentRequestsPerMinutePerProjectPerModel-FreeTier"
                    ),
                }
            ],
        }
    ]
    if retry_delay:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    return httpx.Response(
        429,
        json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                        "message": "quota", "details": details}},
    )


def _embedder(max_attempts: int = 4) -> tuple[GeminiEmbedder, list[float]]:
    embedder = GeminiEmbedder(
        dim=3, model="gemini-embedding-001", api_key="AIza-test", max_attempts=max_attempts
    )
    sleeps: list[float] = []
    embedder._sleep = sleeps.append
    return embedder, sleeps


# --- Configuration -------------------------------------------------------------


def test_gemini_is_the_default_provider() -> None:
    fields = Settings.model_fields
    assert fields["embedding_provider"].default == "gemini"
    assert fields["embedding_dim"].default == 1536
    settings = Settings(embedding_provider="gemini", embedding_model=None)
    assert settings.resolved_embedding_model == "gemini-embedding-001"
    assert embedder_name(settings) == "gemini:gemini-embedding-001"


def test_explicit_embedding_model_overrides_default() -> None:
    settings = Settings(embedding_provider="gemini", embedding_model="gemini-embedding-2")
    assert embedder_name(settings) == "gemini:gemini-embedding-2"


def test_missing_gemini_key_is_a_config_error() -> None:
    with pytest.raises(EmbeddingConfigError, match="GEMINI_API_KEY"):
        build_embedder(Settings(embedding_provider="gemini", gemini_api_key=None))


def test_google_api_key_alias_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-alias")
    assert Settings().gemini_api_key == "AIza-alias"


def test_build_embedder_wires_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    embedder = build_embedder(
        Settings(embedding_provider="gemini", embedding_model=None, gemini_api_key="AIza-x")
    )
    assert isinstance(embedder, GeminiEmbedder)
    assert embedder.name == "gemini:gemini-embedding-001"
    assert embedder.dim == 1536


# --- Request shape -------------------------------------------------------------


def test_documents_and_queries_use_distinct_task_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _mock_http(monkeypatch, _ok)
    embedder, _ = _embedder()

    docs = embedder.embed(["cut resistant gloves", "centrifugal pump"])
    query = embedder.embed_query("gloves for sharp edges")

    first, second = (json.loads(request.content) for request in seen)
    assert str(seen[0].url).endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert seen[0].headers["x-goog-api-key"] == "AIza-test"
    assert "authorization" not in seen[0].headers
    assert [r["taskType"] for r in first["requests"]] == ["RETRIEVAL_DOCUMENT"] * 2
    assert [r["content"]["parts"][0]["text"] for r in first["requests"]] == [
        "cut resistant gloves",
        "centrifugal pump",
    ]
    assert all(r["outputDimensionality"] == 3 for r in first["requests"])
    assert all(r["model"] == "models/gemini-embedding-001" for r in first["requests"])
    assert second["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    # Truncated Gemini vectors are not unit length; the embedder normalizes them.
    for vector in [*docs, query]:
        assert vector == pytest.approx([0.6, 0.8, 0.0])
        assert math.isclose(sum(v * v for v in vector), 1.0)


def test_large_inputs_are_split_into_batches_of_100(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_http(monkeypatch, _ok)
    embedder, _ = _embedder()
    vectors = embedder.embed([f"text {i}" for i in range(250)])
    assert len(vectors) == 250
    assert [len(json.loads(r.content)["requests"]) for r in seen] == [100, 100, 50]


def test_empty_input_makes_no_request(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_http(monkeypatch, _ok)
    embedder, _ = _embedder()
    assert embedder.embed([]) == []
    assert seen == []


def test_mismatched_response_length_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, lambda request: httpx.Response(200, json={"embeddings": []}))
    embedder, _ = _embedder()
    with pytest.raises(EmbeddingError, match="0 embeddings for 1"):
        embedder.embed(["a"])


# --- Rate limits and retries -------------------------------------------------------


def test_429_is_retried_honouring_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([_quota_error(retry_delay="7s"), None])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses) or _ok(request)

    seen = _mock_http(monkeypatch, handler)
    embedder, sleeps = _embedder()
    assert embedder.embed_query("pump") == pytest.approx([0.6, 0.8, 0.0])
    assert len(seen) == 2
    assert sleeps == [7.0]  # the server's hint, not the 1 s exponential default


def test_429_without_hint_backs_off_exponentially_then_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _mock_http(monkeypatch, lambda request: _quota_error())
    embedder, sleeps = _embedder(max_attempts=4)
    with pytest.raises(EmbeddingRateLimitError):
        embedder.embed(["a"])
    assert len(seen) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_daily_quota_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_http(monkeypatch, lambda request: _quota_error(daily=True, retry_delay="30s"))
    embedder, sleeps = _embedder()
    with pytest.raises(EmbeddingRateLimitError, match="daily quota") as excinfo:
        embedder.embed(["a"])
    assert len(seen) == 1 and sleeps == []
    assert excinfo.value.retry_after == 30.0


def test_server_errors_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = iter([httpx.Response(503, json={"error": {"code": 503}}), None])

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses) or _ok(request)

    seen = _mock_http(monkeypatch, handler)
    embedder, sleeps = _embedder()
    embedder.embed(["a"])
    assert len(seen) == 2 and sleeps == [1.0]


def test_backoff_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, lambda request: _quota_error(retry_delay="900s"))
    embedder, sleeps = _embedder(max_attempts=2)
    with pytest.raises(EmbeddingRateLimitError):
        embedder.embed(["a"])
    assert sleeps == [60.0]


def test_rate_limiter_spaces_requests() -> None:
    now = [100.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)

    limiter = RateLimiter(60, clock=lambda: now[0], sleep=sleep)  # one per second
    for _ in range(3):
        limiter.acquire()
    assert slept == [1.0, 2.0]
    now[0] += 10.0  # idle time is not banked into a burst beyond the next slot
    limiter.acquire()
    assert slept == [1.0, 2.0]


def test_rate_limiter_charges_per_unit() -> None:
    now = [0.0]
    slept: list[float] = []
    limiter = RateLimiter(60, clock=lambda: now[0], sleep=slept.append)
    limiter.acquire(5)  # five texts in one batch occupy five one-second slots
    limiter.acquire(1)
    assert slept == [5.0]


def test_gemini_acquires_one_unit_per_text(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(monkeypatch, _ok)
    charged: list[int] = []

    class _Recorder(RateLimiter):
        def acquire(self, units: int = 1) -> None:
            charged.append(units)

    embedder = GeminiEmbedder(dim=3, model="gemini-embedding-001", api_key="k",
                              rate_limiter=_Recorder(60))
    embedder.embed([f"t{i}" for i in range(130)])
    embedder.embed_query("q")
    assert charged == [100, 30, 1]


def test_rate_limiter_zero_disables_throttling() -> None:
    limiter = RateLimiter(0, sleep=lambda seconds: pytest.fail("must not sleep"))
    limiter.acquire()


# --- Key errors ----------------------------------------------------------------


def test_invalid_key_400_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            400,
            json={"error": {"code": 400, "status": "INVALID_ARGUMENT",
                            "message": "API key not valid.",
                            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                                         "reason": "API_KEY_INVALID"}]}},
        ),
    )
    embedder, sleeps = _embedder()
    with pytest.raises(EmbeddingConfigError, match="rejected the API key"):
        embedder.embed(["a"])
    assert sleeps == []


def test_other_400s_are_not_config_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            400, json={"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}}
        ),
    )
    embedder, _ = _embedder()
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed(["a"])
    assert not isinstance(excinfo.value, EmbeddingConfigError)


@pytest.mark.parametrize("status", [401, 403])
def test_auth_status_is_a_config_error(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    _mock_http(monkeypatch, lambda request: httpx.Response(status, json={}))
    embedder, _ = _embedder()
    with pytest.raises(EmbeddingConfigError):
        embedder.embed(["a"])


# --- API mapping and staleness -----------------------------------------------------


def test_exhausted_quota_maps_to_429_with_retry_after(client: TestClient) -> None:
    class _Exhausted:
        dim, name = 1536, "gemini:gemini-embedding-001"

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingRateLimitError("quota", retry_after=12.4)

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingRateLimitError("quota", retry_after=12.4)

    app.dependency_overrides[get_embedder] = lambda: _Exhausted()
    response = client.get("/search", params={"q": "gloves"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "12"


def test_missing_gemini_key_maps_to_503(client: TestClient) -> None:
    unconfigured = Settings(embedding_provider="gemini", gemini_api_key=None)
    app.dependency_overrides[get_embedder] = lambda: LazyEmbedder(unconfigured)
    response = client.get("/search", params={"q": "gloves"})
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_switching_provider_marks_old_chunks_stale(
    client: TestClient, db: Session, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    product = Product(supplier_id=supplier.id, title="Cut Resistant Gloves",
                      category="Safety Gear", description="EN 388 level 5.")
    db.add(product)
    db.flush()
    chunks = index_product(db, product, embedder=HashingEmbedder(dim=1536))
    db.commit()

    assert client.get("/health").json()["index"]["stale"] is False
    monkeypatch.setattr(get_settings(), "embedding_provider", "gemini")
    monkeypatch.setattr(get_settings(), "embedding_model", None)
    index = client.get("/health").json()["index"]
    assert index["stale"] is True
    assert index["stale_chunks"] == chunks
    assert client.get("/health").json()["embedding_model"] == "gemini:gemini-embedding-001"
