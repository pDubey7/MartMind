"""Pluggable text-embedding providers.

Embeddings come from a provider behind the :class:`Embedder` protocol. Four are
shipped:

``gemini`` *(default)*
    Google ``gemini-embedding-001`` via the Gemini API's batch endpoint, asked for
    ``output_dimensionality=1536`` so it fits the ``VECTOR(1536)`` column. It is
    task-aware: chunks are embedded as ``RETRIEVAL_DOCUMENT`` and queries as
    ``RETRIEVAL_QUERY``. Truncated (non-3072) Gemini vectors are not unit-length,
    so they are L2-normalized here.
``openai``
    ``text-embedding-3-small``, natively 1536-dimensional.
``voyage``
    Voyage AI. Voyage models emit 256/512/1024/2048 dimensions -- *not* 1536 -- so
    selecting it also requires changing ``EMBEDDING_DIM`` and the migration.
``hash``
    A deterministic, dependency-free local embedder used by the test suite. It
    captures lexical overlap only -- no meaning -- so it is never the default.

Every embedder has a ``name`` (``provider:model``) that is stored on each chunk.
Vectors from different models live in different spaces and must never be
compared, so retrieval only matches chunks written by the active embedder; after
switching provider, chunks from the old one show as stale until reindexed.

Hosted providers share one transport (:class:`_HTTPEmbedder`): a client-side
rate limiter keeps requests under the provider's per-minute quota, and 429 / 5xx
/ transport failures are retried with exponential backoff, honouring the
provider's ``Retry-After`` (or Gemini's ``RetryInfo.retryDelay``) when given. A
rejected key is an :class:`EmbeddingConfigError` (HTTP 503); exhausting a daily
quota is an :class:`EmbeddingRateLimitError` (HTTP 429) raised without retrying,
since waiting seconds cannot help.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
from collections.abc import Callable
from typing import Any, ClassVar, Protocol, cast, runtime_checkable

import httpx
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt

from app.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)s\s*$")

#: Stored on chunks written by :class:`HashingEmbedder`.
HASH_EMBEDDER_NAME = "hash:v1"

#: Upper bound on any single backoff sleep, in seconds.
MAX_BACKOFF_SECONDS = 60.0


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot produce vectors (upstream failure)."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when the embedder is misconfigured, e.g. a missing or rejected API key."""


class EmbeddingRateLimitError(EmbeddingError):
    """Raised when the provider's quota is exhausted after retrying (or for the day)."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class _RateLimited(Exception):
    """Internal: a retryable 429, carrying the provider's suggested delay."""

    def __init__(self, retry_after: float | None, detail: str) -> None:
        super().__init__(detail)
        self.retry_after = retry_after


@runtime_checkable
class Embedder(Protocol):
    """Turns text into fixed-width unit vectors."""

    dim: int
    #: ``provider:model`` -- identifies the vector space a chunk was embedded in.
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents (catalog chunks), returning one vector per input, in order."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Task-aware providers embed queries differently."""
        ...


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(component * component for component in vec))
    if norm == 0.0:
        return vec
    return [component / norm for component in vec]


class HashingEmbedder:
    """Deterministic offline embedder using the hashing trick.

    Each token is hashed to a bucket and accumulated with a sign derived from the
    same digest, then the vector is L2-normalized so cosine distance behaves.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.name = HASH_EMBEDDER_NAME

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = _TOKEN_RE.findall(text.lower())
        # Unigrams plus bigrams: bigrams give the vector a little word-order signal.
        grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        return _l2_normalize(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class RateLimiter:
    """Spaces work evenly so at most ``per_minute`` units start in any minute.

    A unit is whatever the provider's quota counts. Gemini's free tier counts each
    embedded text, not each batch request (observed: 45 batch requests holding
    135 texts drew 429s under a 100/min limit), so its embedder acquires one unit
    per text.

    Shared by every embedder instance of a provider (the API builds one embedder
    per request), and thread-safe because FastAPI runs sync routes in a pool.
    """

    def __init__(
        self,
        per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next = 0.0

    def acquire(self, units: int = 1) -> None:
        if self.interval == 0.0:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.interval * max(1, units)
        if start > now:
            self._sleep(start - now)


_LIMITERS: dict[tuple[str, int], RateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


def shared_rate_limiter(provider: str, per_minute: int) -> RateLimiter:
    """The process-wide limiter for ``provider`` at ``per_minute``."""
    with _LIMITERS_LOCK:
        key = (provider, per_minute)
        if key not in _LIMITERS:
            _LIMITERS[key] = RateLimiter(per_minute)
        return _LIMITERS[key]


def _parse_seconds(value: str | None) -> float | None:
    """Parse ``Retry-After`` seconds or a protobuf duration such as ``"37s"``."""
    if not value:
        return None
    match = _DURATION_RE.match(value)
    if match:
        return float(match.group(1))
    try:
        return float(value)
    except ValueError:
        return None


class _HTTPEmbedder:
    """Shared rate-limit/retry/transport behaviour for hosted embedding APIs."""

    provider: ClassVar[str] = ""

    def __init__(
        self,
        *,
        dim: int,
        model: str,
        api_key: str,
        timeout: float = 60.0,
        max_attempts: int = 6,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.dim = dim
        self.model = model
        self.name = f"{self.provider}:{model}"
        self._api_key = api_key
        self._timeout = timeout
        self._max_attempts = max(1, max_attempts)
        self._limiter = rate_limiter
        #: Overridable so tests can observe backoff without waiting for it.
        self._sleep: Callable[[float], None] = time.sleep

    # -- provider hooks ----------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"}

    def _is_key_rejection(self, response: httpx.Response) -> bool:
        return response.status_code in (401, 403)

    def _daily_quota_exhausted(self, response: httpx.Response) -> bool:
        return False

    def _retry_after(self, response: httpx.Response) -> float | None:
        return _parse_seconds(response.headers.get("retry-after"))

    # -- transport -----------------------------------------------------------

    def _wait(self, state: RetryCallState) -> float:
        """Exponential backoff (1, 2, 4, ... s), or the provider's hint if longer."""
        backoff = min(MAX_BACKOFF_SECONDS, 2.0 ** (state.attempt_number - 1))
        exc = state.outcome.exception() if state.outcome else None
        if isinstance(exc, _RateLimited) and exc.retry_after is not None:
            return min(MAX_BACKOFF_SECONDS, max(backoff, exc.retry_after))
        return backoff

    def _post_once(self, url: str, payload: dict[str, Any], units: int) -> dict[str, Any]:
        if self._limiter is not None:
            self._limiter.acquire(units)
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(url, json=payload, headers=self._headers())
        # A rejected key is a deployment problem (503), not an upstream outage.
        if self._is_key_rejection(response):
            raise EmbeddingConfigError(
                f"Embedding provider {self.provider!r} rejected the API key "
                f"({response.status_code}). Check the configured key."
            )
        if response.status_code == 429:
            if self._daily_quota_exhausted(response):
                raise EmbeddingRateLimitError(
                    f"Embedding provider {self.provider!r} daily quota is exhausted; "
                    "retry tomorrow or use a paid key.",
                    retry_after=self._retry_after(response),
                )
            raise _RateLimited(self._retry_after(response), response.text[:300])
        # 4xx other than 429 are permanent - do not burn retries on them.
        if 400 <= response.status_code < 500:
            raise EmbeddingError(
                f"Embedding provider rejected the request "
                f"({response.status_code}): {response.text[:300]}"
            )
        response.raise_for_status()  # 5xx -> HTTPStatusError -> retried
        return cast(dict[str, Any], response.json())

    def _post(self, url: str, payload: dict[str, Any], units: int = 1) -> dict[str, Any]:
        retrying = Retrying(
            retry=retry_if_exception_type(
                (httpx.TransportError, httpx.HTTPStatusError, _RateLimited)
            ),
            wait=self._wait,
            stop=stop_after_attempt(self._max_attempts),
            sleep=self._sleep,
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                return self._post_once(url, payload, units)
        raise AssertionError("unreachable: tenacity reraises the last error")

    def _request(self, url: str, payload: dict[str, Any], units: int = 1) -> dict[str, Any]:
        """POST with retries, translating failures into :class:`EmbeddingError` types.

        ``units`` is the request's cost against the provider's rate limit.
        """
        try:
            return self._post(url, payload, units)
        except _RateLimited as exc:
            raise EmbeddingRateLimitError(
                f"Embedding provider {self.provider!r} is rate limiting requests "
                f"after {self._max_attempts} attempts.",
                retry_after=exc.retry_after,
            ) from exc
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"Embedding provider {self.provider!r} is unavailable: {type(exc).__name__}"
            ) from exc

    def embed_query(self, text: str) -> list[float]:
        return cast(Embedder, self).embed([text])[0]


class GeminiEmbedder(_HTTPEmbedder):
    """Google Gemini embeddings (``gemini-embedding-001``), task-aware and batched."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
    provider = "gemini"
    #: ``batchEmbedContents`` accepts at most this many texts per request.
    MAX_BATCH = 100

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self._api_key}

    def _error(self, response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            return {}
        error = body.get("error") if isinstance(body, dict) else None
        return error if isinstance(error, dict) else {}

    def _details(self, response: httpx.Response) -> list[dict[str, Any]]:
        details = self._error(response).get("details")
        return [d for d in details if isinstance(d, dict)] if isinstance(details, list) else []

    def _is_key_rejection(self, response: httpx.Response) -> bool:
        # Gemini reports a bad key as 400 INVALID_ARGUMENT, reason API_KEY_INVALID.
        if response.status_code in (401, 403):
            return True
        return response.status_code == 400 and any(
            d.get("reason") == "API_KEY_INVALID" for d in self._details(response)
        )

    def _daily_quota_exhausted(self, response: httpx.Response) -> bool:
        for detail in self._details(response):
            for violation in detail.get("violations") or []:
                if "PerDay" in str(violation.get("quotaId", "")):
                    return True
        return False

    def _retry_after(self, response: httpx.Response) -> float | None:
        for detail in self._details(response):
            if str(detail.get("@type", "")).endswith("google.rpc.RetryInfo"):
                return _parse_seconds(detail.get("retryDelay"))
        return super()._retry_after(response)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        model = f"models/{self.model}"
        for start in range(0, len(texts), self.MAX_BATCH):
            batch = texts[start : start + self.MAX_BATCH]
            data = self._request(
                f"{self.BASE_URL}/{model}:batchEmbedContents",
                {
                    "requests": [
                        {
                            "model": model,
                            "content": {"parts": [{"text": text}]},
                            "taskType": task_type,
                            "outputDimensionality": self.dim,
                        }
                        for text in batch
                    ]
                },
                units=len(batch),
            )
            embeddings = data.get("embeddings") or []
            if len(embeddings) != len(batch):
                raise EmbeddingError(
                    f"Gemini returned {len(embeddings)} embeddings for {len(batch)} texts."
                )
            vectors.extend(_l2_normalize(list(item["values"])) for item in embeddings)
        return vectors

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT") if texts else []

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class OpenAIEmbedder(_HTTPEmbedder):
    """OpenAI embeddings (``text-embedding-3-small`` is natively 1536-d)."""

    URL = "https://api.openai.com/v1/embeddings"
    provider = "openai"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {"model": self.model, "input": texts}
        # text-embedding-3-* support Matryoshka truncation via `dimensions`.
        if self.model.startswith("text-embedding-3"):
            payload["dimensions"] = self.dim
        data = self._request(self.URL, payload)
        items = sorted(data["data"], key=lambda item: item["index"])
        return [list(item["embedding"]) for item in items]


class VoyageEmbedder(_HTTPEmbedder):
    """Voyage AI embeddings, with distinct document/query input types."""

    URL = "https://api.voyageai.com/v1/embeddings"
    provider = "voyage"

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        data = self._request(
            self.URL,
            {
                "model": self.model,
                "input": texts,
                "input_type": input_type,
                "output_dimension": self.dim,
            },
        )
        items = sorted(data["data"], key=lambda item: item["index"])
        return [list(item["embedding"]) for item in items]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


def embedder_name(settings: Settings | None = None) -> str:
    """The ``name`` the configured embedder will have, without building it."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "hash":
        return HASH_EMBEDDER_NAME
    return f"{cfg.embedding_provider}:{cfg.resolved_embedding_model}"


def build_embedder(settings: Settings | None = None) -> Embedder:
    """Construct the embedder named by ``EMBEDDING_PROVIDER``."""
    cfg = settings or get_settings()
    model = cfg.resolved_embedding_model
    common: dict[str, Any] = {
        "dim": cfg.embedding_dim,
        "model": model,
        "max_attempts": cfg.embedding_max_attempts,
    }

    if cfg.embedding_provider == "hash":
        return HashingEmbedder(dim=cfg.embedding_dim)

    if cfg.embedding_provider == "gemini":
        if not cfg.gemini_api_key:
            raise EmbeddingConfigError(
                "EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY to be set."
            )
        return GeminiEmbedder(
            api_key=cfg.gemini_api_key,
            rate_limiter=shared_rate_limiter("gemini", cfg.gemini_requests_per_minute),
            **common,
        )

    if cfg.embedding_provider == "openai":
        if not cfg.openai_api_key:
            raise EmbeddingConfigError(
                "EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY to be set."
            )
        return OpenAIEmbedder(api_key=cfg.openai_api_key, **common)

    if cfg.embedding_provider == "voyage":
        if not cfg.voyage_api_key:
            raise EmbeddingConfigError(
                "EMBEDDING_PROVIDER=voyage requires VOYAGE_API_KEY to be set."
            )
        if cfg.embedding_dim not in (256, 512, 1024, 2048):
            raise EmbeddingConfigError(
                f"Voyage supports output dimensions 256/512/1024/2048, got {cfg.embedding_dim}. "
                "Set EMBEDDING_DIM accordingly and regenerate the migration."
            )
        return VoyageEmbedder(api_key=cfg.voyage_api_key, **common)

    raise EmbeddingConfigError(f"Unknown embedding provider: {cfg.embedding_provider!r}")


class LazyEmbedder:
    """The configured embedder, built (and its API key checked) on first use.

    ``name`` and ``dim`` come straight from settings, so code paths that never
    embed -- keyword-only search, health, CRUD reads -- work even when the
    provider is unconfigured. The first embed call raises
    :class:`EmbeddingConfigError` if it is, which the API maps to 503.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.dim = self._settings.embedding_dim
        self.name = embedder_name(self._settings)
        self._inner: Embedder | None = None

    def _get(self) -> Embedder:
        if self._inner is None:
            self._inner = build_embedder(self._settings)
        return self._inner

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._get().embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._get().embed_query(text)


def embed_in_batches(embedder: Embedder, texts: list[str], batch_size: int) -> list[list[float]]:
    """Embed ``texts`` in provider-friendly batches, preserving input order."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embedder.embed(texts[start : start + batch_size]))
    if len(vectors) != len(texts):
        raise EmbeddingError(
            f"Embedder returned {len(vectors)} vectors for {len(texts)} inputs."
        )
    return vectors
