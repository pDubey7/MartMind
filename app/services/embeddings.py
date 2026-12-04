"""Pluggable text-embedding providers.

Anthropic does not serve an embeddings endpoint, so embeddings come from a
separate provider behind the :class:`Embedder` protocol. Three are shipped:

``openai`` *(default)*
    ``text-embedding-3-small``, which is natively 1536-dimensional and therefore
    matches the ``VECTOR(1536)`` column without truncation.
``voyage``
    Voyage AI, Anthropic's recommended embeddings partner. Voyage models are
    Matryoshka-trained and emit 256/512/1024/2048 dimensions -- *not* 1536 -- so
    selecting this provider also requires setting ``EMBEDDING_DIM`` to a
    supported value and regenerating the migration.
``hash``
    A deterministic, dependency-free local embedder used by the test suite. It
    captures lexical overlap only -- no meaning -- so it is never the default.

Every embedder has a ``name`` (``provider:model``) that is stored on each chunk.
Vectors from different models live in different spaces and must never be
compared, so retrieval only matches chunks written by the active embedder.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol, cast, runtime_checkable

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import Settings, get_settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")


#: Stored on chunks written by :class:`HashingEmbedder`.
HASH_EMBEDDER_NAME = "hash:v1"


class EmbeddingError(RuntimeError):
    """Raised when an embedding provider cannot produce vectors (upstream failure)."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when the embedder is misconfigured, e.g. a missing API key."""


@runtime_checkable
class Embedder(Protocol):
    """Turns text into fixed-width unit vectors."""

    dim: int
    #: ``provider:model`` -- identifies the vector space a chunk was embedded in.
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, returning one vector per input, in order."""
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


class _HTTPEmbedder:
    """Shared retry/transport behaviour for hosted embedding APIs."""

    provider: str = ""

    def __init__(self, *, dim: int, model: str, api_key: str, timeout: float = 60.0) -> None:
        self.dim = dim
        self.model = model
        self.name = f"{self.provider}:{model}"
        self._api_key = api_key
        self._timeout = timeout

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self._timeout) as client:
            response = client.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            # A rejected key is a deployment problem (503), not an upstream outage.
            if response.status_code in (401, 403):
                raise EmbeddingConfigError(
                    f"Embedding provider {self.provider!r} rejected the API key "
                    f"({response.status_code}). Check the configured key."
                )
            # 4xx other than 429 are permanent - do not burn retries on them.
            if response.status_code >= 400 and not (
                response.status_code == 429 or response.status_code >= 500
            ):
                raise EmbeddingError(
                    f"Embedding provider rejected the request "
                    f"({response.status_code}): {response.text[:300]}"
                )
            response.raise_for_status()
            return cast(dict[str, Any], response.json())

    def _request(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with retries; transport/5xx failures surface as :class:`EmbeddingError`."""
        try:
            return self._post(url, payload)
        except httpx.HTTPError as exc:
            raise EmbeddingError(
                f"Embedding provider {self.provider!r} is unavailable: {type(exc).__name__}"
            ) from exc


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
    """Voyage AI embeddings - Anthropic's recommended embeddings partner."""

    URL = "https://api.voyageai.com/v1/embeddings"
    provider = "voyage"

    def __init__(self, *, dim: int, model: str, api_key: str, input_type: str = "document") -> None:
        super().__init__(dim=dim, model=model, api_key=api_key)
        self.input_type = input_type

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = self._request(
            self.URL,
            {
                "model": self.model,
                "input": texts,
                "input_type": self.input_type,
                "output_dimension": self.dim,
            },
        )
        items = sorted(data["data"], key=lambda item: item["index"])
        return [list(item["embedding"]) for item in items]


def embedder_name(settings: Settings | None = None) -> str:
    """The ``name`` the configured embedder will have, without building it."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "hash":
        return HASH_EMBEDDER_NAME
    return f"{cfg.embedding_provider}:{cfg.embedding_model}"


def build_embedder(settings: Settings | None = None) -> Embedder:
    """Construct the embedder named by ``EMBEDDING_PROVIDER``."""
    cfg = settings or get_settings()

    if cfg.embedding_provider == "hash":
        return HashingEmbedder(dim=cfg.embedding_dim)

    if cfg.embedding_provider == "openai":
        if not cfg.openai_api_key:
            raise EmbeddingConfigError(
                "EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY to be set."
            )
        return OpenAIEmbedder(
            dim=cfg.embedding_dim, model=cfg.embedding_model, api_key=cfg.openai_api_key
        )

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
        return VoyageEmbedder(
            dim=cfg.embedding_dim, model=cfg.embedding_model, api_key=cfg.voyage_api_key
        )

    raise EmbeddingConfigError(f"Unknown embedding provider: {cfg.embedding_provider!r}")


class LazyEmbedder:
    """The configured embedder, built (and its API key checked) on first use.

    ``name`` and ``dim`` come straight from settings, so code paths that never
    embed -- keyword-only search, health, CRUD reads -- work even when the
    provider is unconfigured. The first :meth:`embed` call raises
    :class:`EmbeddingConfigError` if it is, which the API maps to 503.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.dim = self._settings.embedding_dim
        self.name = embedder_name(self._settings)
        self._inner: Embedder | None = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._inner is None:
            self._inner = build_embedder(self._settings)
        return self._inner.embed(texts)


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
