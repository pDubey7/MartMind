"""Disk caches so evaluation reruns cost no free-tier quota."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.services.embeddings import Embedder

#: Gitignored; delete it (or pass --refresh) to measure against the live API again.
CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class CachingEmbedder:
    """An :class:`Embedder` that stores query vectors on disk, keyed by model and text.

    Only ``embed_query`` is cached: the evaluation embeds queries; document vectors
    already live in ``product_chunk``. ``live_calls`` counts cache misses, so a run
    can report exactly how much quota it spent.
    """

    def __init__(self, inner: Embedder, directory: Path | None = None) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.directory = (directory or CACHE_DIR) / "embeddings"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.live_calls = 0

    def _path(self, text: str) -> Path:
        return self.directory / f"{_key(self.name, 'query', text)}.json"

    def embed_query(self, text: str) -> list[float]:
        path = self._path(text)
        if path.exists():
            vector: list[float] = json.loads(path.read_text())
            return vector
        vector = self.inner.embed_query(text)
        self.live_calls += 1
        path.write_text(json.dumps(vector))
        return vector

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed(texts)


class JsonCache:
    """A tiny keyed JSON store for expensive model outputs (vision extractions)."""

    def __init__(self, name: str, directory: Path | None = None) -> None:
        self.directory = (directory or CACHE_DIR) / name
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, *parts: str) -> Path:
        return self.directory / f"{_key(*parts)}.json"

    def get(self, *parts: str) -> Any | None:
        path = self._path(*parts)
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, value: Any, *parts: str) -> None:
        self._path(*parts).write_text(json.dumps(value, indent=1, default=str))
