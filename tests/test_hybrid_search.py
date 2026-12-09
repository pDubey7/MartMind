"""Hybrid retrieval (vector + keyword, RRF), product-level dedupe and error mapping."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.deps import get_embedder
from app.main import app
from app.models import Product, ProductChunk, Supplier
from app.services.embeddings import (
    EmbeddingConfigError,
    EmbeddingError,
    HashingEmbedder,
    LazyEmbedder,
    OpenAIEmbedder,
)
from app.services.ingest import index_product
from app.services.retrieval import reciprocal_rank_fusion, search_chunks

EMBEDDER = HashingEmbedder(dim=1536)


@pytest.fixture
def catalog(db: Session, supplier: Supplier) -> list[Product]:
    rows = [
        Product(supplier_id=supplier.id, title="Chemical Process Pump PP Lined 7.5 HP",
                category="Industrial Pumps",
                description="Polypropylene lined pump for acid and alkali transfer. " * 30,
                specs={"power": "7.5 HP", "impeller": "PP", "ph_range": "1-14"},
                price=Decimal("68000.00"), moq=1),
        Product(supplier_id=supplier.id, title="Monoblock Water Pump 1 HP",
                category="Industrial Pumps",
                description="Domestic and light industrial clean water pump.",
                specs={"power": "1 HP", "head": "30 m"}, price=Decimal("5400.00"), moq=5),
        Product(supplier_id=supplier.id, title="LED High Bay Light 150W",
                category="LED Lighting",
                description="UFO high bay for warehouse sheds. Rated IP65 dust and water proof.",
                specs={"wattage": "150 W"}, price=Decimal("4250.00"), moq=10),
    ]
    db.add_all(rows)
    db.flush()
    for row in rows:
        index_product(db, row, embedder=EMBEDDER)
    db.commit()
    return rows


# --- Reciprocal rank fusion ---------------------------------------------------


def test_rrf_scores_match_formula() -> None:
    fused = reciprocal_rank_fusion([[10, 20, 30], [20, 40]], k=60)
    assert fused[20] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[10] == pytest.approx(1 / 61)
    assert fused[40] == pytest.approx(1 / 62)
    # Found by both retrievers beats found once, even at rank 1.
    assert max(fused, key=lambda key: fused[key]) == 20


def test_rrf_handles_empty_lists() -> None:
    assert reciprocal_rank_fusion([[], []]) == {}


def test_weighted_rrf_scales_each_list() -> None:
    fused = reciprocal_rank_fusion([[10, 20], [20, 30]], k=60, weights=[1.0, 0.5])
    assert fused[10] == pytest.approx(1 / 61)
    assert fused[20] == pytest.approx(1 / 62 + 0.5 / 61)
    assert fused[30] == pytest.approx(0.5 / 62)
    # A zero weight reduces fusion to the first list alone.
    zero = reciprocal_rank_fusion([[10, 20], [30]], weights=[1.0, 0.0])
    assert sorted(zero, key=lambda key: -zero[key])[:2] == [10, 20] and zero[30] == 0.0


def test_weighted_rrf_needs_one_weight_per_list() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


# --- Retrieval ----------------------------------------------------------------


def test_results_are_deduplicated_to_products(db: Session, catalog: list[Product]) -> None:
    # The acid pump has many chunks that all mention "pump"; each product appears once.
    hits = search_chunks(db, "pump", limit=10, embedder=EMBEDDER)
    product_ids = [hit.citation.product_id for hit in hits]
    assert len(product_ids) == len(set(product_ids))
    assert db.query(ProductChunk).filter_by(product_id=catalog[0].id).count() > 2


def test_dedupe_still_fills_limit(db: Session, catalog: list[Product]) -> None:
    # Over-fetch means two distinct products come back even though one product
    # alone owns most of the top-ranked chunks.
    hits = search_chunks(db, "polypropylene pump acid", limit=2, embedder=EMBEDDER)
    assert len({hit.citation.product_id for hit in hits}) == 2


def test_keyword_mode_matches_exact_terms(db: Session, catalog: list[Product]) -> None:
    hits = search_chunks(db, "IP65", limit=5, mode="keyword")
    assert [hit.citation.product_title for hit in hits] == ["LED High Bay Light 150W"]
    top = hits[0]
    assert top.keyword_rank == 1 and top.keyword_score and top.keyword_score > 0
    assert top.vector_rank is None and top.similarity is None


def test_keyword_search_tolerates_conversational_queries(
    db: Session, catalog: list[Product]
) -> None:
    # An AND of every lexeme would match nothing; lexemes are OR-ed instead.
    hits = search_chunks(db, "need a lining for acid in my plant", limit=5, mode="keyword")
    assert hits and hits[0].citation.product_id == catalog[0].id


def test_stopword_only_query_returns_no_keyword_hits(
    db: Session, catalog: list[Product]
) -> None:
    assert search_chunks(db, "the and of", limit=5, mode="keyword") == []


def test_vector_mode_reports_similarity(db: Session, catalog: list[Product]) -> None:
    hits = search_chunks(db, "warehouse high bay", limit=3, mode="vector", embedder=EMBEDDER)
    assert hits and all(hit.vector_rank is not None for hit in hits)
    assert all(hit.keyword_rank is None for hit in hits)


def test_hybrid_reports_both_ranks(db: Session, catalog: list[Product]) -> None:
    top = search_chunks(db, "warehouse high bay light", limit=1, embedder=EMBEDDER)[0]
    assert top.citation.product_title == "LED High Bay Light 150W"
    assert top.vector_rank is not None and top.keyword_rank is not None


def test_vector_search_ignores_other_embedding_models(
    db: Session, catalog: list[Product]
) -> None:
    """Vectors from another model live in another space and must not be compared."""
    light = catalog[2]
    db.execute(
        update(ProductChunk)
        .where(ProductChunk.product_id == light.id)
        .values(embedding_model="openai:text-embedding-3-small")
    )
    db.commit()
    vector_ids = {
        hit.citation.product_id
        for hit in search_chunks(db, "warehouse high bay", limit=10, mode="vector",
                                 embedder=EMBEDDER)
    }
    assert light.id not in vector_ids
    # Keyword search does not depend on the vector space, so it still finds it --
    # but reports no cosine distance for a chunk from a foreign space.
    hybrid = search_chunks(db, "warehouse high bay", limit=10, embedder=EMBEDDER)
    light_hit = next(hit for hit in hybrid if hit.citation.product_id == light.id)
    assert light_hit.distance is None and light_hit.keyword_rank is not None


def test_keyword_floor_applies_to_hybrid_only(
    db: Session, catalog: list[Product], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Weak keyword matches are dropped from hybrid fusion, never from keyword mode."""
    monkeypatch.setattr(get_settings(), "hybrid_keyword_min_rank", 10.0)  # above any ts_rank
    hybrid = search_chunks(db, "IP65", limit=10, embedder=EMBEDDER)
    assert hybrid and all(hit.keyword_rank is None for hit in hybrid)
    keyword = search_chunks(db, "IP65", limit=5, mode="keyword")
    assert keyword and keyword[0].keyword_rank == 1


def test_chunks_record_their_embedding_model(db: Session, catalog: list[Product]) -> None:
    models = {chunk.embedding_model for chunk in db.query(ProductChunk)}
    assert models == {"hash:v1"}


# --- API ------------------------------------------------------------------------


def test_search_endpoint_modes(client: TestClient, catalog: list[Product]) -> None:
    for mode in ("hybrid", "vector", "keyword"):
        body = client.get("/search", params={"q": "pump", "mode": mode}).json()
        assert body["mode"] == mode
        ids = [hit["citation"]["product_id"] for hit in body["hits"]]
        assert ids and len(ids) == len(set(ids))
    assert client.get("/search", params={"q": "pump", "mode": "bm25"}).status_code == 422


def test_search_endpoint_filters(client: TestClient, catalog: list[Product]) -> None:
    body = client.get(
        "/search", params={"q": "pump", "min_price": "6000", "city": "pithampur"}
    ).json()
    assert [hit["citation"]["product_title"] for hit in body["hits"]] == [
        "Chemical Process Pump PP Lined 7.5 HP"
    ]


def test_page_size_limit_comes_from_settings(client: TestClient) -> None:
    maximum = get_settings().max_page_size
    assert client.get("/products", params={"limit": maximum}).status_code == 200
    assert client.get("/products", params={"limit": maximum + 1}).status_code == 422
    assert client.get("/search", params={"q": "x", "limit": maximum + 1}).status_code == 422


def test_health_reports_index_staleness(
    client: TestClient, db: Session, catalog: list[Product]
) -> None:
    index = client.get("/health").json()["index"]
    assert index["models"] == {"hash:v1": db.query(ProductChunk).count()}
    # The app is configured for hash in tests, so nothing is stale yet.
    assert index["stale"] is (get_settings().embedding_provider != "hash")


def test_missing_embedding_key_returns_503(client: TestClient) -> None:
    unconfigured = Settings(embedding_provider="openai", openai_api_key=None)
    app.dependency_overrides[get_embedder] = lambda: LazyEmbedder(unconfigured)
    response = client.get("/search", params={"q": "pump"})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_embedding_outage_returns_502(client: TestClient) -> None:
    class _Down:
        dim, name = 1536, "openai:text-embedding-3-small"

        def embed(self, texts: list[str]) -> list[list[float]]:
            raise EmbeddingError("provider unavailable")

        def embed_query(self, text: str) -> list[float]:
            raise EmbeddingError("provider unavailable")

    app.dependency_overrides[get_embedder] = lambda: _Down()
    assert client.get("/search", params={"q": "pump"}).status_code == 502


def test_keyword_mode_works_without_an_embedding_key(
    client: TestClient, catalog: list[Product]
) -> None:
    unconfigured = Settings(embedding_provider="openai", openai_api_key=None)
    app.dependency_overrides[get_embedder] = lambda: LazyEmbedder(unconfigured)
    response = client.get("/search", params={"q": "pump", "mode": "keyword"})
    assert response.status_code == 200
    assert response.json()["hits"]
    assert client.get("/search", params={"q": "pump"}).status_code == 503


def test_default_dependency_is_lazy() -> None:
    embedder = get_embedder()
    assert isinstance(embedder, LazyEmbedder)
    assert embedder.name == "hash:v1"  # tests run with EMBEDDING_PROVIDER=hash
    assert len(embedder.embed(["pump"])[0]) == 1536


# --- OpenAI embedder (HTTP stubbed) --------------------------------------------


def _mock_openai(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real_client = httpx.Client

    def client_factory(**kwargs: Any) -> httpx.Client:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)


def test_openai_default_model_is_text_embedding_3_small() -> None:
    settings = Settings(embedding_provider="openai", embedding_model=None)
    assert settings.resolved_embedding_model == "text-embedding-3-small"


def test_openai_embedder_request_and_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        # Out of order on purpose: the embedder must sort by `index`.
        return httpx.Response(200, json={"data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]})

    _mock_openai(monkeypatch, handler)
    embedder = OpenAIEmbedder(dim=2, model="text-embedding-3-small", api_key="sk-test")
    assert embedder.embed(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]
    assert seen["body"] == {"model": "text-embedding-3-small", "input": ["a", "b"],
                            "dimensions": 2}
    assert seen["auth"] == "Bearer sk-test"
    assert embedder.name == "openai:text-embedding-3-small"


def test_openai_rejected_key_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_openai(monkeypatch, lambda request: httpx.Response(401, json={"error": "bad key"}))
    embedder = OpenAIEmbedder(dim=2, model="text-embedding-3-small", api_key="sk-bad")
    with pytest.raises(EmbeddingConfigError):
        embedder.embed(["a"])


def test_openai_transport_failure_is_an_embedding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = OpenAIEmbedder(dim=2, model="text-embedding-3-small", api_key="sk-test")

    def down(url: str, payload: dict[str, Any], units: int = 1) -> dict[str, Any]:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(embedder, "_post", down)
    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed(["a"])
    assert not isinstance(excinfo.value, EmbeddingConfigError)
