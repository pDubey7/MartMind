"""Similarity search, citation metadata and chunking tests."""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import Settings
from app.models import Product, Supplier
from app.services.chunking import build_product_chunks
from app.services.embeddings import HashingEmbedder, build_embedder
from app.services.ingest import index_product
from app.services.retrieval import SearchFilters, search_chunks


@pytest.fixture
def catalog(db: Session, supplier: Supplier) -> Supplier:
    """Two suppliers with distinguishable products, fully indexed."""
    other = Supplier(name="Lumina LED Technologies", city="Noida", rating=4.2, verified=False)
    db.add(other)
    db.flush()

    rows = [
        Product(supplier_id=supplier.id, title="Chemical Process Pump PP Lined 7.5 HP",
                category="Industrial Pumps",
                description="Polypropylene lined pump for acid and alkali transfer.",
                specs={"power": "7.5 HP", "ph_range": "1-14"},
                price=Decimal("68000.00"), moq=1, source_url="https://example.invalid/1"),
        Product(supplier_id=other.id, title="LED High Bay Light 150W IP65",
                category="LED Lighting",
                description="UFO high bay for warehouse and factory shed lighting.",
                specs={"wattage": "150 W", "ip_rating": "IP65"},
                price=Decimal("4250.00"), moq=10, source_url="https://example.invalid/2"),
    ]
    db.add_all(rows)
    db.flush()
    embedder = HashingEmbedder(dim=1536)
    for row in rows:
        index_product(db, row, embedder=embedder)
    db.commit()
    return supplier


def test_search_attaches_full_citation(db: Session, catalog: Supplier) -> None:
    hits = search_chunks(db, "polypropylene lined acid transfer pump", limit=3,
                         embedder=HashingEmbedder(dim=1536))
    assert hits
    top = hits[0]
    assert "Pump" in top.citation.product_title

    # Everything needed to cite the claim is present.
    citation = top.citation
    assert citation.supplier_name == catalog.name
    assert citation.supplier_city == "Pithampur"
    assert citation.supplier_verified is True
    assert citation.supplier_rating == 4.5
    assert citation.price == Decimal("68000.00")
    assert citation.source_url == "https://example.invalid/1"
    assert citation.product_id and citation.supplier_id


def test_results_are_ordered_by_fused_score(db: Session, catalog: Supplier) -> None:
    hits = search_chunks(db, "warehouse high bay lighting", limit=6,
                         embedder=HashingEmbedder(dim=1536))
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    # similarity and distance stay consistent where a vector match exists.
    for hit in hits:
        if hit.distance is not None:
            assert hit.similarity is not None
            assert abs((1.0 - hit.distance) - hit.similarity) < 1e-9


def test_structured_filters(db: Session, catalog: Supplier) -> None:
    embedder = HashingEmbedder(dim=1536)

    def titles(filters: SearchFilters) -> set[str]:
        hits = search_chunks(db, "pump light", limit=10, embedder=embedder, filters=filters)
        return {hit.citation.product_title for hit in hits}

    pump, light = "Chemical Process Pump PP Lined 7.5 HP", "LED High Bay Light 150W IP65"
    assert titles(SearchFilters(category="led lighting")) == {light}  # case-insensitive
    assert titles(SearchFilters(verified_only=True)) == {pump}
    assert titles(SearchFilters(max_price=Decimal("5000"))) == {light}
    assert titles(SearchFilters(min_price=Decimal("5000"))) == {pump}
    assert titles(SearchFilters(city="noida")) == {light}
    assert titles(SearchFilters(supplier_id=catalog.id)) == {pump}
    assert titles(SearchFilters()) == {pump, light}


def test_search_endpoint(client: TestClient, catalog: Supplier) -> None:
    body = client.get("/search", params={"q": "acid transfer pump", "limit": 2}).json()
    assert body["query"] == "acid transfer pump"
    assert 1 <= len(body["hits"]) <= 2
    assert body["hits"][0]["citation"]["supplier_name"]
    assert body["hits"][0]["chunk_id"]


def test_search_requires_query(client: TestClient) -> None:
    assert client.get("/search", params={"q": ""}).status_code == 422


def test_reindex_is_idempotent(db: Session, catalog: Supplier) -> None:
    product = db.query(Product).first()
    assert product is not None
    embedder = HashingEmbedder(dim=1536)
    first = index_product(db, product, embedder=embedder)
    db.commit()
    second = index_product(db, product, embedder=embedder)
    db.commit()
    assert first == second
    assert len(product.chunks) == second


def test_chunking_covers_all_sections() -> None:
    chunks = build_product_chunks(
        title="Safety Harness", category="Safety Gear",
        description="Full body fall arrest harness. " * 60,
        specs={"standard": "EN 361", "capacity": "140 kg"},
        price=2450, moq=20, supplier_name="SafeGuard", supplier_city="Ludhiana",
    )
    sections = {chunk.section for chunk in chunks}
    assert sections == {"overview", "description", "specs"}
    # Long descriptions are windowed rather than truncated.
    assert sum(1 for c in chunks if c.section == "description") > 1
    # Every chunk names the product, so a retrieved chunk stands alone.
    assert all("Safety Harness" in chunk.content for chunk in chunks)


def test_product_with_no_text_still_yields_overview() -> None:
    chunks = build_product_chunks(
        title="Plain Widget", category="Machine Parts", description=None, specs={},
        price=None, moq=None, supplier_name="Acme",
    )
    assert len(chunks) == 1
    assert chunks[0].section == "overview"


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    embedder = HashingEmbedder(dim=1536)
    first = embedder.embed(["centrifugal pump"])[0]
    second = embedder.embed(["centrifugal pump"])[0]
    assert first == second
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9


def test_voyage_rejects_unsupported_dimension() -> None:
    settings = Settings(embedding_provider="voyage", embedding_dim=1536, voyage_api_key="k")
    with pytest.raises(Exception, match="256/512/1024/2048"):
        build_embedder(settings)
