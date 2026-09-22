"""Seed script tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models import Product, ProductChunk, Supplier
from app.seed import seed_database
from app.seed_data import PRODUCTS, SUPPLIERS
from app.services.embeddings import HashingEmbedder


def test_seed_populates_and_embeds(db: Session) -> None:
    result = seed_database(db, embedder=HashingEmbedder(dim=1536))

    assert result.suppliers == len(SUPPLIERS)
    assert result.products == len(PRODUCTS)
    assert result.chunks > result.products  # every product yields multiple chunks
    assert db.query(Supplier).count() == len(SUPPLIERS)
    assert db.query(Product).count() == len(PRODUCTS)
    assert db.query(ProductChunk).count() == result.chunks

    # Six-plus categories, as required.
    categories = {row.category for row in db.query(Product).all()}
    assert len(categories) >= 6

    # Every product carries a placeholder image and a source URL for citations.
    assert all(row.image_url and row.source_url for row in db.query(Product).all())
    # Every chunk is embedded at the configured width.
    assert all(len(chunk.embedding) == 1536 for chunk in db.query(ProductChunk).all())


def test_seed_is_idempotent(db: Session) -> None:
    seed_database(db, embedder=HashingEmbedder(dim=1536))
    again = seed_database(db, embedder=HashingEmbedder(dim=1536))
    assert again.skipped is True
    assert db.query(Product).count() == len(PRODUCTS)


def test_seed_reset_replaces_catalog(db: Session) -> None:
    seed_database(db, embedder=HashingEmbedder(dim=1536))
    result = seed_database(db, reset=True, embedder=HashingEmbedder(dim=1536))
    assert result.skipped is False
    assert db.query(Product).count() == len(PRODUCTS)


def test_seed_endpoint(client: TestClient) -> None:
    body = client.post("/seed").json()
    assert body["products"] == len(PRODUCTS)
    assert body["skipped"] is False

    # Seeded data is immediately searchable with citations attached.
    hits = client.get("/search", params={"q": "safety helmet for construction site"}).json()
    assert hits["hits"]
    assert hits["hits"][0]["citation"]["supplier_name"]
