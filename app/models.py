"""SQLAlchemy 2.0 ORM models for suppliers, products and RAG chunks."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.db import Base

EMBEDDING_DIM = get_settings().embedding_dim

#: Product.status values.
PUBLISHED = "published"
DRAFT = "draft"

#: Text-search configuration for keyword retrieval. Must match migration 0002.
TS_CONFIG = "english"


class Supplier(Base):
    """A seller listing products on the marketplace."""

    __tablename__ = "supplier"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    city: Mapped[str | None] = mapped_column(String(120), index=True)
    gst_no: Mapped[str | None] = mapped_column(String(20), unique=True)
    rating: Mapped[float | None] = mapped_column(Numeric(2, 1))
    verified: Mapped[bool] = mapped_column(default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    products: Mapped[list[Product]] = relationship(
        back_populates="supplier", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint(
            "rating IS NULL OR (rating >= 0 AND rating <= 5)", name="ck_supplier_rating"
        ),
    )


class Product(Base):
    """A product listing owned by a supplier."""

    __tablename__ = "product"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    supplier_id: Mapped[int] = mapped_column(
        ForeignKey("supplier.id", ondelete="CASCADE"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    category: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text)
    specs: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    price: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    moq: Mapped[int | None] = mapped_column(Integer)
    image_url: Mapped[str | None] = mapped_column(String(1000))
    source_url: Mapped[str | None] = mapped_column(String(1000))
    #: ``published`` products are indexed and searchable; ``draft`` products (low-
    #: confidence image ingestions) have no chunks until a reviewer approves them.
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=PUBLISHED, server_default=PUBLISHED, index=True
    )
    #: Why an ingested product was held for review (empty once published).
    review_reasons: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default="[]"
    )
    #: The vision model's self-reported confidence, for image-ingested products.
    extraction_confidence: Mapped[float | None] = mapped_column(Float)
    #: SHA-256 of the source image, so re-uploading it skips the vision call.
    image_sha256: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    supplier: Mapped[Supplier] = relationship(back_populates="products")
    chunks: Mapped[list[ProductChunk]] = relationship(
        back_populates="product", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint("price IS NULL OR price >= 0", name="ck_product_price"),
        CheckConstraint("moq IS NULL OR moq >= 1", name="ck_product_moq"),
        CheckConstraint("status IN ('draft', 'published')", name="ck_product_status"),
        Index("ix_product_category_id", "category", "id"),
        Index("ix_product_supplier_image", "supplier_id", "image_sha256"),
    )


class ProductChunk(Base):
    """A retrievable text chunk of a product, with its embedding.

    `product_id` is the trace back to the product (and via it, the supplier), so
    every retrieved chunk can be rendered as a citation. `embedding_model` records
    which vector space `embedding` lives in; `search_tsv` is a generated lexical
    index of `content` for keyword retrieval.
    """

    __tablename__ = "product_chunk"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("product.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    section: Mapped[str] = mapped_column(String(40), nullable=False, default="overview")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(100), nullable=False)
    search_tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(f"to_tsvector('{TS_CONFIG}', content)", persisted=True),
        deferred=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    product: Mapped[Product] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("uq_product_chunk_slot", "product_id", "chunk_index", unique=True),
        # Declared here as well as in migration 0001 so schemas built from the
        # models (the test suite) search through the same HNSW index as production.
        Index(
            "ix_product_chunk_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
        Index("ix_product_chunk_search_tsv", "search_tsv", postgresql_using="gin"),
    )
