"""RAG ingestion: product row -> chunks -> embeddings -> product_chunk."""

from __future__ import annotations

import logging
from decimal import Decimal

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Product, ProductChunk, Supplier
from app.schemas import ExtractedProduct
from app.services.chunking import build_product_chunks
from app.services.embeddings import Embedder, build_embedder, embed_in_batches

logger = logging.getLogger(__name__)


def index_product(db: Session, product: Product, *, embedder: Embedder | None = None) -> int:
    """(Re)build the chunk index for one product. Returns the chunk count.

    Existing chunks for the product are deleted first, so this is idempotent and
    safe to call after any product update.
    """
    settings = get_settings()
    embedder = embedder or build_embedder(settings)

    supplier = product.supplier or db.get(Supplier, product.supplier_id)
    if supplier is None:
        raise ValueError(f"Product {product.id} has no supplier to index against.")

    chunks = build_product_chunks(
        title=product.title,
        category=product.category,
        description=product.description,
        specs=product.specs,
        price=product.price,
        moq=product.moq,
        supplier_name=supplier.name,
        supplier_city=supplier.city,
    )
    if not chunks:
        return 0

    vectors = embed_in_batches(
        embedder, [chunk.content for chunk in chunks], settings.embedding_batch_size
    )

    db.execute(delete(ProductChunk).where(ProductChunk.product_id == product.id))
    db.flush()
    db.add_all(
        [
            ProductChunk(
                product_id=product.id,
                chunk_index=index,
                section=chunk.section,
                content=chunk.content,
                embedding=vector,
                embedding_model=embedder.name,
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
    )
    db.flush()
    logger.info("Indexed %d chunks for product %s", len(chunks), product.id)
    return len(chunks)


def reindex_all(db: Session, *, embedder: Embedder | None = None) -> int:
    """Rebuild the chunk index for every product. Returns total chunks written."""
    embedder = embedder or build_embedder()
    total = 0
    for product in db.scalars(select(Product)).all():
        total += index_product(db, product, embedder=embedder)
    return total


def create_product_from_extraction(
    db: Session,
    extraction: ExtractedProduct,
    *,
    supplier_id: int,
    image_url: str | None = None,
    source_url: str | None = None,
    embedder: Embedder | None = None,
) -> tuple[Product, int]:
    """Persist a vision extraction as a product and index it. Returns (product, chunks)."""
    supplier = db.get(Supplier, supplier_id)
    if supplier is None:
        raise ValueError(f"Supplier {supplier_id} does not exist.")

    price = (
        Decimal(str(round(extraction.suggested_price, 2)))
        if extraction.suggested_price is not None and extraction.suggested_price >= 0
        else None
    )

    product = Product(
        supplier_id=supplier_id,
        title=extraction.title.strip()[:500],
        category=(extraction.category.strip() or "Uncategorized")[:120],
        description=extraction.description.strip() or None,
        specs=dict(extraction.specs),
        price=price,
        moq=None,
        image_url=image_url,
        source_url=source_url,
    )
    db.add(product)
    db.flush()  # assign product.id before chunking
    db.refresh(product)

    chunk_count = index_product(db, product, embedder=embedder)
    return product, chunk_count
