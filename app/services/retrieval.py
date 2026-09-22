"""Cosine similarity search over product_chunk, with citation metadata joined in."""

from __future__ import annotations

from sqlalchemy import Select, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Product, ProductChunk, Supplier
from app.schemas import Citation, SearchHit
from app.services.embeddings import Embedder, build_embedder


def _base_query(query_vector: list[float]) -> Select[tuple[ProductChunk, Product, Supplier, float]]:
    """Chunks joined to their product and supplier, ordered by cosine distance.

    The distance expression is `<=>` (pgvector cosine distance), which is what the
    ivfflat/HNSW `vector_cosine_ops` index is built on -- ordering by it lets the
    planner use the index.
    """
    distance = ProductChunk.embedding.cosine_distance(query_vector).label("distance")
    return (
        select(ProductChunk, Product, Supplier, distance)
        .join(Product, ProductChunk.product_id == Product.id)
        .join(Supplier, Product.supplier_id == Supplier.id)
        .order_by(distance)
    )


def search_chunks(
    db: Session,
    query: str,
    *,
    limit: int = 10,
    category: str | None = None,
    verified_only: bool = False,
    embedder: Embedder | None = None,
) -> list[SearchHit]:
    """Retrieve the chunks most similar to ``query``, each with its citation.

    Every hit carries the product *and* supplier metadata needed to cite it, so a
    downstream answer can attribute each claim to a real listing.
    """
    embedder = embedder or build_embedder()
    query_vector = embedder.embed([query])[0]

    stmt = _base_query(query_vector)
    if category:
        stmt = stmt.where(Product.category.ilike(category))
    if verified_only:
        stmt = stmt.where(Supplier.verified.is_(True))
    stmt = stmt.limit(max(1, min(limit, get_settings().max_page_size)))

    hits: list[SearchHit] = []
    for chunk, product, supplier, distance in db.execute(stmt).all():
        hits.append(
            SearchHit(
                chunk_id=chunk.id,
                section=chunk.section,
                content=chunk.content,
                # pgvector cosine distance is 1 - cosine_similarity.
                score=1.0 - float(distance),
                distance=float(distance),
                citation=Citation(
                    product_id=product.id,
                    product_title=product.title,
                    category=product.category,
                    supplier_id=supplier.id,
                    supplier_name=supplier.name,
                    supplier_city=supplier.city,
                    supplier_verified=supplier.verified,
                    supplier_rating=float(supplier.rating) if supplier.rating is not None else None,
                    price=product.price,
                    moq=product.moq,
                    source_url=product.source_url,
                    image_url=product.image_url,
                ),
            )
        )
    return hits
