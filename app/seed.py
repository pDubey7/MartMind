"""Populate the database with realistic Indian B2B catalog data.

Run as a script::

    uv run python -m app.seed          # insert if empty
    uv run python -m app.seed --reset  # wipe catalog tables first
    uv run python -m app.seed --reindex  # re-embed every product (e.g. new embedder)

or call ``POST /seed`` on the running API.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from decimal import Decimal
from urllib.parse import quote

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Product, ProductChunk, Supplier
from app.seed_data import PRODUCTS, SUPPLIERS
from app.services.embeddings import Embedder, build_embedder
from app.services.ingest import index_product, reindex_all

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SeedResult:
    """What a seed run wrote."""

    suppliers: int
    products: int
    chunks: int
    skipped: bool = False


def _placeholder_image(title: str, category: str) -> str:
    """Deterministic placeholder image URL for a listing."""
    label = quote(title[:40].replace(" ", "+"))
    return f"https://placehold.co/600x400/EEE/31343C?text={label}"


def _placeholder_source(index: int) -> str:
    return f"https://example-b2b.invalid/listing/{index:04d}"


def seed_database(
    db: Session, *, reset: bool = False, embedder: Embedder | None = None
) -> SeedResult:
    """Insert suppliers, products and their embeddings.

    Idempotent by default: if the catalog is already populated the run is skipped
    unless ``reset`` is set.
    """
    embedder = embedder or build_embedder()

    if reset:
        # product_chunk and product cascade from supplier, but delete explicitly
        # so the counts are unambiguous and the order is obvious.
        db.execute(delete(ProductChunk))
        db.execute(delete(Product))
        db.execute(delete(Supplier))
        db.commit()
        logger.info("Cleared existing catalog rows")
    elif (db.scalar(select(func.count()).select_from(Product)) or 0) > 0:
        logger.info("Catalog already populated; skipping seed (use --reset to overwrite)")
        return SeedResult(suppliers=0, products=0, chunks=0, skipped=True)

    by_name: dict[str, Supplier] = {}
    for supplier_row in SUPPLIERS:
        supplier = Supplier(
            name=supplier_row["name"],
            city=supplier_row["city"],
            gst_no=supplier_row["gst_no"],
            rating=supplier_row["rating"],
            verified=supplier_row["verified"],
        )
        db.add(supplier)
        by_name[supplier_row["name"]] = supplier
    db.flush()
    logger.info("Inserted %d suppliers", len(by_name))

    products: list[Product] = []
    for index, product_row in enumerate(PRODUCTS, start=1):
        owner = by_name[product_row["supplier"]]
        product = Product(
            supplier_id=owner.id,
            title=product_row["title"],
            category=product_row["category"],
            description=product_row["description"],
            specs=product_row["specs"],
            price=Decimal(str(product_row["price"])),
            moq=product_row["moq"],
            image_url=_placeholder_image(product_row["title"], product_row["category"]),
            source_url=_placeholder_source(index),
        )
        db.add(product)
        products.append(product)
    db.flush()
    logger.info("Inserted %d products; embedding chunks...", len(products))

    total_chunks = 0
    for product in products:
        total_chunks += index_product(db, product, embedder=embedder)

    db.commit()
    logger.info(
        "Seed complete: %d suppliers, %d products, %d chunks",
        len(by_name),
        len(products),
        total_chunks,
    )
    return SeedResult(suppliers=len(by_name), products=len(products), chunks=total_chunks)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Seed the MartMind catalog.")
    parser.add_argument(
        "--reset", action="store_true", help="Delete existing catalog rows before seeding."
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Re-chunk and re-embed every existing product with the configured embedder.",
    )
    args = parser.parse_args()

    if args.reindex:
        embedder = build_embedder()
        with SessionLocal() as db:
            total = reindex_all(db, embedder=embedder)
            db.commit()
        print(f"Re-embedded {total} chunks with {embedder.name}.")
        return 0

    with SessionLocal() as db:
        result = seed_database(db, reset=args.reset)

    if result.skipped:
        print("Database already populated - nothing to do. Re-run with --reset to overwrite.")
    else:
        print(
            f"Seeded {result.suppliers} suppliers, {result.products} products, "
            f"{result.chunks} embedded chunks."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
