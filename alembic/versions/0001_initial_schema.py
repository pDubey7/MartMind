"""Initial schema: supplier, product, product_chunk + pgvector index.

Revision ID: 0001
Revises:
Create Date: 2026-08-30
"""

from __future__ import annotations

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa

from alembic import op
from app.config import get_settings

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Must match `EMBEDDING_DIM`. Changing the provider to one with a different
#: native width means changing this and re-running the migration.
EMBEDDING_DIM = get_settings().embedding_dim


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "supplier",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("city", sa.String(length=120), nullable=True),
        sa.Column("gst_no", sa.String(length=20), nullable=True),
        sa.Column("rating", sa.Numeric(precision=2, scale=1), nullable=True),
        sa.Column("verified", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "rating IS NULL OR (rating >= 0 AND rating <= 5)", name="ck_supplier_rating"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("gst_no"),
    )
    op.create_index("ix_supplier_name", "supplier", ["name"])
    op.create_index("ix_supplier_city", "supplier", ["city"])
    op.create_index("ix_supplier_verified", "supplier", ["verified"])

    op.create_table(
        "product",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("supplier_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=500), nullable=False),
        sa.Column("category", sa.String(length=120), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column(
            "specs",
            sa.dialects.postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("price", sa.Numeric(precision=12, scale=2), nullable=True),
        sa.Column("moq", sa.Integer(), nullable=True),
        sa.Column("image_url", sa.String(length=1000), nullable=True),
        sa.Column("source_url", sa.String(length=1000), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("price IS NULL OR price >= 0", name="ck_product_price"),
        sa.CheckConstraint("moq IS NULL OR moq >= 1", name="ck_product_moq"),
        sa.ForeignKeyConstraint(["supplier_id"], ["supplier.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_product_supplier_id", "product", ["supplier_id"])
    op.create_index("ix_product_category", "product", ["category"])
    op.create_index("ix_product_category_id", "product", ["category", "id"])

    op.create_table(
        "product_chunk",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("product_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("section", sa.String(length=40), nullable=False, server_default="overview"),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.Vector(EMBEDDING_DIM), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["product_id"], ["product.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_product_chunk_product_id", "product_chunk", ["product_id"])
    op.create_index(
        "uq_product_chunk_slot", "product_chunk", ["product_id", "chunk_index"], unique=True
    )

    # HNSW over cosine distance: no training step (unlike ivfflat, which wants a
    # populated table before it can pick good lists) and better recall/latency.
    # Queries must order by `<=>` to use it.
    op.create_index(
        "ix_product_chunk_embedding_hnsw",
        "product_chunk",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )


def downgrade() -> None:
    op.drop_index("ix_product_chunk_embedding_hnsw", table_name="product_chunk")
    op.drop_table("product_chunk")
    op.drop_table("product")
    op.drop_table("supplier")
    op.execute("DROP EXTENSION IF EXISTS vector")
