"""Hybrid search: lexical tsvector + GIN index, and per-chunk embedding model.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Backfill for chunks written before the model was recorded. It matches no real
#: embedder, so those chunks drop out of vector search (and /health reports the
#: index as stale) until `POST /reindex` rewrites them.
UNKNOWN_MODEL = "unknown"


def upgrade() -> None:
    op.add_column(
        "product_chunk",
        sa.Column(
            "embedding_model", sa.String(length=100), nullable=False, server_default=UNKNOWN_MODEL
        ),
    )
    # The default only exists to backfill existing rows; new rows must say which
    # model embedded them.
    op.alter_column("product_chunk", "embedding_model", server_default=None)

    # A generated column can never drift from `content`, so no trigger and no
    # re-index step is needed to keep keyword search in sync.
    op.execute(
        "ALTER TABLE product_chunk ADD COLUMN search_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('english', content)) STORED"
    )
    op.create_index(
        "ix_product_chunk_search_tsv", "product_chunk", ["search_tsv"], postgresql_using="gin"
    )


def downgrade() -> None:
    op.drop_index("ix_product_chunk_search_tsv", table_name="product_chunk")
    op.drop_column("product_chunk", "search_tsv")
    op.drop_column("product_chunk", "embedding_model")
