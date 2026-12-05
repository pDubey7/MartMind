"""Image-ingestion review: product status, review reasons, confidence, image hash.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-05
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Existing products were created by people or the seed: they stay published.
    op.add_column(
        "product",
        sa.Column("status", sa.String(16), nullable=False, server_default="published"),
    )
    op.add_column(
        "product",
        sa.Column(
            "review_reasons",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
    )
    op.add_column("product", sa.Column("extraction_confidence", sa.Float(), nullable=True))
    op.add_column("product", sa.Column("image_sha256", sa.String(64), nullable=True))
    op.create_check_constraint(
        "ck_product_status", "product", "status IN ('draft', 'published')"
    )
    op.create_index("ix_product_status", "product", ["status"])
    op.create_index("ix_product_supplier_image", "product", ["supplier_id", "image_sha256"])


def downgrade() -> None:
    op.drop_index("ix_product_supplier_image", table_name="product")
    op.drop_index("ix_product_status", table_name="product")
    op.drop_constraint("ck_product_status", "product", type_="check")
    op.drop_column("product", "image_sha256")
    op.drop_column("product", "extraction_confidence")
    op.drop_column("product", "review_reasons")
    op.drop_column("product", "status")
