"""Test fixtures: an isolated Postgres schema and a FastAPI client."""

from __future__ import annotations

import os
from collections.abc import Iterator

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://martmind:martmind@localhost:5434/martmind_test"
)
os.environ.setdefault("EMBEDDING_PROVIDER", "hash")
os.environ.setdefault("EMBEDDING_DIM", "1536")
# Never let the suite reach a real provider with keys from a developer's .env:
# real environment variables take precedence over .env, and an empty key counts
# as "not configured". Tests that need a key pass one explicitly to Settings.
for _key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "VOYAGE_API_KEY",
             "ANTHROPIC_API_KEY"):
    os.environ[_key] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.db import Base, SessionLocal, engine  # noqa: E402
from app.deps import get_embedder  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Product, ProductChunk, Supplier  # noqa: E402,F401
from app.services.embeddings import HashingEmbedder  # noqa: E402


def _ensure_test_database() -> None:
    """Create the test database if it does not exist yet."""
    # NOTE: str(engine.url) masks the password as "***" - use the URL object.
    url = engine.url
    admin_url = url.set(database="postgres")
    admin = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session", autouse=True)
def _schema() -> Iterator[None]:
    """Build the schema once for the test session."""
    _ensure_test_database()
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture(autouse=True)
def _clean_tables() -> Iterator[None]:
    """Truncate catalog tables between tests."""
    yield
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE product_chunk, product, supplier RESTART IDENTITY CASCADE"))


@pytest.fixture
def db() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_embedder] = lambda: HashingEmbedder(dim=1536)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def supplier(db: Session) -> Supplier:
    row = Supplier(
        name="Shakti Flow Systems Pvt Ltd",
        city="Pithampur",
        gst_no="23AABCS1429P1ZQ",
        rating=4.5,
        verified=True,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row
