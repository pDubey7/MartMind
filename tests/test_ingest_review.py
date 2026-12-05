"""Phase 4: vision ingestion hardening.

Checks before the vision call (supplier, size, file signature, duplicates), the
taxonomy mapping, MOQ filling, the confidence-based draft/publish decision, the
draft review endpoints, and that drafts stay out of search, /ask and the agent.
The Gemini client is stubbed exactly as in ``test_vision_gemini``.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.genai import types as genai_types
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Product, ProductChunk, Supplier
from app.schemas import ExtractedProduct
from app.services import vision
from app.services.embeddings import HashingEmbedder
from app.services.ingest import plan_listing
from app.services.rag import load_sources
from app.services.taxonomy import CATEGORIES, CatalogCategory, map_category
from app.services.vision import GeminiExtraction, GeminiSpec, sniff_image_type

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000100ffff03000006000557bfabd400"
    "00000049454e44ae426082"
)
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 32
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + b"\x00" * 32
GIF = b"GIF89a" + b"\x00" * 32


def _extraction(**overrides: Any) -> GeminiExtraction:
    fields: dict[str, Any] = {
        "is_product_listing": True,
        "unclear_reason": None,
        "title": "Stainless Steel Centrifugal Pump 2 HP",
        "category": CatalogCategory.INDUSTRIAL_PUMPS,
        "description": "SS-304 monoblock pump for process water.",
        "specs": [GeminiSpec(name="power", value="2 HP")],
        "suggested_price": 14500.0,
        "moq": 5,
        "confidence": 0.93,
    }
    fields.update(overrides)
    return GeminiExtraction(**fields)


def _response(parsed: GeminiExtraction) -> SimpleNamespace:
    return SimpleNamespace(
        parsed=parsed,
        candidates=[SimpleNamespace(finish_reason=genai_types.FinishReason.STOP)],
        prompt_feedback=None,
        model_version="gemini-3.5-flash",
    )


class _Gemini:
    """Stub Gemini client: returns scripted extractions, counts calls."""

    def __init__(self, *parsed: GeminiExtraction) -> None:
        self.queue = list(parsed)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return _response(self.queue.pop(0))


@pytest.fixture
def gemini(monkeypatch: pytest.MonkeyPatch) -> _Gemini:
    monkeypatch.setattr(get_settings(), "vision_provider", "gemini")
    stub = _Gemini()
    monkeypatch.setattr(vision, "_build_gemini_client", lambda settings: stub)
    return stub


def _upload(
    client: TestClient, supplier_id: int, data: bytes = PNG, content_type: str = "image/png",
    **form: Any,
) -> Any:
    return client.post(
        "/ingest/from-image",
        files={"file": ("listing.png", io.BytesIO(data), content_type)},
        data={"supplier_id": str(supplier_id), **{k: str(v) for k, v in form.items()}},
    )


# --- Checks before the vision call ---------------------------------------------------


@pytest.mark.parametrize(
    ("data", "expected"),
    [(PNG, "image/png"), (JPEG, "image/jpeg"), (WEBP, "image/webp"), (GIF, "image/gif"),
     (b"%PDF-1.7 ...", None), (b"MZ\x90\x00", None), (b"<svg></svg>", None)],
)
def test_file_signature_sniffing(data: bytes, expected: str | None) -> None:
    assert sniff_image_type(data) == expected


def test_renamed_non_image_is_rejected_without_a_model_call(
    client: TestClient, supplier: Supplier, gemini: _Gemini
) -> None:
    response = _upload(client, supplier.id, data=b"%PDF-1.7 fake listing", content_type="image/png")
    assert response.status_code == 415
    assert "not a valid image" in response.json()["detail"]
    assert gemini.calls == []


def test_real_type_wins_over_the_declared_one(
    client: TestClient, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction())
    response = _upload(client, supplier.id, data=JPEG, content_type="image/png")
    assert response.status_code == 201, response.text
    image_part = gemini.calls[0]["contents"][0]
    assert image_part.inline_data.mime_type == "image/jpeg"


def test_oversized_upload_is_rejected_without_a_model_call(
    client: TestClient, supplier: Supplier, gemini: _Gemini, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "max_image_bytes", 64)
    response = _upload(client, supplier.id, data=PNG + b"\x00" * 100)
    assert response.status_code == 413
    assert "64 B" not in response.json()["detail"]
    assert gemini.calls == []


def test_unknown_supplier_is_rejected_without_a_model_call(
    client: TestClient, gemini: _Gemini
) -> None:
    assert _upload(client, 98765).status_code == 404
    assert gemini.calls == []


def test_duplicate_image_is_rejected_without_a_model_call(
    client: TestClient, db: Session, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction())
    first = _upload(client, supplier.id)
    assert first.status_code == 201
    second = _upload(client, supplier.id)
    assert second.status_code == 409
    assert f"product {first.json()['product']['id']}" in second.json()["detail"]
    assert len(gemini.calls) == 1

    other = Supplier(name="Other Supplier", city="Rajkot", verified=False)
    db.add(other)
    db.commit()
    gemini.queue.append(_extraction())
    assert _upload(client, other.id).status_code == 201  # same image, different supplier


# --- Taxonomy ----------------------------------------------------------------------


def test_gemini_schema_constrains_category_to_the_taxonomy(
    client: TestClient, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction())
    _upload(client, supplier.id)
    config = gemini.calls[0]["config"]
    assert config.response_schema is GeminiExtraction
    schema = GeminiExtraction.model_json_schema()
    enum = schema["$defs"]["CatalogCategory"]["enum"]
    assert enum == [*CATEGORIES, "Other"]
    assert "Other" in config.system_instruction and "Industrial Pumps" in config.system_instruction


@pytest.mark.parametrize(
    ("raw", "title", "category", "match"),
    [
        ("Industrial Pumps", "", "Industrial Pumps", "exact"),
        ("led lighting", "", "LED Lighting", "exact"),
        ("Industral Pumps", "", "Industrial Pumps", "fuzzy"),
        ("PPE", "", "Safety Gear", "synonym"),
        ("Corrugated boxes", "", "Packaging", "synonym"),
        ("Other", "Kevlar Gloves Level 5", "Safety Gear", "title"),
        ("Agriculture", "Rotavator Blade", None, None),
        ("Other", "Pump with LED light", None, None),  # ambiguous: two categories
        ("", "", None, None),
    ],
)
def test_map_category(raw: str, title: str, category: str | None, match: str | None) -> None:
    result = map_category(raw, title=title)
    assert (result.category, result.match) == (category, match)


def test_seed_catalog_uses_only_taxonomy_categories() -> None:
    from app.seed_data import PRODUCTS

    assert {p["category"] for p in PRODUCTS} <= set(CATEGORIES)


# --- Draft vs published, MOQ -------------------------------------------------------


def _plan(**fields: Any) -> Any:
    base: dict[str, Any] = {
        "is_product_listing": True, "title": "SS Centrifugal Pump 2 HP",
        "category": "Industrial Pumps", "confidence": 0.9,
    }
    return plan_listing(ExtractedProduct(**{**base, **fields}), settings=Settings())


def test_confident_mapped_extraction_is_published() -> None:
    plan = _plan()
    assert (plan.status, plan.reasons) == ("published", [])


def test_low_confidence_goes_to_draft() -> None:
    plan = _plan(confidence=0.55)
    assert plan.status == "draft"
    assert plan.reasons == ["model confidence 0.55 is below 0.80"]


def test_unmapped_or_guessed_category_goes_to_draft() -> None:
    unmapped = _plan(category="Agriculture", title="Rotavator Blade")
    assert unmapped.status == "draft" and unmapped.stored_category == "Uncategorized"
    assert "'Agriculture' is not in the catalog taxonomy" in unmapped.reasons[0]
    guessed = _plan(category="Other", title="Kevlar Gloves Level 5")
    assert guessed.status == "draft" and guessed.stored_category == "Safety Gear"
    assert "guessed from the title" in guessed.reasons[0]


def test_moq_priority_form_then_image_then_specs() -> None:
    specs = {"min_order_qty": "1,000 pcs", "material": "HDPE"}
    from_specs = _plan(specs=specs)
    assert (from_specs.moq, from_specs.moq_source) == (1000, "specs")
    assert from_specs.specs == {"material": "HDPE"}  # MOQ moved out of specs
    from_image = _plan(specs=specs, moq=50)
    assert (from_image.moq, from_image.moq_source) == (50, "image")
    assert "min_order_qty" not in from_image.specs
    from_form = plan_listing(
        ExtractedProduct(is_product_listing=True, title="x pump", category="Industrial Pumps",
                         confidence=0.9, moq=50),
        settings=Settings(), moq_override=12,
    )
    assert (from_form.moq, from_form.moq_source) == (12, "form")
    assert (_plan().moq, _plan().moq_source) == (None, None)


def test_published_ingestion_is_indexed_with_moq(
    client: TestClient, db: Session, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction())
    body = _upload(client, supplier.id).json()
    assert body["status"] == "published" and body["review_reasons"] == []
    assert body["category_mapping"] == {
        "raw": "Industrial Pumps", "category": "Industrial Pumps", "match": "exact"
    }
    assert body["product"]["moq"] == 5 and body["moq_source"] == "image"
    assert body["chunks_indexed"] >= 1
    assert body["product"]["extraction_confidence"] == pytest.approx(0.93)


def test_form_moq_overrides_the_image(
    client: TestClient, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction(moq=5))
    body = _upload(client, supplier.id, moq=40).json()
    assert body["product"]["moq"] == 40 and body["moq_source"] == "form"


def test_low_confidence_ingestion_is_a_draft_with_no_chunks(
    client: TestClient, db: Session, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction(confidence=0.6))
    body = _upload(client, supplier.id).json()
    assert body["status"] == "draft"
    assert body["review_reasons"] == ["model confidence 0.60 is below 0.80"]
    assert body["chunks_indexed"] == 0
    product_id = body["product"]["id"]
    assert db.scalars(select(ProductChunk).where(ProductChunk.product_id == product_id)).all() == []


# --- Drafts stay out of the catalog, search, /ask and the agent ---------------------


@pytest.fixture
def draft_id(client: TestClient, supplier: Supplier, gemini: _Gemini) -> int:
    gemini.queue.append(
        _extraction(category=CatalogCategory.OTHER, title="Rotavator Blade L-Type", moq=None,
                    specs=[GeminiSpec(name="moq", value="200 pieces")], confidence=0.7)
    )
    body = _upload(client, supplier.id).json()
    assert body["status"] == "draft"
    assert body["product"]["moq"] == 200 and body["moq_source"] == "specs"
    return int(body["product"]["id"])


def test_drafts_are_listed_for_review_only(
    client: TestClient, db: Session, supplier: Supplier, draft_id: int
) -> None:
    drafts = client.get("/ingest/drafts").json()
    assert drafts["total"] == 1
    item = drafts["items"][0]
    assert item["id"] == draft_id and item["status"] == "draft"
    assert item["category"] == "Uncategorized" and len(item["review_reasons"]) == 2
    assert client.get("/ingest/drafts", params={"supplier_id": supplier.id + 999}).json()[
        "total"
    ] == 0

    assert client.get("/products").json()["total"] == 0
    assert client.get("/products", params={"status": "draft"}).json()["total"] == 1
    assert "Uncategorized" not in client.get("/products/categories").json()
    assert load_sources(db, [draft_id]) == {}  # agent get_product / compare see nothing
    assert _search_ids(client, "rotavator blade") == []
    assert client.post(f"/products/{draft_id}/reindex").status_code == 409


def _search_ids(client: TestClient, query: str) -> list[int]:
    hits = client.get("/search", params={"q": query, "mode": "keyword"}).json()["hits"]
    return [hit["citation"]["product_id"] for hit in hits]


def test_search_excludes_drafts_even_if_they_had_chunks(
    client: TestClient, db: Session, draft_id: int
) -> None:
    from app.services.ingest import index_product

    draft = db.get(Product, draft_id)
    assert draft is not None
    index_product(db, draft, embedder=HashingEmbedder(dim=1536))
    db.commit()  # simulate a stray chunk; the status filter must still hide it
    assert _search_ids(client, "rotavator blade") == []


def test_approving_a_draft_requires_a_taxonomy_category(
    client: TestClient, draft_id: int
) -> None:
    refused = client.post(f"/ingest/drafts/{draft_id}/approve")
    assert refused.status_code == 422
    assert "Uncategorized" in refused.json()["detail"]
    bad = client.post(f"/ingest/drafts/{draft_id}/approve", json={"category": "Agriculture"})
    assert bad.status_code == 422
    assert client.get("/ingest/drafts").json()["total"] == 1  # still a draft


def test_approving_a_draft_publishes_and_indexes_it(
    client: TestClient, db: Session, draft_id: int
) -> None:
    response = client.post(
        f"/ingest/drafts/{draft_id}/approve",
        json={"category": "machine parts", "title": "Rotavator Blade L-Type (Boron Steel)",
              "price": "85.50"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    product = body["product"]
    assert product["status"] == "published" and product["review_reasons"] == []
    assert product["category"] == "Machine Parts"  # canonical spelling
    assert product["title"] == "Rotavator Blade L-Type (Boron Steel)"
    assert product["moq"] == 200
    assert body["chunks_indexed"] >= 1
    assert client.get("/ingest/drafts").json()["total"] == 0
    assert client.get("/products").json()["total"] == 1
    assert set(load_sources(db, [draft_id])) == {draft_id}
    assert _search_ids(client, "rotavator blade") == [draft_id]
    assert client.post(f"/ingest/drafts/{draft_id}/approve").status_code == 404


def test_rejecting_a_draft_deletes_it(client: TestClient, db: Session, draft_id: int) -> None:
    assert client.delete(f"/ingest/drafts/{draft_id}").status_code == 204
    assert db.get(Product, draft_id) is None
    assert client.delete(f"/ingest/drafts/{draft_id}").status_code == 404


def test_published_products_cannot_be_approved_or_rejected_as_drafts(
    client: TestClient, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue.append(_extraction())
    product_id = _upload(client, supplier.id).json()["product"]["id"]
    assert client.post(f"/ingest/drafts/{product_id}/approve").status_code == 404
    assert client.delete(f"/ingest/drafts/{product_id}").status_code == 404


def test_reindex_all_skips_drafts(db: Session, supplier: Supplier) -> None:
    from app.services.ingest import reindex_all

    db.add_all([
        Product(supplier_id=supplier.id, title="Published pump", category="Industrial Pumps"),
        Product(supplier_id=supplier.id, title="Draft pump", category="Industrial Pumps",
                status="draft"),
    ])
    db.flush()
    reindex_all(db, embedder=HashingEmbedder(dim=1536))
    indexed = {
        row.title for row in db.scalars(
            select(Product).join(ProductChunk, ProductChunk.product_id == Product.id)
        )
    }
    assert indexed == {"Published pump"}


def test_taxonomy_endpoint(client: TestClient) -> None:
    assert client.get("/ingest/categories").json() == list(CATEGORIES)
