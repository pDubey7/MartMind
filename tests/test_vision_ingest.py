"""Vision ingestion tests.

The Anthropic client is stubbed so the full endpoint path -- schema enforcement,
error mapping, product creation and embedding -- is exercised without network access.
"""

from __future__ import annotations

import io
from typing import Any, cast

import anthropic
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Product, ProductChunk, Supplier
from app.schemas import ExtractedProduct
from app.services import vision

PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000100ffff03000006000557bfabd400"
    "00000049454e44ae426082"
)


class _StubResponse:
    def __init__(self, parsed: ExtractedProduct | None, stop_reason: str = "end_turn") -> None:
        self.parsed_output = parsed
        self.stop_reason = stop_reason
        self.stop_details = None
        self.model = "claude-opus-5"


@pytest.fixture(autouse=True)
def _claude_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests exercise the Claude extractor; Gemini has its own module."""
    monkeypatch.setattr(get_settings(), "vision_provider", "anthropic")


def _install_stub(monkeypatch: pytest.MonkeyPatch, response: Any) -> dict[str, Any]:
    """Patch the SDK client so `parse` returns `response`; capture the request."""
    captured: dict[str, Any] = {}

    class _Messages:
        def parse(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            if isinstance(response, Exception):
                raise response
            return response

    class _Beta:
        messages = _Messages()

    class _Client:
        beta = _Beta()

    monkeypatch.setattr(vision, "_build_client", lambda settings: _Client())
    return captured


def _upload(client: TestClient, supplier_id: int, **form: Any) -> Any:
    return client.post(
        "/ingest/from-image",
        files={"file": ("listing.png", io.BytesIO(PNG_1PX), "image/png")},
        data={"supplier_id": str(supplier_id), **form},
    )


def test_image_becomes_saved_embedded_product(
    client: TestClient, db: Session, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    extraction = ExtractedProduct(
        is_product_listing=True,
        title="Stainless Steel Centrifugal Pump 5 HP",
        category="Industrial Pumps",
        description="SS-304 monoblock pump for process water transfer.",
        specs={"power": "5 HP", "material": "SS-304", "outlet_size": "2 inch"},
        suggested_price=24500.0,
        confidence=0.88,
    )
    captured = _install_stub(monkeypatch, _StubResponse(extraction))

    response = _upload(client, supplier.id, hint="industrial pump listing")
    assert response.status_code == 201, response.text
    body = response.json()

    # The product was persisted with the extracted attributes.
    assert body["product"]["title"] == extraction.title
    assert body["product"]["specs"]["material"] == "SS-304"
    assert float(body["product"]["price"]) == 24500.0
    assert body["product"]["supplier"]["name"] == supplier.name
    assert body["chunks_indexed"] >= 2

    # And it was embedded, so it is immediately retrievable.
    chunks = db.query(ProductChunk).filter_by(product_id=body["product"]["id"]).all()
    assert len(chunks) == body["chunks_indexed"]
    assert all(len(chunk.embedding) == 1536 for chunk in chunks)

    # The schema was enforced structurally, not by parsing free text.
    assert captured["output_format"] is ExtractedProduct
    assert captured["model"] == "claude-opus-5"
    assert captured["fallbacks"] == "default"
    assert vision.FALLBACK_BETA in captured["betas"]
    # The image was sent as a base64 image block, with the hint as text.
    content = captured["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"
    assert "industrial pump listing" in content[1]["text"]


def test_unclear_image_returns_422_and_saves_nothing(
    client: TestClient, db: Session, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub(
        monkeypatch,
        _StubResponse(
            ExtractedProduct(
                is_product_listing=False,
                unclear_reason="The photo is too blurry to identify a product.",
                confidence=0.1,
            )
        ),
    )
    response = _upload(client, supplier.id)
    assert response.status_code == 422
    assert "too blurry" in response.json()["detail"]
    assert db.query(Product).count() == 0


def test_model_refusal_returns_422(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub(monkeypatch, _StubResponse(None, stop_reason="refusal"))
    response = _upload(client, supplier.id)
    assert response.status_code == 422
    assert "declined" in response.json()["detail"]


def test_missing_structured_output_returns_502(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub(monkeypatch, _StubResponse(None))
    assert _upload(client, supplier.id).status_code == 502


def test_unsupported_media_type_rejected_before_llm_call(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = _install_stub(monkeypatch, _StubResponse(None))
    response = client.post(
        "/ingest/from-image",
        files={"file": ("sheet.pdf", io.BytesIO(b"%PDF-1.4"), "application/pdf")},
        data={"supplier_id": str(supplier.id)},
    )
    assert response.status_code == 415
    assert called == {}  # never reached the model


def test_empty_upload_rejected(client: TestClient, supplier: Supplier) -> None:
    response = client.post(
        "/ingest/from-image",
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
        data={"supplier_id": str(supplier.id)},
    )
    assert response.status_code == 400


def test_oversized_image_rejected(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(get_settings(), "max_image_bytes", 10, raising=False)
    response = _upload(client, supplier.id)
    assert response.status_code == 413


def test_unknown_supplier_returns_404_before_llm_call(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _install_stub(
        monkeypatch,
        _StubResponse(
            ExtractedProduct(is_product_listing=True, title="Pump", category="Industrial Pumps")
        ),
    )
    response = _upload(client, 4242)
    assert response.status_code == 404
    assert "Supplier 4242" in response.json()["detail"]
    assert captured == {}  # never reached the model


def test_upstream_rate_limit_maps_to_429(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = anthropic.RateLimitError(
        "slow down", response=cast(Any, _FakeHTTPResponse(429)), body=None
    )
    _install_stub(monkeypatch, error)
    assert _upload(client, supplier.id).status_code == 429


class _FakeHTTPResponse:
    """Minimal stand-in for the httpx response the SDK errors carry."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self.request = None


def test_missing_credentials_returns_503(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK raises a bare TypeError when no credential resolves; map it cleanly."""
    _install_stub(
        monkeypatch,
        TypeError(
            "Could not resolve authentication method. Expected one of api_key, "
            "auth_token, or credentials to be set."
        ),
    )
    response = _upload(client, supplier.id)
    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]
