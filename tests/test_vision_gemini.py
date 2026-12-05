"""Gemini vision extraction through the real /ingest/from-image endpoint.

``genai.Client`` is replaced by a stub, so the full path -- structured-output
request, schema folding, error mapping, product creation and embedding -- runs
without network access.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import Product, ProductChunk, Supplier
from app.services import vision
from app.services.vision import GeminiExtraction, GeminiSpec, VisionExtractionError

PNG_1PX = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000a49444154789c6360000002000100ffff03000006000557bfabd400"
    "00000049454e44ae426082"
)


def _extraction(**overrides: Any) -> GeminiExtraction:
    fields: dict[str, Any] = {
        "is_product_listing": True,
        "unclear_reason": None,
        "title": "SafeGrip Cut-5 Hand Gloves",
        "category": "Safety Gear",
        "description": "HPPE shell gloves with nitrile palm coating.",
        "specs": [
            GeminiSpec(name="cut_level", value="EN 388 F"),
            GeminiSpec(name=" coating ", value=" Nitrile "),
        ],
        "suggested_price": 185.0,
        "moq": 100,
        "confidence": 0.92,
    }
    fields.update(overrides)
    return GeminiExtraction(**fields)


def _response(
    parsed: GeminiExtraction | None,
    *,
    finish: genai_types.FinishReason = genai_types.FinishReason.STOP,
    block_reason: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        parsed=parsed,
        candidates=[SimpleNamespace(finish_reason=finish)],
        prompt_feedback=SimpleNamespace(block_reason=block_reason) if block_reason else None,
        model_version="gemini-3.5-flash",
    )


def _install_stub(monkeypatch: pytest.MonkeyPatch, outcome: Any) -> dict[str, Any]:
    """Patch the Gemini client so ``generate_content`` returns/raises ``outcome``."""
    captured: dict[str, Any] = {}

    class _Models:
        def generate_content(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setattr(
        vision, "_build_gemini_client", lambda settings: SimpleNamespace(models=_Models())
    )
    return captured


@pytest.fixture(autouse=True)
def _gemini_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "vision_provider", "gemini")


def _upload(client: TestClient, supplier_id: int) -> Any:
    return client.post(
        "/ingest/from-image",
        files={"file": ("listing.png", io.BytesIO(PNG_1PX), "image/png")},
        data={"supplier_id": str(supplier_id), "hint": "sold in packs of 12"},
    )


def _api_error(code: int, status: str, details: list[dict[str, Any]] | None = None) -> Exception:
    body = {"error": {"code": code, "status": status, "message": "x", "details": details or []}}
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, body)


def test_gemini_is_the_default_vision_provider() -> None:
    assert Settings.model_fields["vision_provider"].default == "gemini"


def test_image_becomes_saved_product_via_gemini(
    client: TestClient, db: Session, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = _install_stub(monkeypatch, _response(_extraction()))

    response = _upload(client, supplier.id)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["model"] == "gemini-3.5-flash"
    # Specs arrive as [{name, value}] and are folded into the shared dict schema.
    assert body["extraction"]["specs"] == {"cut_level": "EN 388 F", "coating": "Nitrile"}
    assert body["product"]["title"] == "SafeGrip Cut-5 Hand Gloves"

    # Structured output was requested with the wire schema, plus the image itself.
    config = captured["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is GeminiExtraction
    assert config.system_instruction == vision.SYSTEM_PROMPT
    image_part, instruction = captured["contents"]
    assert image_part.inline_data.mime_type == "image/png"
    assert image_part.inline_data.data == PNG_1PX
    assert "sold in packs of 12" in instruction
    assert captured["model"] == get_settings().gemini_vision_model

    product = db.get(Product, body["product"]["id"])
    assert product is not None
    assert db.query(ProductChunk).filter_by(product_id=product.id).count() >= 1


def test_out_of_range_confidence_is_clamped(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_stub(monkeypatch, _response(_extraction(confidence=1.7)))
    extraction, _ = vision.extract_product_from_image(PNG_1PX, "image/png")
    assert extraction.confidence == 1.0


def test_not_a_listing_returns_422(
    client: TestClient, db: Session, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub(
        monkeypatch,
        _response(_extraction(is_product_listing=False, title="",
                              unclear_reason="The photo is a blurry screenshot.")),
    )
    response = _upload(client, supplier.id)
    assert response.status_code == 422
    assert "blurry screenshot" in response.json()["detail"]
    assert db.query(Product).count() == 0


@pytest.mark.parametrize(
    "response",
    [
        _response(None, finish=genai_types.FinishReason.SAFETY),
        _response(None, block_reason="PROHIBITED_CONTENT"),
    ],
)
def test_safety_block_returns_422(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch, response: Any
) -> None:
    _install_stub(monkeypatch, response)
    assert _upload(client, supplier.id).status_code == 422


def test_missing_structured_output_returns_502(
    client: TestClient, supplier: Supplier, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_stub(monkeypatch, _response(None, finish=genai_types.FinishReason.MAX_TOKENS))
    assert _upload(client, supplier.id).status_code == 502


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (_api_error(400, "INVALID_ARGUMENT",
                    [{"@type": "type.googleapis.com/google.rpc.ErrorInfo",
                      "reason": "API_KEY_INVALID"}]), 503),
        (_api_error(403, "PERMISSION_DENIED"), 503),
        (_api_error(404, "NOT_FOUND"), 503),
        (_api_error(429, "RESOURCE_EXHAUSTED"), 429),
        (_api_error(400, "INVALID_ARGUMENT"), 502),
        (_api_error(500, "INTERNAL"), 502),
        (ConnectionError("network down"), 502),
    ],
)
def test_provider_errors_map_to_http_status(
    client: TestClient,
    supplier: Supplier,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
) -> None:
    _install_stub(monkeypatch, error)
    assert _upload(client, supplier.id).status_code == status


def test_missing_gemini_key_returns_503(client: TestClient, supplier: Supplier) -> None:
    # No stub: the real client builder runs and refuses without a key.
    response = _upload(client, supplier.id)
    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_builder_rejects_missing_key() -> None:
    with pytest.raises(VisionExtractionError) as excinfo:
        vision._build_gemini_client(Settings(gemini_api_key=None))
    assert excinfo.value.status_code == 503
