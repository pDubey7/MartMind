"""CORS is limited to the configured frontend origin; the frontend's OpenAPI copy is current."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app

SCHEMA = Path(__file__).resolve().parents[1] / "frontend" / "openapi.json"


def test_configured_origin_is_allowed(client: TestClient) -> None:
    response = client.options(
        "/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    simple = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert "retry-after" in simple.headers["access-control-expose-headers"].lower()


def test_other_origins_get_no_cors_headers(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers
    preflight = client.options(
        "/agent/chat",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.status_code == 400


def test_cors_origins_parse_from_a_comma_separated_env_value() -> None:
    settings = Settings(cors_origins=" http://localhost:3000/ , https://app.example.com,")
    assert settings.cors_origin_list == ["http://localhost:3000", "https://app.example.com"]


def test_frontend_openapi_schema_is_up_to_date() -> None:
    """The frontend's types are generated from frontend/openapi.json.

    If this fails, run: uv run python -m scripts.export_openapi && (cd frontend && npm run gen:api)
    """
    assert json.loads(SCHEMA.read_text()) == app.openapi()
