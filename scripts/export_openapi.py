"""Write the API's OpenAPI schema to frontend/openapi.json (input to the typed client).

    uv run python -m scripts.export_openapi && (cd frontend && npm run gen:api)
"""

from __future__ import annotations

import json
from pathlib import Path

from app.main import app

TARGET = Path(__file__).resolve().parents[1] / "frontend" / "openapi.json"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n")
    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
