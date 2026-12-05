"""CRUD, filtering and pagination tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.models import Product, ProductChunk, Supplier


def test_health_reports_pgvector(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["pgvector"] is True
    assert body["embedding_dim"] == 1536


def test_supplier_crud_roundtrip(client: TestClient) -> None:
    created = client.post(
        "/suppliers",
        json={"name": "Rajkot Pump Works", "city": "Rajkot", "gst_no": "24aacfr8821k1z5",
              "rating": 4.1, "verified": True},
    )
    assert created.status_code == 201
    supplier_id = created.json()["id"]
    # gst_no is normalized to upper case by the validator.
    assert created.json()["gst_no"] == "24AACFR8821K1Z5"

    patched = client.patch(f"/suppliers/{supplier_id}", json={"rating": 4.8})
    assert patched.status_code == 200
    assert patched.json()["rating"] == 4.8
    assert patched.json()["name"] == "Rajkot Pump Works"  # untouched

    assert client.delete(f"/suppliers/{supplier_id}").status_code == 204
    assert client.get(f"/suppliers/{supplier_id}").status_code == 404


def test_duplicate_gst_returns_409(client: TestClient, supplier: Supplier) -> None:
    response = client.post(
        "/suppliers", json={"name": "Copycat Traders", "gst_no": supplier.gst_no}
    )
    assert response.status_code == 409


def test_create_product_indexes_chunks(
    client: TestClient, db: Session, supplier: Supplier
) -> None:
    response = client.post(
        "/products",
        json={
            "supplier_id": supplier.id,
            "title": "Stainless Steel Centrifugal Pump 5 HP",
            "category": "Industrial Pumps",
            "description": "Heavy duty SS-304 pump for process water transfer.",
            "specs": {"power": "5 HP", "material": "SS-304"},
            "price": "24500.00",
            "moq": 2,
        },
    )
    assert response.status_code == 201
    product_id = response.json()["id"]

    chunks = db.query(ProductChunk).filter_by(product_id=product_id).all()
    assert len(chunks) >= 2
    assert all(len(chunk.embedding) == 1536 for chunk in chunks)
    # Chunks are self-describing: supplier name is carried into the text.
    assert any(supplier.name in chunk.content for chunk in chunks)


def test_product_update_reindexes(client: TestClient, db: Session, supplier: Supplier) -> None:
    product_id = client.post(
        "/products",
        json={"supplier_id": supplier.id, "title": "LED Panel 36W",
              "category": "LED Lighting", "description": "Recessed office panel."},
    ).json()["id"]
    before = {c.content for c in db.query(ProductChunk).filter_by(product_id=product_id)}

    client.patch(f"/products/{product_id}", json={"description": "Edge-lit warehouse panel."})
    db.expire_all()
    after = {c.content for c in db.query(ProductChunk).filter_by(product_id=product_id)}
    assert before != after


def test_product_creation_rejects_unknown_supplier(client: TestClient) -> None:
    response = client.post(
        "/products", json={"supplier_id": 9999, "title": "Ghost", "category": "Nowhere"}
    )
    assert response.status_code == 400


def test_category_filter_and_pagination(
    client: TestClient, db: Session, supplier: Supplier
) -> None:
    for index in range(5):
        db.add(Product(supplier_id=supplier.id, title=f"Pump {index}",
                       category="Industrial Pumps", specs={}))
    for index in range(3):
        db.add(Product(supplier_id=supplier.id, title=f"Light {index}",
                       category="LED Lighting", specs={}))
    db.commit()

    pumps = client.get("/products", params={"category": "industrial pumps"}).json()
    assert pumps["total"] == 5
    assert {item["category"] for item in pumps["items"]} == {"Industrial Pumps"}

    page = client.get("/products", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 8
    assert len(page["items"]) == 2
    assert page["offset"] == 2
    # Supplier is nested for citation rendering.
    assert page["items"][0]["supplier"]["name"] == supplier.name

    categories = client.get("/products/categories").json()
    assert categories == ["Industrial Pumps", "LED Lighting"]


def test_deleting_product_cascades_to_chunks(
    client: TestClient, db: Session, supplier: Supplier
) -> None:
    product_id = client.post(
        "/products",
        json={"supplier_id": supplier.id, "title": "Safety Helmet",
              "category": "Safety Gear", "description": "HDPE helmet."},
    ).json()["id"]
    assert db.query(ProductChunk).filter_by(product_id=product_id).count() > 0

    assert client.delete(f"/products/{product_id}").status_code == 204
    db.expire_all()
    assert db.query(ProductChunk).filter_by(product_id=product_id).count() == 0


def test_product_list_filters_by_city_and_verified(client: TestClient, db: Session) -> None:
    from app.models import Product

    verified = Supplier(name="Indore Verified Co", city="Indore", verified=True)
    unverified = Supplier(name="Indore Unverified Co", city="indore", verified=False)
    elsewhere = Supplier(name="Rajkot Co", city="Rajkot", verified=True)
    db.add_all([verified, unverified, elsewhere])
    db.flush()
    db.add_all([
        Product(supplier_id=s.id, title=f"Pump {s.name}", category="Industrial Pumps")
        for s in (verified, unverified, elsewhere)
    ])
    db.commit()

    def titles(**params: str | bool) -> list[str]:
        body = client.get("/products", params=params).json()
        assert body["total"] == len(body["items"])
        return sorted(item["title"] for item in body["items"])

    assert titles(city="INDORE") == ["Pump Indore Unverified Co", "Pump Indore Verified Co"]
    assert titles(city="Indore", verified_only=True) == ["Pump Indore Verified Co"]
    assert titles(verified_only=True) == ["Pump Indore Verified Co", "Pump Rajkot Co"]
