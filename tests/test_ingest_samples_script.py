"""scripts/ingest_samples.py: same pipeline as the API, dry run by default."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.models import Product, Supplier
from scripts import ingest_samples as script
from tests.test_ingest_review import JPEG, PNG, _extraction, _Gemini, gemini

__all__ = ["gemini"]  # fixture re-used from the API tests


@pytest.fixture
def samples(tmp_path: Path) -> Path:
    (tmp_path / "a_pump.png").write_bytes(PNG)
    (tmp_path / "b_copy_of_pump.png").write_bytes(PNG)  # duplicate content
    (tmp_path / "c_fake.png").write_bytes(b"just text")  # not an image
    (tmp_path / "d_gloves.jpg").write_bytes(JPEG)
    (tmp_path / "notes.txt").write_text("ignored")
    return tmp_path


def test_dry_run_rejects_for_free_and_respects_the_call_limit(
    samples: Path, db: Session, gemini: _Gemini, capsys: pytest.CaptureFixture[str]
) -> None:
    gemini.queue.append(_extraction(confidence=0.5))
    out = samples / "results.json"
    assert script.main([str(samples), "--limit", "1", "--delay", "0", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "4 files, dry run, at most 1 vision calls" in printed
    assert "a_pump.png             DRAFT" in printed
    assert "review: model confidence 0.50 is below 0.80" in printed
    assert "b_copy_of_pump.png     REJECTED  (no model call) 409" in printed
    assert "c_fake.png             REJECTED  (no model call) 415" in printed
    assert "d_gloves.jpg           SKIPPED" in printed
    assert "1 vision calls; 1 draft, 2 rejected, 1 skipped" in printed
    assert len(gemini.calls) == 1
    assert db.query(Product).count() == 0  # dry run writes nothing
    assert '"outcome": "draft"' in out.read_text()


def test_commit_saves_products_for_the_supplier(
    samples: Path, db: Session, supplier: Supplier, gemini: _Gemini
) -> None:
    gemini.queue += [_extraction(), _extraction(title="Kevlar Gloves", confidence=0.6)]
    args: list[Any] = [str(samples), "--commit", "--supplier-id", str(supplier.id), "--delay", "0"]
    assert script.main(args) == 0
    db.expire_all()
    statuses = sorted(p.status for p in db.query(Product).filter_by(supplier_id=supplier.id))
    assert statuses == ["draft", "published"]


def test_commit_requires_a_supplier(samples: Path) -> None:
    with pytest.raises(SystemExit):
        script.main([str(samples), "--commit"])
