"""scripts/listing_timer.py: the human-timing table it writes into METRICS.md."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import listing_timer as timer


def _run(flow: str, image: str, seconds: float, **extra: float) -> dict[str, object]:
    return {"flow": flow, "image": image, "seconds": seconds, **extra}


def test_empty_table_claims_nothing() -> None:
    table = timer.render_table([])
    assert "no runs recorded yet" in table and "not measured yet" in table


def test_table_pairs_flows_per_image_and_reports_medians() -> None:
    runs = [
        _run("A", "pump.png", 100.0),
        _run("B", "pump.png", 40.0, model_wait_s=12.0, fields_corrected=1),
        _run("A", "gloves.jpg", 80.0),
        _run("B", "gloves.jpg", 30.0, model_wait_s=11.0, fields_corrected=0),
    ]
    table = timer.render_table(runs)
    assert "| 1 | pump.png | 100.0 | 40.0 | 12.0 | 1 |" in table
    assert "| 2 | gloves.jpg | 80.0 | 30.0 | 11.0 | 0 |" in table
    assert "| **median** | | **90.0** | **35.0** | 11.5 |" in table
    assert "**61%**" in table  # (90 - 35) / 90


def test_write_metrics_replaces_only_the_marked_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metrics = tmp_path / "METRICS.md"
    metrics.write_text(f"before\n{timer.START}\nold\n{timer.END}\nafter\n")
    monkeypatch.setattr(timer, "METRICS", metrics)
    timer.write_metrics([_run("A", "x.png", 10.0)])
    text = metrics.read_text()
    assert text.startswith("before\n") and text.endswith("after\n") and "old" not in text
    assert "| 1 | x.png | 10.0 |" in text


def test_records_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timer, "RECORDS", tmp_path / "runs.json")
    assert timer.load_records() == []
    timer.save_records([_run("B", "x.png", 5.0)])
    assert timer.load_records()[0]["seconds"] == 5.0


def test_repo_metrics_has_the_marked_block() -> None:
    text = timer.METRICS.read_text()
    assert text.count(timer.START) == 1 and text.count(timer.END) == 1
