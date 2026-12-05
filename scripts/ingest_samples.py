"""Run listing images through the image-ingestion pipeline and report the outcome.

Uses the same functions as ``POST /ingest/from-image`` (``app.services.ingest``):
pre-call checks, one vision call per image, taxonomy mapping, MOQ filling and the
draft/published decision.

    # Dry run (default): extract and decide, write nothing to the database.
    uv run python -m scripts.ingest_samples samples/
    # Save the results as products/drafts for supplier 1.
    uv run python -m scripts.ingest_samples samples/ --commit --supplier-id 1

Free-tier friendly: ``--limit`` caps *vision calls* (default 5). Files rejected
by the pre-call checks (not an image, too large, duplicate) cost nothing and do
not count. Each result is printed and, with ``--out``, written as JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db import SessionLocal
from app.services.ingest import IngestError, check_upload, extract_listing, save_listing

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


@dataclass(slots=True)
class Result:
    file: str
    outcome: str  # published | draft | rejected | skipped
    vision_call: bool
    status_code: int | None = None
    detail: str | None = None
    product_id: int | None = None
    data: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def _content_type(path: Path) -> str | None:
    return mimetypes.guess_type(path.name)[0]


def run(
    files: list[Path],
    *,
    limit: int,
    commit: bool,
    supplier_id: int | None,
    delay: float,
) -> list[Result]:
    settings = get_settings()
    results: list[Result] = []
    calls = 0
    seen: dict[str, str] = {}
    with SessionLocal() as db:
        for path in files:
            data = path.read_bytes()[: settings.max_image_bytes + 1]
            started = time.perf_counter()
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                results.append(Result(path.name, "rejected", False, 409,
                                      f"same image as {seen[digest]} in this run"))
                continue
            seen[digest] = path.name
            try:
                upload = check_upload(
                    data, _content_type(path), settings=settings,
                    db=db if commit else None, supplier_id=supplier_id if commit else None,
                )
            except IngestError as exc:
                results.append(Result(path.name, "rejected", False, exc.status_code, str(exc)))
                continue
            if calls >= limit:
                results.append(Result(path.name, "skipped", False,
                                      detail=f"--limit {limit} vision calls reached"))
                continue
            if calls and delay:
                time.sleep(delay)
            calls += 1
            try:
                listing = extract_listing(
                    data, _content_type(path), settings=settings, upload=upload
                )
            except IngestError as exc:
                results.append(Result(path.name, "rejected", True, exc.status_code, str(exc),
                                      elapsed_s=time.perf_counter() - started))
                continue

            product_id = None
            if commit and supplier_id is not None:
                product, _ = save_listing(db, listing, supplier_id=supplier_id)
                db.commit()
                product_id = product.id
            extraction, plan = listing.extraction, listing.plan
            results.append(
                Result(
                    path.name, plan.status, True, 201, product_id=product_id,
                    elapsed_s=time.perf_counter() - started,
                    data={
                        "title": extraction.title,
                        "category": {
                            "raw": plan.category.raw,
                            "mapped": plan.category.category,
                            "match": plan.category.match,
                        },
                        "confidence": extraction.confidence,
                        "price": extraction.suggested_price,
                        "moq": plan.moq,
                        "moq_source": plan.moq_source,
                        "specs": plan.specs,
                        "review_reasons": plan.reasons,
                        "model": listing.model,
                    },
                )
            )
    return results


def _print(result: Result) -> None:
    head = f"{result.file:<22} {result.outcome.upper():<9}"
    cost = "1 vision call" if result.vision_call else "no model call"
    if result.outcome in ("rejected", "skipped"):
        code = f"{result.status_code} " if result.status_code else ""
        print(f"{head} ({cost}) {code}{result.detail}")
        return
    d = result.data
    cat = d["category"]
    print(f"{head} ({cost}, {result.elapsed_s:.1f}s) {d['title']!r}")
    print(f"{'':32} category: {cat['raw']!r} -> {cat['mapped']} ({cat['match']}); "
          f"confidence {d['confidence']:.2f}; price {d['price']}; "
          f"moq {d['moq']} ({d['moq_source']})")
    print(f"{'':32} specs: {d['specs']}")
    for reason in d["review_reasons"]:
        print(f"{'':32} review: {reason}")
    if result.product_id:
        print(f"{'':32} saved as product {result.product_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest sample listing images.")
    parser.add_argument("paths", nargs="+", type=Path, help="Image files or directories.")
    parser.add_argument("--limit", type=int, default=5, help="Max vision calls (default 5).")
    parser.add_argument("--commit", action="store_true", help="Save products/drafts to the DB.")
    parser.add_argument("--supplier-id", type=int, help="Owner of saved products (with --commit).")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between vision calls.")
    parser.add_argument("--out", type=Path, help="Also write the results as JSON here.")
    args = parser.parse_args(argv)
    if args.commit and args.supplier_id is None:
        parser.error("--commit needs --supplier-id")

    files = sorted(
        {
            file
            for path in args.paths
            for file in ([path] if path.is_file() else path.iterdir())
            if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
        }
    )
    if not files:
        print("No images found.", file=sys.stderr)
        return 1
    mode = f"commit (supplier {args.supplier_id})" if args.commit else "dry run"
    print(f"{len(files)} files, {mode}, at most {args.limit} vision calls\n")

    results = run(files, limit=args.limit, commit=args.commit, supplier_id=args.supplier_id,
                  delay=args.delay)
    for result in results:
        _print(result)
    calls = sum(r.vision_call for r in results)
    counts = {o: sum(r.outcome == o for r in results)
              for o in ("published", "draft", "rejected", "skipped")}
    print(f"\n{calls} vision calls; " + ", ".join(f"{n} {o}" for o, n in counts.items() if n))
    if args.out:
        args.out.write_text(json.dumps([vars_of(r) for r in results], indent=2) + "\n")
        print(f"Results written to {args.out}")
    return 0


def vars_of(result: Result) -> dict[str, Any]:
    return {name: getattr(result, name) for name in Result.__slots__}


if __name__ == "__main__":
    raise SystemExit(main())
