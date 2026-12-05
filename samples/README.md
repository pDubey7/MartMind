# Sample listing images

Last live run (gemini-3.5-flash, 2026-12-05): pump, gloves and rotavator blade were
published with price/MOQ read from the image; the chart and the WebP drawing were
rejected (422); the renamed text file was rejected before any model call.

Synthetic listing cards (drawn with ImageMagick, not real photos) for trying the
image-ingestion pipeline without spending much free-tier quota. Each targets one
path through `POST /ingest/from-image`:

| File | What it exercises | Expected |
|---|---|---|
| `pump_listing.png` | Printed title, specs, price and `MOQ: 5 units` | published, MOQ from the image |
| `gloves_listing.jpg` | JPEG; MOQ written as "Min order qty: 200 pairs" | published (Safety Gear) |
| `agri_listing.png` | An agricultural part, at the edge of the taxonomy | Gemini filed it under Machine Parts (0.95) and it was published; a model answering "Other" would make it a draft |
| `vague_listing.webp` | WebP; an unlabelled part with only a model number | 422 (Gemini: "a diagram, not a product photo") |
| `sales_chart.png` | Not a product at all | 422, nothing saved |
| `renamed_text.png` | A text file with an image extension | 415 before any model call |

```bash
uv run python -m scripts.ingest_samples samples/                     # dry run, <= 5 vision calls
uv run python -m scripts.ingest_samples samples/ --commit --supplier-id 1
```

Real product photos work the same way: drop them in a folder and point the script at it.
