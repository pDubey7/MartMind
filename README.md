# MartMind — an Agentic B2B Catalog Assistant

A catalog backend for a B2B marketplace (think IndiaMART: suppliers listing
industrial/SME products for business buyers).

It provides supplier/product CRUD, a **RAG ingestion pipeline** that chunks and
embeds every product into `product_chunk`, **citation-ready similarity search**
over those chunks, and a **multimodal ingestion endpoint** that turns a product
listing image into a saved, embedded product using a vision LLM with a
Pydantic-enforced output schema.

**Stack:** Python 3.11 · FastAPI · SQLAlchemy 2.0 · Alembic · Postgres 16 +
pgvector · Pydantic v2 · uv. Fully typed (`mypy --strict` clean).

---

## Quick start

### Everything in Docker

```bash
cp .env.example .env              # then set GEMINI_API_KEY (free key from Google AI Studio)
docker compose up --build -d      # db + api (runs migrations) + frontend
curl -X POST localhost:8000/seed  # first run only: 12 suppliers, 45 products, embedded
```

Open **http://localhost:5173** (frontend) or **http://localhost:8000/docs** (API).

### Local development

```bash
# 1. Start Postgres 16 with pgvector
docker compose up -d db

# 2. Install dependencies (creates .venv with Python 3.11)
uv sync

# 3. Create the schema
uv run alembic upgrade head

# 4. Populate the catalog: 12 suppliers, 45 products, 7 categories, all embedded
uv run python -m app.seed

# 5. Run the API
uv run uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/docs** for interactive OpenAPI docs, or:

```bash
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/search?q=LED+high+bay+light+for+warehouse&limit=3"
```

Frontend (Vite dev server on http://localhost:5173, the origin CORS allows by default):

```bash
cd frontend && npm install
cp .env.example .env              # VITE_API_URL=http://localhost:8000
npm run dev                       # also: npm test, npm run lint, npm run build
```

After changing API schemas, regenerate the frontend's types:
`uv run python -m scripts.export_openapi && (cd frontend && npm run gen:api)`
(a backend test fails if `frontend/openapi.json` is stale).

Configuration is read from the environment (or a `.env` file) — copy
`.env.example` to `.env` to change anything.

> **Port note:** Postgres is published on **5434**, not the default 5432, to
> avoid colliding with an existing local Postgres. Change it in
> `docker-compose.yml` and `DATABASE_URL` together if you prefer another port.

---

## Data model

| Table | Purpose |
|---|---|
| `supplier` | `id, name, city, gst_no (unique), rating, verified, created_at` |
| `product` | `id, supplier_id → supplier, title, category, description, specs (JSONB), price, moq, image_url, source_url, created_at` |
| `product_chunk` | `id, product_id → product, chunk_index, section, content, embedding VECTOR(1536), created_at` |

Both foreign keys are `ON DELETE CASCADE`: deleting a supplier removes its
products, and deleting a product removes its chunks — the index can never
outlive its source row.

`product_chunk` carries an **HNSW index** on `embedding` using
`vector_cosine_ops`. HNSW is used rather than IVFFlat because IVFFlat wants a
populated table before it can choose good lists, which is awkward in a migration
that runs against an empty database. Queries must `ORDER BY embedding <=> :q`
for the planner to use it — `app/services/retrieval.py` does exactly that.

### Citations

Every chunk traces back to its product and, through it, its supplier. Search
results therefore carry a full `citation` object — product title, category,
supplier name, city, verified flag, rating, price, MOQ, `source_url` and
`image_url` — which is what a downstream RAG answer needs to attribute each
claim to a real listing.

---

## RAG ingestion pipeline

`app/services/chunking.py` builds chunks per **section** rather than sliding a
window over one concatenated blob:

- **`overview`** — one chunk with the commercially decisive facts (title,
  category, supplier, location, price, MOQ, top specs).
- **`description`** — the prose, split on paragraph/sentence boundaries with
  overlap when it exceeds `CHUNK_MAX_CHARS`.
- **`specs`** — `specs` JSONB rendered as readable `Key: value` lines, packed
  into as many chunks as needed so a wide spec sheet stays retrievable.

Every chunk repeats the product title and supplier name, so a retrieved chunk is
self-describing when handed to an LLM as context.

Indexing is **idempotent** — `index_product()` deletes a product's existing
chunks before writing new ones, so it is safe to call after any update. The
product `PATCH` endpoint re-indexes automatically whenever a field that feeds
retrievable text changes.

### Embeddings are pluggable

Anthropic does not serve an embeddings endpoint, so embeddings come from a
separate provider behind the `Embedder` protocol (`app/services/embeddings.py`).
Set `EMBEDDING_PROVIDER`:

| Provider | Model | Dimensions | Needs |
|---|---|---|---|
| `hash` *(default)* | deterministic local hashing | any | nothing |
| `openai` | `text-embedding-3-small` | **1536 native** | `OPENAI_API_KEY` |
| `voyage` | `voyage-3-large` etc. | 256 / 512 / 1024 / 2048 | `VOYAGE_API_KEY` |

**On the 1536 default.** The schema specifies `VECTOR(1536)`, which is the native
width of OpenAI's `text-embedding-3-small` — so `openai` drops in without
truncation. Voyage AI is *Anthropic's recommended* embeddings partner and pairs
well with Claude, but its Matryoshka models emit 256/512/1024/2048 and **not**
1536. Selecting `voyage` therefore also means setting `EMBEDDING_DIM` to a
supported width and regenerating the migration; `build_embedder()` fails loudly
rather than silently truncating.

**On the `hash` default.** It needs no API key and no network, which is what
keeps `docker compose up` → `alembic upgrade head` → seed runnable out of the
box. It captures **lexical overlap only** — it has no semantic understanding, so
a query like *"gloves that protect hands from sharp edges"* will not reliably
rank cut-resistant gloves first. **Switch to `openai` or `voyage` for any real
retrieval quality**, then rebuild the index:

```bash
export EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-...
curl -X POST http://127.0.0.1:8000/reindex
```

---

## Multimodal ingestion (headline feature)

`POST /ingest/from-image` accepts a product listing image, sends it to a **vision
LLM**, and extracts structured attributes.

The schema is enforced **structurally**, not by parsing free text: the Pydantic
model `ExtractedProduct` is passed to the Anthropic SDK as
`client.beta.messages.parse(output_format=ExtractedProduct)`, and the SDK returns
a validated instance in `response.parsed_output`. Field descriptions on that
model are part of the contract the model sees, so they double as prompt.

Extracted attributes: `title`, `category`, `specs{...}`, `suggested_price`,
`description`, plus `is_product_listing`, `unclear_reason` and `confidence`.

On success the endpoint creates the `product` row, embeds it, and returns the
saved product (with its supplier nested), the raw extraction, the chunk count and
the model that served the request.

### Handling bad or unclear images

The model is instructed to set `is_product_listing: false` with an
`unclear_reason` rather than guess when an image is blurry, blank, unrelated, or
shows many products at once. Nothing is written to the database in that case.

| Situation | Status | Response |
|---|---|---|
| Empty upload | `400` | `The uploaded image is empty.` |
| Unknown `supplier_id` | `400` | `Supplier N does not exist.` |
| Image over `MAX_IMAGE_BYTES` | `413` | size and limit |
| Not JPEG/PNG/WebP/GIF | `415` | rejected **before** any model call |
| Unclear / not a listing | `422` | the model's own `unclear_reason` |
| Model declined (`stop_reason: refusal`) | `422` | ask for a plain listing photo |
| Rate limited upstream | `429` | retry shortly |
| No structured output / API failure | `502` | — |
| No credentials configured | `503` | `Set ANTHROPIC_API_KEY…` |

The vision model is `claude-opus-5`, with **server-side refusal fallbacks**
enabled (`fallbacks: "default"`): if a policy classifier declines the request,
the API re-runs it on a fallback model inside the same call, so a spurious
decline doesn't fail the ingest. Disable with `VISION_ENABLE_FALLBACKS=false`.

### Example

```bash
curl -X POST http://127.0.0.1:8000/ingest/from-image \
  -F "file=@pump-listing.jpg" \
  -F "supplier_id=1" \
  -F "hint=industrial pump listing from a Rajkot supplier" \
  -F "source_url=https://example.com/listing/123"
```

```jsonc
{
  "product": {
    "id": 46,
    "title": "Stainless Steel Centrifugal Pump 5 HP",
    "category": "Industrial Pumps",
    "specs": { "power": "5 HP", "material": "SS-304", "outlet_size": "2 inch" },
    "price": "24500.00",
    "supplier": { "id": 1, "name": "Shakti Flow Systems Pvt Ltd", "city": "Pithampur" }
  },
  "extraction": { "is_product_listing": true, "confidence": 0.88, /* … */ },
  "chunks_indexed": 3,
  "model": "claude-opus-5"
}
```

Set credentials with `ANTHROPIC_API_KEY`, or run `ant auth login` — the SDK
resolves a stored profile automatically when no key is set.

---

## API reference

Base URL `http://127.0.0.1:8000`. Full interactive docs at `/docs`.

### System

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service banner |
| `GET` | `/health` | Status, DB reachability, pgvector presence, row counts |
| `POST` | `/seed` | Load demo catalog. Idempotent; `?reset=true` overwrites |
| `POST` | `/reindex` | Rebuild the chunk index for every product |

### Suppliers

| Method | Path | Description |
|---|---|---|
| `GET` | `/suppliers` | List. Filters: `city`, `verified`, `q` (name substring); `limit`, `offset` |
| `POST` | `/suppliers` | Create. `409` on duplicate `gst_no` |
| `GET` | `/suppliers/{id}` | Fetch one |
| `PATCH` | `/suppliers/{id}` | Partial update |
| `DELETE` | `/suppliers/{id}` | Delete; cascades to products and chunks |

### Products

| Method | Path | Description |
|---|---|---|
| `GET` | `/products` | List with supplier nested. Filters: `category`, `supplier_id`, `q`, `min_price`, `max_price`, `verified_only`; `limit`, `offset` |
| `GET` | `/products/categories` | Distinct categories, for filter UIs |
| `POST` | `/products` | Create **and index** |
| `GET` | `/products/{id}` | Fetch one with supplier |
| `PATCH` | `/products/{id}` | Partial update; re-indexes when retrievable text changes |
| `DELETE` | `/products/{id}` | Delete; cascades to chunks |
| `POST` | `/products/{id}/reindex` | Rebuild this product's chunks |

List endpoints return `{ items, total, limit, offset }`, where `total` is the
count matching the filter, ignoring pagination.

```bash
curl "http://127.0.0.1:8000/products?category=LED%20Lighting&limit=2&offset=0"
curl "http://127.0.0.1:8000/products?verified_only=true&max_price=500"
```

### Search

| Method | Path | Description |
|---|---|---|
| `GET` | `/search` | Cosine similarity over `product_chunk`. `q` (required), `limit`, `category`, `verified_only` |

```bash
curl "http://127.0.0.1:8000/search?q=acid+transfer+pump&limit=3"
```

```jsonc
{
  "query": "acid transfer pump",
  "hits": [
    {
      "chunk_id": 7,
      "section": "description",
      "content": "Chemical Process Pump PP Lined 7.5 HP (Industrial Pumps) by …",
      "score": 0.41,        // cosine similarity, higher is better
      "distance": 0.59,     // raw pgvector cosine distance
      "citation": {
        "product_id": 3,
        "product_title": "Chemical Process Pump PP Lined 7.5 HP",
        "category": "Industrial Pumps",
        "supplier_id": 1,
        "supplier_name": "Shakti Flow Systems Pvt Ltd",
        "supplier_city": "Pithampur",
        "supplier_verified": true,
        "supplier_rating": 4.5,
        "price": "68000.00",
        "moq": 1,
        "source_url": "https://example-b2b.invalid/listing/0003",
        "image_url": "https://placehold.co/600x400/EEE/31343C?text=…"
      }
    }
  ]
}
```

### Ingest

| Method | Path | Description |
|---|---|---|
| `POST` | `/ingest/from-image` | `multipart/form-data`: `file` (required), `supplier_id` (required), `hint`, `source_url`, `image_url` |

---

## Seed data

`uv run python -m app.seed` loads **12 suppliers** and **45 products** across
**7 categories** — Industrial Pumps, Safety Gear, Packaging, Textiles, LED
Lighting, Machine Parts and Material Handling — with realistic Indian B2B
titles, descriptions, specs, INR pricing, MOQs and placeholder images, then
embeds all of them (135 chunks).

It is idempotent: a second run is a no-op. Pass `--reset` (or `?reset=true` on
the endpoint) to wipe and reload.

> Company names and GST identifiers in the fixtures are illustrative
> development data, not real registrations.

---

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://martmind:martmind@localhost:5434/martmind` | Postgres connection |
| `DB_ECHO` | `false` | Log SQL |
| `ANTHROPIC_API_KEY` | *(unset)* | Vision credentials; falls back to an `ant auth login` profile |
| `VISION_MODEL` | `claude-opus-5` | Vision model |
| `VISION_MAX_TOKENS` | `8000` | Response cap |
| `VISION_ENABLE_FALLBACKS` | `true` | Server-side refusal fallbacks |
| `EMBEDDING_PROVIDER` | `hash` | `hash` · `openai` · `voyage` |
| `EMBEDDING_DIM` | `1536` | Must match the `VECTOR(n)` column |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Provider model id |
| `OPENAI_API_KEY` / `VOYAGE_API_KEY` | *(unset)* | Provider credentials |
| `EMBEDDING_BATCH_SIZE` | `64` | Texts per embedding request |
| `CHUNK_MAX_CHARS` | `900` | Target chunk size |
| `CHUNK_OVERLAP_CHARS` | `120` | Overlap between split chunks |
| `MAX_IMAGE_BYTES` | `10485760` | Upload limit (10 MB) |

---

## Development

```bash
uv run pytest          # 32 tests
uv run mypy app/       # strict, clean
uv run ruff check .
uv run ruff format .
```

Tests use a separate `martmind_test` database on the same Postgres instance and
**create it automatically** on first run. The vision tests stub the Anthropic
client, so the full ingest path — schema enforcement, error mapping, product
creation and embedding — is exercised with no network access or API key.

### Migrations

```bash
uv run alembic upgrade head
uv run alembic downgrade -1
uv run alembic revision --autogenerate -m "description"
```

`alembic/env.py` reads `DATABASE_URL` from application settings, so migrations
and the app can never disagree about the target database.

---

## Project layout

```
app/
├── main.py              FastAPI app and router registration
├── config.py            Pydantic-settings configuration
├── db.py                Engine, session factory, declarative base
├── models.py            SQLAlchemy 2.0 ORM models
├── schemas.py           Pydantic v2 request/response + extraction schemas
├── deps.py              Shared dependencies (session, embedder, pagination)
├── seed.py / seed_data.py
├── api/
│   ├── health.py  suppliers.py  products.py
│   ├── ingest.py        POST /ingest/from-image
│   ├── search.py        GET /search
│   └── admin.py         POST /seed, POST /reindex
└── services/
    ├── embeddings.py    Pluggable providers behind an Embedder protocol
    ├── chunking.py      Product → retrievable chunks
    ├── ingest.py        Chunk → embed → persist
    ├── vision.py        Structured extraction from images
    └── retrieval.py     Cosine search + citation assembly
alembic/versions/0001_initial_schema.py
tests/
```
