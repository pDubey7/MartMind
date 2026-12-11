# MartMind: an agentic B2B catalog assistant

[![CI](https://github.com/pDubey7/MartMind/actions/workflows/ci.yml/badge.svg)](https://github.com/pDubey7/MartMind/actions/workflows/ci.yml)

MartMind is a catalog assistant for a B2B marketplace (think IndiaMART: Indian SME
suppliers listing industrial products for business buyers). Its main parts:

- **A LangGraph agent** that answers buyer questions with multi-step tool calls
  (search, product/supplier lookup, comparison) and checks every sentence of its answer
  against the products it cites before returning it.
- **Grounded RAG on pgvector.** `/ask` and the agent answer only from retrieved catalog
  rows, cite them as `[product_id]`, and say "not found" instead of guessing.
- **Hybrid retrieval**: HNSW cosine search + Postgres full-text, fused with weighted
  reciprocal rank fusion (keyword weight 0.75, weak keyword hits dropped), tuned on the
  labelled query set.
- **Multimodal ingestion**: a listing image goes to a vision LLM, which returns structured
  title/category/specs/price/MOQ. The result is either published or held as a draft for
  human review.
- **FastAPI + React**: typed API client generated from OpenAPI, live agent steps
  over SSE.

Runs end to end on **one free Google AI Studio key** (Gemini); OpenAI, Voyage and
Anthropic are switchable by configuration.

**Stack:** Python 3.11 · FastAPI · SQLAlchemy 2 · Alembic · Postgres 16 + pgvector ·
LangGraph / LangChain · Pydantic v2 · React 18 + TypeScript + Vite + Tailwind · uv ·
Docker Compose. `mypy --strict`, ruff, 233 pytest tests, 23 Vitest tests.

Further reading: [`docs/DESIGN.md`](docs/DESIGN.md) (how it works and why) and
[`docs/METRICS.md`](docs/METRICS.md) (what was measured and how).

---

## Measured results

From [`docs/METRICS.md`](docs/METRICS.md), measured 2026-12-10 on the 45-product seed
catalog with a free-tier Gemini key. Samples are small and stated; the catalog is small,
so retrieval scores are an upper bound.

| What | Result |
|---|---|
| Retrieval, 52 labelled queries: Gemini vector | recall@10 **1.00**, MRR **1.00** |
| ... on 16 queries sharing **no word** with the product: keyword search | recall@10 **0.00** |
| ... same 16: hybrid, plain RRF (first default) | recall@10 1.00, MRR **0.53**: keyword noise lowered the rank |
| Hybrid, tuned (keyword weight 0.75, `ts_rank` ≥ 0.03; current default) | MRR **1.00** on all 52 and on the 16, with 0 new API calls to tune (tuned on the same set; see METRICS 1.1) |
| `/search` hybrid latency | p50 **829 ms** (799 ms of it is the embedding API; DB ~10-25 ms) |
| `/ask` grounding, 15 questions (10 answerable, 5 not) | **15/15** correct, 0 fabricated citations |
| Agent, 5 live turns | **5/5** correct, 2-4 LLM calls per turn, p50 **36 s**, of which **62%** is the free-tier throttle |
| Vision, 6 **synthetic** sample cards | outcomes 6/6, category/price/MOQ 3/3, printed spec facts **14/14** |
| Listing input effort, 3 synthetic listing cards (input, not time) | by hand ~**118** characters + 1 dropdown per listing; correcting the draft **0** characters, **0** corrections (≤15 characters under a strict reading); 26/26 fields auto-filled correctly. Human timing: tool ready, not yet run |

---

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["React app<br/>Assistant · Ask · Upload · Drafts · Catalog"]
    end
    subgraph API["FastAPI (app/)"]
        R1["/search"]
        R2["/ask"]
        R3["/agent/chat, /agent/chat/stream (SSE)"]
        R4["/ingest/from-image, /ingest/drafts"]
        R5["/products, /suppliers"]
        RET["retrieval.py<br/>vector + keyword, weighted RRF"]
        RAG["rag.py<br/>relevance gate, sources, citation check"]
        AG["LangGraph agent<br/>agent → tools → answer → validate → rewrite"]
        ING["ingest.py + vision.py<br/>pre-checks, taxonomy, draft/publish"]
    end
    subgraph PG["Postgres 16 + pgvector"]
        T1[("supplier · product")]
        T2[("product_chunk<br/>VECTOR(1536) HNSW · tsvector GIN")]
        T3[("checkpoints<br/>(LangGraph memory)")]
    end
    subgraph Gemini["Google AI (free tier)"]
        E["gemini-embedding-001"]
        C["gemini-3.5-flash-lite (chat)"]
        V["gemini-3.5-flash (vision)"]
    end
    UI -- "typed fetch / SSE" --> API
    R1 --> RET
    R2 --> RAG --> RET
    R3 --> AG --> RAG
    R4 --> ING
    RET --> T2
    RET --> E
    RAG --> C
    AG --> C
    AG --> T3
    ING --> V
    ING --> T1
    ING --> T2
    R5 --> T1
```

A request to `/ask`, for example: embed the question → vector and keyword candidates
over `product_chunk` (keyword hits need `ts_rank` ≥ 0.03) → weighted RRF fusion, one hit per product → drop hits below cosine 0.58
(if none are left, answer "not found" without calling the LLM) → render each product as
an escaped `<source id>` block → Gemini answers citing `[id]` → strip any id that was not
a source → return the answer, citations and timings. The agent, the draft-review flow and
the trade-offs are in [`docs/DESIGN.md`](docs/DESIGN.md).

---

## Quick start

### Everything in Docker

```bash
cp .env.example .env              # set GEMINI_API_KEY (free key from aistudio.google.com)
docker compose up --build -d      # db + api (runs migrations) + frontend
curl -X POST localhost:8000/seed  # first run: 12 suppliers, 45 products, 135 embedded chunks
```

Open **http://localhost:5173** (frontend) or **http://localhost:8000/docs** (API).

### Local development

```bash
docker compose up -d db                       # Postgres 16 + pgvector on port 5434
uv sync                                       # Python 3.11 venv
uv run alembic upgrade head                   # schema
uv run python -m app.seed                     # catalog + embeddings
uv run uvicorn app.main:app --reload          # API on :8000

cd frontend && npm install
cp .env.example .env                          # VITE_API_URL=http://localhost:8000
npm run dev                                   # UI on :5173 (the origin CORS allows)
```

After changing API schemas, regenerate the frontend types:
`uv run python -m scripts.export_openapi && (cd frontend && npm run gen:api)`. A
backend test fails if `frontend/openapi.json` is stale.

> Postgres is published on **5434**, not 5432, to avoid clashing with a local Postgres.

### Checks (the same as CI)

```bash
uv run ruff check .
uv run mypy --strict app tests eval
uv run pytest                     # needs the db container; uses a separate martmind_test DB
cd frontend && npm run lint && npm test && npm run build
```

Tests never call a real provider: keys are blanked in `tests/conftest.py`, embeddings
use the offline `hash` embedder, and chat/vision use scripted fake models.

---

## Providers: Gemini by default, switchable

| Concern | Setting | Default | Alternatives |
|---|---|---|---|
| Embeddings | `EMBEDDING_PROVIDER` | `gemini`: `gemini-embedding-001`, 1536-d, task types `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | `openai` (`text-embedding-3-small`), `voyage`, `hash` (offline, tests) |
| Chat (`/ask`, agent) | `LLM_PROVIDER` | `gemini`: `gemini-3.5-flash-lite`, thinking `low` | `anthropic` (`claude-sonnet-5-5`) |
| Vision | `VISION_PROVIDER` | `gemini`: `gemini-3.5-flash`, JSON schema output | `anthropic` (Claude structured output) |

All chat code is written against LangChain's `BaseChatModel` (`app/services/llm.py`), so
`/ask` and the agent don't know which provider they run on. Each chunk records the
model that embedded it (`embedding_model`); vector search only compares vectors from the
active model, and `/health` reports stale chunks until you run
`uv run python -m app.seed --reindex`.

**Free-tier limits that shaped the design** (measured December 2026):
- Embeddings: ~100 texts/min. The client throttles to 90/min, batches up to 100 texts
  per request, retries 429s honouring `retryDelay`, and fails fast with 429 when the
  daily quota is spent.
- Chat: 429s at ~6-8 calls/min, so all chat calls share a 5/min limiter
  (`GEMINI_CHAT_REQUESTS_PER_MINUTE`). That limiter, not the model, is most of an agent
  turn's time.
- `gemini-3.5-flash` allows only 20 requests/day. Quotas are per model, so chat uses
  Flash-Lite and vision keeps Flash.
- An invalid key is `400 API_KEY_INVALID` on Gemini; every provider maps it to **503**.

---

## API

Base URL `http://localhost:8000`; interactive docs at `/docs`.

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | DB, pgvector, row counts, stale-embedding check |
| `POST` | `/seed`, `/reindex` | Load the demo catalog (`?reset=true`); re-embed everything |
| `GET/POST` | `/suppliers`, `/suppliers/{id}` (+ `PATCH`, `DELETE`) | Supplier CRUD; `409` on duplicate GST number |
| `GET/POST` | `/products`, `/products/{id}` (+ `PATCH`, `DELETE`) | Product CRUD; create/patch re-index; filters `category, supplier_id, city, q, min_price, max_price, verified_only` |
| `GET` | `/products/categories` | Distinct categories |
| `POST` | `/products/{id}/reindex` | Rebuild one product's chunks |
| `GET` | `/search` | `q`, `mode=hybrid\|vector\|keyword`, `limit`, filters. One hit per product, each with a full citation |
| `POST` | `/ask` | `{question, filters?, top_k?}` → `{answer, grounded, citations, retrieved, rejected_citations, relevance_threshold, model, timings}` |
| `POST` | `/agent/chat` | `{thread_id, message, filters?}` → answer, citations, `steps`, `attempts`, `llm_calls`, `dropped_claims` |
| `POST` | `/agent/chat/stream` | Same turn as SSE: `tool_start`, `tool_end`, `validation`, `retry`, `token`, then `final` or `error` |
| `GET` | `/agent/threads/{thread_id}` | Conversation history from the checkpointer |
| `POST` | `/ingest/from-image` | multipart `file`, `supplier_id`, `hint?`, `moq?`, `source_url?`, `image_url?` → published product or draft |
| `GET` | `/ingest/categories` | The fixed taxonomy |
| `GET` | `/ingest/drafts` | Drafts awaiting review, with `review_reasons` |
| `POST` | `/ingest/drafts/{id}/approve` | Optional field edits; category must map to the taxonomy; publishes and embeds |
| `DELETE` | `/ingest/drafts/{id}` | Reject a draft |

Error contract: `404` unknown supplier/product · `409` duplicate image for a supplier ·
`413` image too large · `415` not a real JPEG/PNG/WebP/GIF (checked from the file's bytes,
before any model call) · `422` not a product listing (with the model's reason) · `429`
quota (daily vs per-minute is distinguished; `Retry-After` when known) · `502` upstream
failure · `503` provider not configured or key rejected.

```bash
curl "localhost:8000/search?q=mittens+that+blades+cannot+slice+through&limit=3"
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"What is the MOQ for the Kevlar gloves?"}'
uv run python -m scripts.sse_client demo-1 "Compare the LED high bay and flood lights"
curl -F file=@samples/pump_listing.png -F supplier_id=1 localhost:8000/ingest/from-image
```

---

## Evaluation

```bash
uv run python -m eval.run_eval retrieval   # recall@5/10, MRR: keyword vs hash vs Gemini vs hybrid
uv run python -m eval.run_eval fusion      # sweep hybrid keyword weight x ts_rank floor (cached)
uv run python -m eval.run_eval search      # /search latency
uv run python -m eval.run_eval ask         # /ask grounding + latency
uv run python -m eval.run_eval agent       # agent grounding + latency
uv run python -m eval.run_eval vision      # extraction accuracy on samples/
uv run python -m eval.run_eval effort      # listing input effort vs eval/listing_gold.json (free)
uv run python scripts/listing_timer.py     # stopwatch page for timing manual vs upload listings
uv run python -m eval.run_eval report      # rebuild eval/results/summary.md for free
```

Live steps save their results and are reused unless `--refresh` is given. Query
embeddings and vision outputs are cached on disk, so rebuilding the numbers costs no
quota. Method and caveats: [`docs/METRICS.md`](docs/METRICS.md).

---

## Project layout

```
app/
  main.py config.py db.py models.py schemas.py deps.py seed.py seed_data.py
  api/        health suppliers products search ask agent ingest admin   (routers)
  services/   embeddings  chunking  retrieval  rag  llm  vision  ingest  taxonomy
  agent/      graph.py (StateGraph)  tools.py  support.py (claim checks)  service.py (run/stream/memory)
alembic/versions/   0001 schema + HNSW · 0002 tsvector + GIN + embedding_model · 0003 draft review
frontend/src/       api/ (generated types + client)  pages/  components/  lib/ (SSE, errors, threads)
eval/               queries.json grounding.json vision_labels.json run_eval.py results/
scripts/            ingest_samples.py  sse_client.py  export_openapi.py
samples/            synthetic listing cards for the vision pipeline
docs/               PLAN.md  DESIGN.md  METRICS.md
```

Seed data: 12 suppliers, 45 products across 7 categories (pumps, safety gear,
packaging, textiles, LED lighting, machine parts, material handling) with Indian B2B
titles, specs, INR prices and MOQs. Company names and GST numbers are illustrative
fixtures, not real registrations.
