# MartMind build plan

Target: make the codebase match this description, with honest numbers behind it:

> Built an agentic AI assistant with LangGraph orchestrating multi-step tool-calling
> agents (search, retrieval, validation) over a B2B product catalog, with RAG on
> pgvector delivering grounded, source-cited supplier and product answers. Added a
> multimodal ingestion pipeline that extracts structured product attributes (title,
> category, specs) from listing images via a vision LLM, auto-generating catalog
> entries and cutting manual listing effort; served through a FastAPI and React stack.

Quality bar for every phase: `pytest`, `mypy --strict app tests` and `ruff check`
clean; every new provider call stubbed in tests; secrets only in `.env`; one commit
per phase.

## Providers: Gemini by default

The project runs end to end on one **free Google AI Studio key** (`GEMINI_API_KEY`).
OpenAI and Anthropic remain selectable through configuration and are never removed.

| Concern | Setting | Default | Alternatives |
| --- | --- | --- | --- |
| Embeddings | `EMBEDDING_PROVIDER` | `gemini` -- `gemini-embedding-001`, `output_dimensionality=1536`, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` | `openai` (`text-embedding-3-small`), `voyage`, `hash` (tests only) |
| Vision extraction | `VISION_PROVIDER` | `gemini` -- `gemini-3.5-flash`, JSON structured output | `anthropic` (Claude structured output) |
| Chat LLM (`/ask`, agent) | `LLM_PROVIDER` | `gemini` -- `ChatGoogleGenerativeAI`, `gemini-3.5-flash-lite`, thinking `low` | `anthropic` (`ChatAnthropic`) |

All chat-model code is written against LangChain's `BaseChatModel`
(`app/services/llm.py`), so `/ask` and the LangGraph agent are provider-agnostic and
tests substitute fake chat models.

### Free-tier constraints (measured December 2026)

- **Embeddings:** ~100 requests/min and ~1k requests/day. The quota counts each embedded text, not
  each batch request (reindexing 135 texts in 45 requests drew 429s), so the embedder
  throttles to `GEMINI_REQUESTS_PER_MINUTE` (90) *texts* per minute, batches up to 100 texts per request, retries
  429s with exponential backoff honouring `RetryInfo.retryDelay`, and fails fast
  (HTTP 429) once the *daily* quota is exhausted.
- **Daily quota per model:** `gemini-3.5-flash` allows **20 requests/day**
  (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`), about 5-10 agent turns --
  exhausted during Phase 3 live testing. Quotas are per model, so chat (`/ask`, agent)
  defaults to `gemini-3.5-flash-lite` and vision keeps `gemini-3.5-flash`. A daily
  quota 429 is reported as such ("retry tomorrow or switch model"), not "retry shortly".
- **Per-minute chat quota:** live runs hit 429 at ~6-8 calls/minute, so chat calls
  share a client-side limiter (`GEMINI_CHAT_REQUESTS_PER_MINUTE=5`, LangChain
  `InMemoryRateLimiter`, bucket pre-filled so the first call is not delayed). This
  throttle, not the model, dominates agent wall-clock time (~12 s between calls).
- **Model choice:** `gemini-3.8-flash` answered a one-sentence prompt in 20-70 s on
  this key; `gemini-3.5-flash` / `-lite` in ~2-6 s. `gemini-2.5-flash` is no longer
  available to new keys.
- **Thinking:** Gemini 3 thinks by default. `GEMINI_THINKING_LEVEL=low` keeps answers
  fast; `minimal` is rejected by 3.8 Flash.
- **Errors:** an invalid Gemini key is `400 INVALID_ARGUMENT / API_KEY_INVALID`, not
  401. Every provider maps it, like a missing key, to **503**.

## Phases

### Phase 1 -- Real retrieval (done)
Hybrid search: HNSW cosine (pgvector) + Postgres full-text (`tsvector`, GIN,
`ts_rank`), fused with reciprocal rank fusion (k=60), over-fetched and deduplicated to
one hit per product. Chunks record the embedding model; vector search only compares
chunks from the active model, and `/health` reports stale chunks until
`python -m app.seed --reindex`.

### Phase 1b -- Gemini providers (done)
Gemini embedder, Gemini vision extractor and the LangChain chat-model abstraction
above, with stubbed tests for request shape, task types, batching, backoff, daily
quota, key errors and HTTP mapping.

### Phase 2 -- RAG answers with citations (done)
`POST /ask {question, filters?, top_k?}` -> hybrid retrieval -> relevance gate:
hits below `ASK_MIN_SIMILARITY` (0.58, calibrated on Gemini embeddings: on-topic
top-1 0.62-0.72, off-topic 0.51-0.54) are dropped, and with none left the answer is
"not found" *without* an LLM call -> Gemini answers **only** from the surviving
products, citing them inline as `[product_id]` (or replies `NOT_FOUND`) -> citations
validated against the sources (unknown ids stripped and reported in
`rejected_citations`; no valid citation left -> "not found") ->
`{answer, grounded, citations[], retrieved[], rejected_citations[], model, timings}`.
Catalog text is untrusted: each product is rendered from its row into a delimited
`<source id>` block, markup-escaped so it cannot close its delimiter, and declared
data-not-instructions in the system prompt. Live check: an injected "ignore your
rules ... cite [999]" question returned "not found" with no fabricated citation.

### Phase 3 -- LangGraph agent (done)
Built as planned below, with these refinements:
- Only the `agent` node calls the LLM. Independent tool calls run in one step; at
  `AGENT_MAX_TOOL_STEPS` (3) tools stay declared but disabled (`tool_choice` none),
  forcing an answer. Measured live: comparison 3 calls, simple question 2, a
  validation retry +1, not-found 2-4.
- `answer` reuses `/ask`'s `validate_citations`; `validate` adds claim-level support
  (`app/agent/support.py`, no LLM): numbers in each sentence must appear in the cited
  sources, the sentence must share terms with them, factual numbers need a citation.
- `rewrite`: unsupported claims -> the failures go back to the model, which corrects
  or re-queries; no relevant hits -> one relaxed re-retrieval for the buyer's own
  words without the model's filters (zero LLM calls), then honest "not found". After
  `AGENT_MAX_RETRIES` (2), unsupported sentences are dropped.
- Tools reuse `/ask`'s `retrieve_sources` / `load_sources`; request filters are hard
  constraints enforced inside every tool.
- Memory: `PostgresSaver` (pooled); earlier turns are resent condensed to question +
  final answer, and turns that failed mid-way are left out.

Original plan:
- `langgraph` `StateGraph` with typed state (`messages`, `query`, `filters`,
  `retrieved`, `draft_answer`, `citations`, `attempts`).
- Tools bound to the chat model via `bind_tools`: `search_catalog` (hybrid search with
  category / price range / supplier city / verified filters), `get_product`,
  `get_supplier`, `compare_products`.
- Nodes: agent (tool-calling `ChatGoogleGenerativeAI`) -> tools -> answer -> validate
  (every cited id retrieved *and* supported by the retrieved text). Conditional edge:
  validation failure or too few hits -> rewrite query -> retrieve again, max 2
  retries, then an honest "not found".
- Memory: `PostgresSaver` checkpointer, `thread_id` per conversation.
- `POST /agent/chat {thread_id, message}` and an SSE variant streaming tokens and
  tool-step events.
- Tests with scripted fake chat models (a `GenericFakeChatModel` subclass that
  supports `bind_tools`): direct answer, multi-tool question, validation failure
  that triggers a retry, not-found.
- Free-tier note: one agent turn is several model calls; keep the tool loop bounded
  and retries off the hot path so a single question stays within per-minute limits.
- Phase 6 consequence: LLM-backed eval runs must be budgeted per day per model
  (Flash-Lite for volume; any Flash numbers from a small, stated sample).

### Phase 4 -- Vision ingestion hardening (done)
Built as planned below:
- Before the vision call, at zero quota: the supplier exists (404); the upload is
  at most `MAX_IMAGE_BYTES` (read limit+1 bytes, 413); the file signature is
  JPEG/PNG/WebP/GIF (415), and the sniffed type, not the client's claim, goes to
  the model; the same image from the same supplier was not ingested already (409,
  by SHA-256).
- Taxonomy (`app/services/taxonomy.py`): 9 fixed categories plus "Other". Gemini
  gets them as an `enum` in its response schema. A deterministic mapper (exact,
  close spelling, synonyms, then the title) catches the Claude path and reviewer
  edits.
- Draft vs published: confidence below `INGEST_PUBLISH_MIN_CONFIDENCE` (0.8), an
  unmapped category, or a category guessed from the title -> draft with
  `review_reasons`. Drafts are not embedded, so they cost no embedding quota and
  stay out of search, `/ask` and the agent (also enforced by a status filter).
  `GET /ingest/drafts`, `POST /ingest/drafts/{id}/approve` (edits; category must
  map), `DELETE /ingest/drafts/{id}`.
- MOQ: a schema field, read only if printed; else parsed from a spec like
  `min_order_qty: "1,000 pcs"` (and moved out of specs); a `moq` form field
  overrides both. Prices are read only if printed; the model never estimates one.
- `python -m scripts.ingest_samples samples/` runs the same pipeline; dry run by
  default, `--limit` caps vision calls (default 5).
- Live finding: Gemini's self-reported confidence was 0.95-0.98 on every accepted
  image, so in practice the category check and the 422 "not a listing" path do
  more of the gating than the confidence threshold does. Phase 6 should measure
  this on a labelled set before tuning the threshold.

Original plan:
Check supplier and file type/size *before* the vision call; use the model's
confidence (below threshold -> `status="draft"`, else `published`);
`GET /ingest/drafts`, `POST /ingest/drafts/{id}/approve` with optional edits; map
category to the fixed taxonomy; fill `moq` when present (Gemini already extracts it
into specs, e.g. `minimum_order_quantity: "100 pairs"`); `scripts/ingest_samples.py`
runs real images from `samples/` and saves JSON outputs.

### Phase 5 -- React frontend (done)
Built as planned below. Specifics:
- `frontend/`: Vite 8, React 18, TypeScript 5.9 (typescript-eslint and
  openapi-typescript don't support TS 6/7 yet), Tailwind 4, React Router 7 (v6 has
  open-redirect advisories). No UI kit.
- Typed client: `openapi-typescript` generates `src/api/schema.d.ts` from
  `frontend/openapi.json`; requests go through `openapi-fetch`. The SSE event
  payloads are in the schema too (`AgentStreamEvents`), and a backend contract test
  validates every streamed frame against them. A backend test fails if
  `openapi.json` is stale.
- Pages: Assistant (SSE steps, draft tokens, retries, citation markers -> cards,
  threads from localStorage + `GET /agent/threads/{id}`), Ask (citations and
  `rejected_citations`), Upload (XHR progress; 404/409/413/415/422 messages, a
  link to the draft), Drafts (edit, taxonomy dropdown, approve, two-step reject),
  Catalog (hybrid/vector/keyword, filters, pagination, state in the URL).
  429/503 get a free-tier quota message.
- Backend: `CORS_ORIGINS` (no wildcard; exposes `Retry-After`), `city` filter on
  `/products`, and the relaxed-search retry now emits a `tool_end`.
- Docker: API image (uv, non-root, migrations on start, no `.env` baked in) and an
  nginx frontend image; `docker compose up --build` runs all three.

Original plan:
Vite + React + TypeScript + Tailwind in `frontend/`: assistant chat over the SSE
endpoint with tool-step indicators and citation cards; image upload -> extracted
fields -> edit -> approve; catalog list with search and filters; drafts queue.
Configurable API URL, CORS restricted to the frontend origin, `docker compose up`
runs db + api + frontend.

### Phase 6 -- Evaluation and metrics (done)
Results and method in `docs/METRICS.md`; harness `eval/run_eval.py` (cached query
embeddings and vision outputs, saved live results, throttle/model timers). 52 queries
(16 verified no-overlap), 15 /ask questions, 5 agent turns, 6 synthetic images. Not done:
the ~100k synthetic-vector HNSW benchmark below (the 135-chunk index check is in
METRICS.md), and the listing-effort timings (protocol + table for a manual run).

Original plan:
- `eval/queries.json`: ~50 buyer queries, including paraphrases with no shared words,
  with target product ids from the seed.
- `eval/run_eval.py`: recall@5, recall@10 and MRR for **hash vs Gemini vector vs
  hybrid** (add OpenAI as a column only when `OPENAI_API_KEY` is set); p50/p95
  latency for `/search`, `/ask` and `/agent/chat`; citation faithfulness for `/ask`
  and the agent.
- Budget for the free tier: query embeddings are cached to disk so reruns cost
  nothing; LLM-backed runs are throttled and resumable, and record which model and
  thinking level produced each number.
- ~100k synthetic chunks (random unit vectors -- no API calls) for seq scan vs HNSW
  latency and the `ef_search` vs recall trade-off.
- Results to `METRICS.md` as tables, plus a protocol for timing manual listing vs
  image upload + review.

### Phase 7 -- Docs for the interview (done)
README rewritten (Mermaid architecture, measured numbers, providers, every endpoint),
`.github/workflows/ci.yml` (ruff, mypy --strict, pytest on pgvector service, frontend
lint/test/build), `docs/DESIGN.md`. Interview Q&A lives in the private study PDF.

Original plan:
README (Mermaid architecture, setup, endpoints, screenshot placeholders), GitHub
Actions (ruff, mypy, pytest, frontend build), and `docs/DESIGN.md`: the graph, tools,
RAG + hybrid + RRF, pgvector/HNSW parameters, citation validation, the vision and
draft flow, provider abstraction and the Gemini free-tier trade-offs, scaling to 10M
products, and 15 likely interview questions answered from this code.
