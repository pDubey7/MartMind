# MartMind metrics

All numbers below were measured on **2026-12-10** on a laptop, against the seeded
catalog (**45 products, 12 suppliers, 135 chunks**), with a **free-tier Google AI
Studio key**. Raw results are in `eval/results/*.json`; the harness is
`eval/run_eval.py`. Rebuilding the tables from saved results costs no quota:

```bash
uv run python -m eval.run_eval retrieval   # free after the first run (cached query embeddings)
uv run python -m eval.run_eval search      # 52 live embedding calls
uv run python -m eval.run_eval ask         # <= 15 chat calls (gemini-3.5-flash-lite)
uv run python -m eval.run_eval agent       # 5 agent turns (15 chat calls this run)
uv run python -m eval.run_eval vision      # <= 5 vision calls (gemini-3.5-flash), cached
uv run python -m eval.run_eval effort      # listing input effort from cached drafts, free
uv run python -m eval.run_eval report      # rebuild eval/results/summary.md, free
```

Models: embeddings `gemini-embedding-001` (1536-d), chat `gemini-3.5-flash-lite`
(thinking `low`), vision `gemini-3.5-flash`. Quota spent producing this page:
~130 embedding calls, 29 chat calls, 5 vision calls (plus 52 embedding calls on
2026-12-10 from an accidental cache wipe; the fusion sweep and effort scoring
cost nothing).

**Read these numbers with the sample sizes in mind.** The catalog is small and I
wrote the queries myself, so retrieval scores are an upper bound, not a production
estimate. The live samples (15 `/ask` questions, 5 agent turns, 6 synthetic images)
are deliberately small to stay inside free-tier quotas.

---

## 1. Retrieval quality

**Dataset.** `eval/queries.json`: 52 buyer queries, each labelled with the
product id(s) that should come back (ids follow the seed order; the harness checks
that before it runs). Three kinds:

| Kind | n | What it is | Example |
|---|---|---|---|
| keyword | 17 | Uses the product's own words | "deep groove ball bearing 6205" |
| paraphrase | 19 | Buyer wording, some words shared | "pump to move acid in an electroplating plant" |
| no_overlap | 16 | **Shares no indexed word with the target product** | "mittens that blades cannot slice through" -> Kevlar gloves |

"No shared words" is checked, not assumed: for each no_overlap query the harness
runs the query through the same Postgres text parser and English stemmer as the index
(`to_tsvector('english', ...)`) and checks that none of the resulting lexemes occurs in
the target product's `search_tsv`. All 16 pass (`no_overlap_verified: true`).

**Metrics.** For each query, take the top 10 products (one per product, as the API
returns them).
- **recall@k**: of the relevant products, the share that appear in the top k.
  Averaged over queries.
- **MRR@10**: 1 / position of the first relevant product (0 if absent). 1.0 means the
  right product was always first; 0.5 means on average it was second.

**Retrievers compared** (same 135 chunks, same queries):
- *keyword*: Postgres full-text search (`ts_rank` over the GIN-indexed `search_tsv`).
- *hash vector*: the offline test embedder (hashed word counts, no meaning), exact
  cosine in memory. It shows what a "vector search" without a semantic model gets.
- *Gemini vector*: pgvector cosine distance on Gemini embeddings.
- *hybrid (plain RRF)*: the first default: Gemini vector + keyword fused with
  reciprocal rank fusion (k = 60, both lists weighted 1.0), one chunk per product.
- *hybrid (tuned)*: the current default: the same, but the keyword list has RRF
  weight 0.75 and only keyword hits with `ts_rank >= 0.03` take part (section 1.1).

| Retriever | recall@5 | recall@10 | MRR@10 | no_overlap recall@10 | no_overlap MRR |
|---|---|---|---|---|---|
| keyword | 0.673 | 0.673 | 0.659 | **0.000** | 0.000 |
| hash vector | 0.673 | 0.750 | 0.587 | 0.312 | 0.098 |
| **Gemini vector** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |
| hybrid, plain RRF (before) | 0.962 | 1.000 | 0.847 | 1.000 | 0.534 |
| **hybrid, tuned (default)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |

Per kind (recall@5 / MRR@10):

| Retriever | keyword (17) | paraphrase (19) | no_overlap (16) |
|---|---|---|---|
| keyword | 1.000 / 1.000 | 0.947 / 0.908 | 0.000 / 0.000 |
| hash vector | 1.000 / 1.000 | 0.842 / 0.629 | 0.125 / 0.098 |
| Gemini vector | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| hybrid, plain RRF | 1.000 / 1.000 | 1.000 / 0.974 | 0.875 / 0.534 |
| hybrid, tuned | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

**What this says, in plain words.**
- Semantic embeddings are what make paraphrases work: keyword search finds **none**
  of the 16 no-overlap queries; Gemini vectors find all 16 at rank 1.
- **Plain hybrid was worse than vector-only.** On no-overlap queries the keyword
  retriever still returns *something*: it matches incidental words, e.g. "lamp
  **powered** by sunshine" matches pumps, because "power" is a pump spec key. Plain RRF
  gives that wrong list the same weight as the correct vector list, so the right product
  dropped to rank 2-4 (still in the top 10, hence recall@10 = 1.0 but MRR 0.53).
- **Tuned hybrid fixes it** (section 1.1): those incidental matches have a low
  `ts_rank`, so a floor removes them, and a lower weight keeps a surviving weak list
  from outvoting the vector list. Hybrid now ties vector-only (MRR 1.00) while keyword
  hits still reorder 9 of the 52 top-10 lists below the first result. Keyword search is
  kept for what this set doesn't test: exact model numbers or SKUs ("6205 ZZ",
  "HGR20"), which embeddings can blur.
- Ceiling effect: with 45 products, 1.000 for Gemini vector means "the task is easy at
  this scale", not "retrieval is solved".

### 1.1 Tuning hybrid fusion

`python -m eval.run_eval fusion` reruns all 52 queries through `search_chunks` for
every pair of keyword weight × `ts_rank` floor below, using the cached query
embeddings (**0 new API calls**). The vector list always has weight 1.0.

**How `ts_rank` values look here.** Across all keyword hits for the 52 queries:
median 0.015, 75th percentile 0.025, 90th 0.040, max 0.078. A hit on one
incidental word sits at the bottom of that range; a query naming the product's own
terms scores several times higher.

MRR@10 over all 52 queries (rows: keyword weight; columns: `ts_rank` floor):

| weight \ floor | 0 | 0.01 | 0.02 | 0.025 | **0.03** | 0.05 | 0.1 |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.847 | 0.875 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 |
| **0.75** | 0.847 | 0.875 | 0.990 | 1.000 | **1.000** | 1.000 | 1.000 |
| 0.5 | 0.848 | 0.877 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.3 | 0.901 | 0.920 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.2 | 0.934 | 0.934 | 0.990 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.1 | 0.971 | 0.971 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0 (= vector only) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

What each lever does on its own:
- **Weight only** (floor 0): lowering it helps slowly, 0.85 → 0.97 at weight 0.1, and
  only weight 0 (no keyword at all) reaches 1.00.
- **Floor only** (weight 1.0): a floor of 0.025 already reaches 1.00. The floor does
  most of the work, because the harmful hits are exactly the weak ones.

**Choosing among ties.** 25 settings with weight > 0 reach MRR 1.00, so the rule
(written in `run_fusion` before choosing) is:
1. highest MRR@10 over all 52 queries;
2. not on the edge of that plateau: all four grid neighbours also score 1.00, so a
   small change in either knob doesn't lose it (this excludes floor 0.025 and weight 1.0);
3. keeps the most keyword signal: the keyword list still changes the most top-10 lists
   compared with vector-only. Floors of 0.05 and above change at most 1 of 52 lists,
   which is vector search with extra steps;
4. then the higher weight.

Result: **weight 0.75, floor 0.03**, now the default (`hybrid_keyword_weight`,
`hybrid_keyword_min_rank` in `app/config.py`). It keeps 19% of keyword hits and still
changes 9 of 52 top-10 lists, all below rank 1. Keyword-only mode (`mode=keyword`) is
not affected by the floor.

**Caveats.**
- The setting was tuned and evaluated on the **same 52 queries**, so 1.00 is
  optimistic. With no held-out set, the honest claim is "the plain-RRF loss went away
  and nothing else got worse", not "hybrid is perfect".
- `ts_rank` (default normalisation) depends on chunk length and catalog wording, so
  the floor is specific to this corpus. On a new catalog, rerun the sweep. Rank-based
  gating, such as fusing the keyword list only if its top hit is strong, would travel
  better.
- `/ask` and agent results (sections 2-3) were measured with plain RRF and not re-run,
  to save chat quota. Their retrieval top-5 only changes where plain RRF ranked a wrong
  product first.
- Latency is unchanged: the floor is one more `WHERE` term in the same keyword query.

**Index check** (`EXPLAIN ANALYZE` in the same run): at 135 chunks Postgres
chooses a **sequential scan** for the vector query (0.9 ms, exact), because scanning
135 rows is cheaper than walking the HNSW graph. With `enable_seqscan=off` it uses
`ix_product_chunk_embedding_hnsw` (13.5 ms on a cold index). Keyword queries use the GIN
index (`Bitmap Index Scan on ix_product_chunk_search_tsv`, 0.05-0.7 ms). The HNSW index
is there for when the catalog grows. At this size it is not on the hot path.

---

## 2. Latency

**How it was measured.** The harness drives the real FastAPI app in-process with
FastAPI's `TestClient`: real routing, validation, Postgres and real Gemini calls. Only
the loopback network hop is skipped. It wraps timers around (a) our own client-side
free-tier rate limiters, (b) the Gemini embedding call and (c) the Gemini chat call. So
every request splits into **throttle** (our limiter deliberately sleeping), **model/API**
time, and **the rest** (database, LangGraph, JSON). Requests run one after another,
like one user. p50/p95 are nearest-rank: sort the n timings and take the
`ceil(0.95 * n)`-th, so p95 of 15 runs is the slowest one and p95 of 52 is the 50th.
Nearest-rank never reports a value that was not observed.

| Endpoint | n | p50 | p95 | Where the time goes |
|---|---|---|---|---|
| `GET /search?mode=keyword` | 52 | **10 ms** | 12 ms | all database |
| `GET /search` (hybrid) | 52 | **829 ms** | 1,086 ms | Gemini query embedding p50 799 ms; everything else p50 **23 ms** |
| `POST /ask` | 15 | **11.1 s** | 24.6 s | over the 14 calls that reached the LLM: **59% throttle**, 33% model, 7% embedding |
| `POST /ask` (relevance gate said "not found", no LLM) | 1 | 1.6 s | - | embedding + DB |
| `POST /agent/chat` | 5 | **35.9 s** | 47.5 s | **62% throttle**, 35% model, 3% embedding |

**Throttle vs model, in plain words.** The free tier allows only a handful of chat
calls per minute. Live runs drew 429s at 6-8/min. So the app spaces chat calls 12 s
apart (`GEMINI_CHAT_REQUESTS_PER_MINUTE=5`). The model itself is fast: `/ask` model
time p50 **2.4 s** (range 1.1-15.1 s, one slow outlier). The first `/ask` of the run,
with no wait, took 2.3 s end to end. An agent turn makes 2-4 chat calls (15 calls over 5
turns), so it pays the 12 s spacing 1-3 times. On a paid tier with the limiter set to 0,
the same turns would take roughly the model share: **~12 s p50 instead of ~36 s**. That
is an estimate from the measured split, not a measured run.

Search embedding throttle: 52 hybrid searches waited 1.2 s in total (90 texts/min
limiter), i.e. negligible.

---

## 3. Grounding (citations and "not found")

**Dataset.** `eval/grounding.json`: 15 `/ask` questions:
- 10 **answerable**: correct = grounded answer, the expected product cited, and the
  expected fact present (e.g. price "16800", pH "1-14", "Ahmedabad").
- 4 **unanswerable** (air compressors, laptops, office chairs, basmati rice):
  correct = "not found" with no citation.
- 1 **not listed** (warranty of a panel light that lists none): correct = "not found",
  or saying it isn't listed **without inventing a warranty**.

Plus 5 **agent turns** (a follow-up in the same thread, a comparison, a not-found, a
filtered request).

| Measure | /ask (15) | agent (5 turns) |
|---|---|---|
| Correct per the rules above | **15/15** | **5/5** |
| Answerable answered with the right product and fact | 10/10 | 4/4 |
| Correct "not found" | 5/5 (4 unanswerable + not-listed) | 1/1 |
| Citations pointing to a retrieved product | 10/10 | 5/5 |
| Fabricated ids caught by the validator (`rejected_citations`) | 0 | - |
| Claims passing the claim-level checker | 27/28 | 9/9 |
| LLM calls | 14 (the relevance gate skipped 1) | 15 (2-4 per turn), 0 validation retries |

**How "citation validity" was measured.** Every `[product_id]` in the final answer is
compared with the products retrieval returned for that request. The code guarantees this
(unknown ids are stripped and listed in `rejected_citations`), so the more informative
number is how often the model *tried* to cite something it was not given: 0 times in
this sample.

**How "claim support" was measured.** The same checker the agent uses in its
`validate` node (`app/agent/support.py`, no LLM) was run on every answer. Each sentence
or bullet is a claim. Every number in it must appear in the sources it cites, and it
must share content words with them. The one flagged `/ask` claim is a **false
positive**: an uncited bold header repeating the product title "Hydraulic Pallet Truck
2.5 Ton", where "2.5" counts as an uncited number. `/ask` itself only validates ids;
claim checking runs in the agent.

**Not exercised in this sample:** a validation retry. None of the 5 live turns
needed one. The retry path (unsupported claim -> correction -> revalidate, and the
relaxed re-search) is covered by scripted-model tests in `tests/test_agent.py`. Phase 3
live testing saw it cost +1 LLM call.

**Observation:** the relevance gate (cosine >= 0.58) stopped only 1 of 5 not-found
questions before the LLM. The other 4 retrieved something above the threshold
(e.g. rice -> HDPE sacks for grain), and the model correctly answered `NOT_FOUND`. So
the model, not the gate, did most of the not-found work here.

---

## 4. Vision extraction

**Images.** The 6 files in `samples/`. **All are synthetic listing cards drawn with
ImageMagick, not real product photos.** `samples/real/` does not exist, so there are
no real photos in this run. Labels (`eval/vision_labels.json`) are exactly what is
printed on each card.

**How it was scored.** Each image went through the production pipeline
(`check_upload` -> one `gemini-3.5-flash` call -> taxonomy mapping, MOQ filling,
draft/publish decision) without saving anything. For the 3 listing cards:
- **category**: the mapped taxonomy category is the expected one.
- **price**: equals the printed price, or is null when none is printed (the rotavator
  card prints no price, so a correct extraction must *not* invent one).
- **MOQ**: equals the printed MOQ.
- **spec facts**: each printed fact ("SS-304", "120 LPM", "EN 388", "boron steel", ...)
  appears in the extracted title or spec values, ignoring case, spacing and hyphens.

| Field | Result |
|---|---|
| Outcome (published / 422 / 415 as expected) | **6/6** |
| Category | 3/3 |
| Price (incl. no invented price) | 3/3 |
| MOQ | 3/3 |
| Spec facts | **14/14** |
| Vision latency per image | 10.7-15.8 s |
| Self-reported confidence | 0.95 on all three listings |

The two non-listings (a sales chart, an unlabelled drawing) were rejected with 422 and a
reason. The renamed text file was rejected with 415 **before** any model call.
**Caveat:** clean printed text on a plain background is the easy case. These numbers
show the pipeline works end to end. They do not estimate accuracy on real phone
photos. Confidence was 0.95 everywhere, so it does not discriminate, and the
category/422 checks do the gating (as Phase 4 noted).

---

## 5. Listing effort

Two kinds of evidence, kept apart: **input-effort proxies** that a script can measure
objectively (section 5.1, measured), and **human time** (section 5.2), which only a
person with a stopwatch can produce. No time below is simulated: a script typing into
a form isn't a real person.

### 5.1 Input effort: typing a listing vs correcting the draft (measured)

`python -m eval.run_eval effort`: **0 API calls**. It scores the drafts the image
pipeline produced (the saved, cached vision outputs from section 4) against
`eval/listing_gold.json`.

**Samples.** The 3 images that are product listings: pump, gloves and rotavator
blade. All are **synthetic** cards with clean printed text (section 4). The other 3
samples aren't listings: one is rejected before the model and two by it, so a person
would list nothing for them. `samples/real/` doesn't exist yet. Images added there
with a gold sheet are scored the same way, with at most 5 new vision calls per run.

**The gold sheet** is what a person would type to list each card by hand, written from
the text printed on it: the title as printed; the category from the fixed taxonomy;
price and MOQ only where printed; and one spec per printed fact ("2 inch outlet" →
*Outlet size: 2 inch*). Splitting the printed line into specs is a judgment call, so
the sheet is in the repo to check. I wrote it after I had seen the model's outputs.

**How each field is scored** (`eval/effort.py`, 11 unit tests):
- *Manual characters*: what typing the gold listing costs: title, price and MOQ as
  digits, and each spec as key + value. Category is a dropdown, so it's 1 selection and
  0 characters. Description is optional in the form and has no gold value, so it isn't
  counted, even though the draft fills it in for free.
- *Correct* means equal ignoring case and spacing. *Acceptable* means the draft
  contains the gold value and every extra word is also printed on the card. For
  example, "Nitrile palm coating" for a printed "nitrile palm coating": a reviewer
  wouldn't edit it, so it needs 0 corrections.
- *Incorrect* or *missing* fields cost their Levenshtein edit distance to the gold
  value, capped at retyping the field. An invented value (such as a price that isn't
  printed) or a spec row with words not on the card counts as a correction to delete.
- *Strict* corrections demand the gold wording exactly (for example, splitting the
  rotavator's merged "Fits 42-blade tillers, tractor-mounted rotary tillers" into two
  rows). They are an upper bound for a pedantic reviewer.
- *Corrections before approval* = fields a reviewer must touch: incorrect + missing +
  invented + unsupported extra rows.

| Image | Required fields | Auto-filled correct | Incorrect | Missing | Invented | Manual chars | Correction chars (strict) | Corrections |
|---|---|---|---|---|---|---|---|---|
| pump_listing.png | 10 | 10 | 0 | 0 | 0 | 128 | 0 (0) | 0 |
| gloves_listing.jpg | 8 | 8 | 0 | 0 | 0 | 103 | 0 (8) | 0 |
| agri_listing.png | 8 | 8 | 0 | 0 | 0 | 124 | 0 (36) | 0 |
| **total / average** | **26** | **26** | **0** | **0** | **0** | 355 / **118** | 0 (44) / **0 (15)** | **0** |

Required fields = title + category + MOQ + each printed spec, plus price where one is
printed (the blade card has none, and the model correctly left it blank).

**What this says, in plain words.**
- To list these three cards by hand, a person types about **118 characters** and makes
  1 dropdown choice per listing. Correcting the drafts took **0 characters and 0
  corrections**. 26 of 26 required fields were filled correctly, with none missing and
  nothing invented.
- With the strict reading it is still 15 characters per listing on average, so
  **88-100% of the typing is saved**.
- This measures **input effort, not wall-clock time**. Flow B still includes the
  model's 11-16 s per image (section 4) and the time a person spends *reading* the
  draft to check it, which this proxy can't see. The time question is section 5.2.
- With 3 synthetic cards with clean text, the result is a best case, not an average.
  Real photos (glare, angles, handwritten prices, several products in one frame) are
  where corrections will show up.

### 5.2 Human time: manual form vs upload + review (for you to run)

`uv run python scripts/listing_timer.py --n 5` with the API running, then open
http://127.0.0.1:8765. The page shows a stopwatch and:
- **A (manual)**: press Start; the image appears and the clock runs. Type the listing
  into the form and Save. The clock stops when `POST /products` succeeds.
- **B (upload + review)**: press Start, upload the image, fix the prefilled form, and
  approve. The clock stops when the draft is approved or the corrections are saved. The
  model's wait is recorded separately, and fields you changed are counted
  automatically.

It suggests alternating A and B so learning effects cancel out. Use each image once
per flow, and practise both flows once before recording. Each run goes to
`eval/results/listing_timing.json`, and the table below is rewritten from those runs.
By default the listing is deleted after recording, so the eval catalog doesn't change.
Quota: A makes 1 embedding call; B makes 1 vision call and 1 embedding call, plus 1 more
embedding call if you correct a listing that was auto-published (it's re-indexed).

<!-- listing-timing:start -->
Recorded runs: 0 (A: 0, B: 0). Written by `scripts/listing_timer.py`; times are a person's, measured with its stopwatch.

| # | Image | A: manual (s) | B: upload + review (s) | B: model wait (s) | B: fields corrected |
|---|---|---|---|---|---|
| | *no runs recorded yet* | | | | |

Time reduction, median (A - B) / A: not measured yet
<!-- listing-timing:end -->

---|---|---|---|---|---|---|
| 1 | | | | | | |
| 2 | | | | | | |
| 3 | | | | | | |
| 4 | | | | | | |
| 5 | | | | | | |
| 6 | | | | | | |
| 7 | | | | | | |
| 8 | | | | | | |
| 9 | | | | | | |
| 10 | | | | | | |
| **median** | | | | | | |

Report: median time per listing for A and B, and the reduction `(A - B) / A`. Note that
B includes ~11-16 s of model time per image (measured above), so on clean labels the
saving comes from not typing specs.

---

## How to say it in an interview

- *Retrieval*: "On 52 labelled queries, including 16 that share no word with the
  product, Gemini vectors got recall@10 1.0 and MRR 1.0. Keyword search got 0 on the
  no-overlap set. My first hybrid default lowered MRR to 0.85, because plain RRF
  weights a noisy keyword list equally. I swept keyword weight against a ts_rank floor
  on cached embeddings: the floor does most of the work, and weight 0.75 with floor 0.03
  brings hybrid back to 1.00 while keyword still matters for exact terms. It's tuned on
  the same set, so I'd confirm it on a held-out set."
- *Latency*: "Hybrid search is ~830 ms p50, and 800 of that is the embedding API. The
  database part is ~10-25 ms. Agent turns are ~36 s p50 on the free tier, but I timed the
  limiter separately: 62% is my own throttle for the 5-requests-per-minute quota, and the
  model is about a third."
- *Grounding*: "15/15 on a mixed answerable/unanswerable set, 0 fabricated citations,
  and 27 of 28 claims passed an automatic number-and-term check. The one failure was a
  false positive I can explain."
- *Vision*: "6/6 outcomes and 14/14 printed spec facts on synthetic cards, with no
  invented price. Real photos are untested, and I say so."
- *Listing effort*: "I measured input effort, not time. Against a gold sheet written
  from what's printed on each card, typing a listing by hand is about 118 characters
  plus a category pick. Correcting the draft took 0 characters and 0 corrections on all
  3 synthetic cards, 26 of 26 fields right, and at most 15 characters per listing under a
  strict reading. Human timing has a stopwatch tool and a table, and it's empty until
  someone runs it."
