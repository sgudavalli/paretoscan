# Semantic Querying in PostgreSQL via LM-Produced Embeddings

Task: t_9fe0b568 — Research Semantic Querying capabilities within PostgreSQL using
language models.

Scope note: "semantic querying" here means retrieving/ranking rows by
meaning/intent using LM-produced vector representations, as opposed to exact
syntax/keyword matching — plus the adjacent question of using LMs *inside* the
query path itself (NL→SQL, in-database LLM calls). Findings below are grouped
established / active-research / hypothesis per the program's workflow. LM/embedding
provider policy for any experiment built from this doc: LM Studio (local) or
OpenRouter (cloud) only — no Ollama, no raw provider SDKs.

## 1. Established technique: pgvector as the baseline vector layer

pgvector is the de facto standard extension for storing and querying
embeddings inside Postgres: a `vector` column type, distance operators
(`<->` L2, `<=>` cosine, `<#>` inner product), and two ANN index types.

- **IVFFlat**: clusters vectors into `lists` partitions, probes `nprobe` of
  them at query time. Fast to build, must be *rebuilt* (not just refreshed)
  as data grows to keep clusters balanced. Build time scales with `lists`;
  e.g. on the 1M-vector/128-dim SIFT set, lists=100 builds in ~0.6 min vs
  ~3.6 min at lists=4000 (Katz, pgvector HNSW post [1]).
- **HNSW**: graph-based, no separate "list count" tuning, incrementally
  updatable, higher build cost and memory but better recall/latency at
  query time. AWS's benchmark on ~58K rows/1536-dim: HNSW build ~81s vs
  IVFFlat ~15s, but HNSW query ~1.5ms vs IVFFlat ~2.4ms vs a sequential
  scan's ~650ms [2]. Google Cloud's summary: HNSW query latency beats
  IVFFlat at the cost of build time/memory, and unlike IVFFlat doesn't need
  periodic rebuilds as data changes [3].
- Defaults `m=16, ef_construction=64` are reported as reasonable starting
  points for HNSW in production guidance [2].

Established takeaway: for a corpus that fits comfortably in memory and where
query latency matters more than write/index-build latency, HNSW is the
default choice; IVFFlat remains relevant when build/rebuild cost or memory at
build time is the binding constraint.

Sources:
[1] Jonathan Katz, "An early look at HNSW performance with pgvector" — https://jkatz05.com/post/postgres/pgvector-hnsw-performance/
[2] AWS DB Blog, "Optimize generative AI applications with pgvector indexing" — https://aws.amazon.com/blogs/database/optimize-generative-ai-applications-with-pgvector-indexing-a-deep-dive-into-ivfflat-and-hnsw-techniques/
[3] Google Cloud Blog, "Faster similarity search performance with pgvector indexes" — https://cloud.google.com/blog/products/databases/faster-similarity-search-performance-with-pgvector-indexes

## 2. Established technique: vector quantization to cut memory/storage cost

pgvector ≥0.7 adds `halfvec` (16-bit float, scalar quantization) and bit-type
binary quantization on top of the base `vector` type.

- `halfvec`: ~2x storage reduction, index build speedup (fewer index pages to
  touch), and **near-zero recall loss** in controlled benchmarks — e.g. on
  `gist-960-euclidean` and `dbpedia-openai-1000k-angular` at matched
  `ef_search`, recall differs by ≤0.1 percentage points between `vector` and
  `halfvec`, while QPS improves ~5-10% and p99 latency drops ~10-15% (Katz,
  quantization post [4]; Neon's independent replication reports the same
  direction of effect [5]).
- Binary quantization (1 bit/dimension, ~32x reduction from float32): large
  speed/storage wins but recall is **distribution- and dimensionality-
  dependent** — good on some corpora, degraded on others. AWS's large-scale
  benchmark (VectorDBBench, up to 100M vectors) found HNSW+binary
  quantization was the *only* method reaching 0.93 recall on a 10M-vector/
  768-dim Cohere set when the full HNSW index didn't fit in memory, but a
  1536-dim OpenAI set showed much better bit diversity and behaved more
  favorably; the guidance is to always keep a `halfvec` (or full `vector`)
  second-pass rerank rather than trusting the bit index alone [6].
- Practical recommended pattern (established, reproducible): binary quantize
  for a **first-pass candidate filter** (fast Hamming distance `<~>`), then
  re-rank top-K candidates by cosine distance on `halfvec`/`vector` in the
  same SQL statement (candidates carried in a CTE, no second index lookup) [4][6].

Sources:
[4] Jonathan Katz, "Scalar and binary quantization for pgvector" — https://jkatz05.com/post/postgres/pgvector-scalar-binary-quantization/
[5] Neon Blog, "Don't use vector. Use halfvec instead" — https://neon.com/blog/dont-use-vector-use-halvec-instead-and-save-50-of-your-storage-cost
[6] AWS DB Blog, "Scale pgvector with binary quantization on Amazon Aurora PostgreSQL" — https://aws.amazon.com/blogs/database/scale-pgvector-with-binary-quantization-on-amazon-aurora-postgresql/

## 3. Established technique: hybrid search (full-text + vector) via Reciprocal Rank Fusion

Pure vector search misses exact-term matches (IDs, model numbers, rare
proper nouns) that a user's query names literally; pure `tsvector`/`ts_rank`
full-text search misses paraphrase/synonym matches. The standard fix,
implementable in stock Postgres with only `pgvector` added, is:

1. Run both searches independently, each capped to a candidate window
   (commonly top 20-40): a GIN-indexed `tsvector` full-text query and an
   ANN vector query.
2. Rank each list independently (`ROW_NUMBER()`/`RANK() OVER (...)`).
3. Fuse with Reciprocal Rank Fusion: `score = Σ 1 / (k + rank_i)` per method,
   summed via `FULL OUTER JOIN`/`UNION ALL … GROUP BY`, with `k` conventionally
   60 (from Cormack et al. 2009, the original RRF paper) [8].

This is directly implementable in raw SQL (Jonathan Katz's worked example
and a dev.to walkthrough both give copy-pasteable CTE-based queries) [7][8].
One practitioner report (dev.to, unverified/anecdotal — not a peer-reviewed
benchmark) claims RRF hybrid search moved their retrieval accuracy from
below 84% to near-perfect on exact-match queries specifically, while
preserving recall on paraphrase queries [8]; treat the specific percentage
as one team's internal number, not a generalizable benchmark result — no
independently reproduced number was found.

Sources:
[7] Jonathan Katz, "Hybrid search with PostgreSQL and pgvector" — https://jkatz05.com/post/postgres/hybrid-search-postgres-pgvector/
[8] dev.to (lpossamai), "Combining pgvector and Full-Text Search with Reciprocal Rank Fusion" — https://dev.to/lpossamai/building-hybrid-search-for-rag-combining-pgvector-and-full-text-search-with-reciprocal-rank-fusion-6nk (anecdotal numbers, single team)

## 4. Active research direction: BM25-quality full text via extensions (ParadeDB pg_search)

Postgres's built-in `ts_rank`/`ts_rank_cd` is not a true BM25 implementation
and is generally weaker than Lucene/Elasticsearch-style ranking for the
keyword side of hybrid search. ParadeDB's `pg_search` extension adds a real
BM25 index type inside Postgres (Tantivy-backed), aiming for
"Elasticsearch-quality" full text search without leaving the database [9].
Independent community benchmarking (a Reddit-reported ParadeDB-vs-
Elasticsearch comparison) found Elasticsearch still leads on raw query
throughput, but ParadeDB is described as competitive, particularly for
ingestion speed and join-heavy queries [10] — this is a single informal
community benchmark, not a peer-reviewed study, and should be read that way.
This is "active research direction" rather than "established" because: (a)
it is a young extension (ParadeDB itself is a startup product, not a
Postgres core or long-track-record extension like pgvector), (b) independent
benchmark coverage is thin, and (c) it changes the tradeoff calculus for
step 3's hybrid-search full-text leg — worth testing but not yet a settled
default.

Sources:
[9] ParadeDB, "pg_search: Elastic-Quality Full Text Search Inside Postgres" — https://www.paradedb.com/blog/introducing-search
[10] Reddit r/PostgreSQL, "Benchmarking ParadeDB vs ElasticSearch" — https://www.reddit.com/r/PostgreSQL/comments/1q4hthh/benchmarking_paradedb_vs_elasticsearch/ (informal community benchmark)

## 5. Active research direction: pgvectorscale / StreamingDiskANN for larger-than-RAM corpora

Timescale's `pgvectorscale` extension adds a DiskANN-inspired
"StreamingDiskANN" index type on top of pgvector, targeting the case where
HNSW's in-memory graph no longer fits in RAM — it stores part of the index
on disk to keep cost down as corpus size grows, at query-time tunables like
`diskann.query_search_list_size` and `diskann.query_rescore` [11]. Timescale's
own benchmark claims pgvector+pgvectorscale beats Pinecone on their tested
workload at ~75% lower cost [12]; this is a vendor-published benchmark
(Timescale develops pgvectorscale) and should be treated as directionally
informative, not independently verified — no third-party reproduction was
found in this pass. HN discussion from a pgvectorscale maintainer states
there's no downside to running both pgvector and pgvectorscale together
since it only adds the new index type [13]. This is "active research
direction" rather than established because the core efficiency claim rests
on a single vendor's benchmark against one competitor (Pinecone), not a
neutral multi-system comparison, and the extension is comparatively new
relative to pgvector's IVFFlat/HNSW.

Sources:
[11] pgvectorscale GitHub README — https://github.com/timescale/pgvectorscale
[12] Tiger Data / Timescale Blog, "Pgvector Is Now Faster than Pinecone at 75% Less Cost" — https://www.tigerdata.com/blog/pgvector-is-now-faster-than-pinecone-at-75-less-cost (vendor benchmark)
[13] Hacker News discussion, akulkarni (pgvectorscale team) comment — https://news.ycombinator.com/item?id=40646276

## 6. Active research direction: in-database LLM calls (pgai and similar)

`pgai` (Timescale) let Postgres call out to LLM providers directly from SQL —
for embedding generation, summarization, and other model calls triggered by
DDL/DML rather than external application code [14][15]. As of the version
observed during this research (per the project's own GitHub README, dated
Feb 2026), **pgai is explicitly marked as no longer maintained/supported**
[14] — an important currency flag: this pattern (in-database LLM function
calls) is real and documented, but the specific flagship implementation the
literature discusses is now unmaintained. This is squarely "active research
direction, and currently unstable as a dependency" rather than an
established technique to build on directly — any experiment using
in-database LLM calls should either pin a specific known-working commit/
version with eyes open about maintenance risk, or replicate the pattern
(a Postgres function/trigger issuing an HTTP call to an LM Studio/OpenRouter
endpoint) directly rather than depending on pgai's continued existence.
Crunchy Data has a separate, still-active writeup of calling LLMs from
Postgres via a Postgres HTTP extension [16], which is a lower-risk pattern
to build the same idea on since it isn't tied to one vendor's product
lifecycle.

Sources:
[14] pgai GitHub — https://github.com/timescale/pgai (repo banner: "As of February 2026, this project is no longer being maintained or supported")
[15] Pondhouse Data, "Using AI directly from your database - with PostgreSQL and pgai" — https://www.pondhouse-data.com/blog/ai-directly-from-your-database
[16] Crunchy Data Blog, "Accessing Large Language Models from PostgreSQL" — https://www.crunchydata.com/blog/accessing-large-language-models-from-postgresql

## 7. Active research direction: NL-to-SQL as a semantic query interface

A separate but related meaning-based querying mode is translating a natural-
language question into SQL (rather than into an embedding query) so a user
queries structured tables by intent. This is an active, fast-moving
benchmark area, not settled:

- Spider and BIRD are the two standard academic text-to-SQL benchmarks;
  BIRD adds "oracle knowledge"/external knowledge grounding and reports
  execution accuracy in the 55-65% range on its dev/test sets for
  documented systems as of its leaderboard snapshot [17].
  SuperSQL (arXiv 2024), combining LLM- and PLM-based modules, reports 87%
  execution accuracy on Spider and 62.66% on BIRD test — illustrating a
  large accuracy gap between an easier benchmark (Spider) and a harder,
  more realistic one (BIRD) for the same system [18].
- Newer commentary (Spider 2.0, a harder benchmark closer to real
  enterprise SQL) reports even frontier models struggling relative to their
  performance on math/reasoning benchmarks — a LinkedIn post cites GPT-5's
  gap between AIME math performance and Spider 2.0 SQL performance [19]; this
  is a secondary/opinion source, not primary benchmark data, and is included
  here only to flag the direction (SQL generation is not yet "solved" the
  way some other LLM benchmarks are), not as a hard number to cite.

This is relevant to the program because it's a second, non-embedding path to
"semantic querying" — worth scoping separately from vector similarity search
since it has entirely different failure modes (schema linking, join
correctness, aggregation errors) and evaluation methodology (execution
accuracy against gold SQL, not recall@k).

Sources:
[17] BIRD-bench leaderboard — https://bird-bench.github.io/
[18] "The Dawn of Natural Language to SQL: Are We Fully Ready?" (arXiv 2406.01265) — https://arxiv.org/html/2406.01265v1
[19] LinkedIn commentary on GPT-5 vs Spider 2.0 (secondary source, not primary benchmark) — https://www.linkedin.com/posts/tomasztunguz_gpt-5-achieves-946-accuracy-on-aime-2025-activity-7361540127786979328-hF_s

## 8. My own hypothesis (not literature-backed — flagging explicitly)

Given the locked stack (SQL + Python glue, LM Studio local / OpenRouter
cloud only) and the above, I expect the highest-value, lowest-risk first
experiment is #9.1 below (HNSW vs IVFFlat recall/latency on real embeddings
from a locally-hosted LM Studio embedding model), because it validates the
program's actual index choice against the program's actual model, rather
than trusting benchmark numbers from other people's embedding models
(OpenAI, Cohere) which may not transfer — embedding distributions differ by
model and quantization sensitivity in particular is described in the
literature as distribution-dependent (see §2). This is my inference, not
a cited result.

## 9. Concrete, testable experiment candidates for the program's roles

Each is scoped to be runnable with the program's locked stack (SQL + Python
+ Docker for Postgres, LM Studio local embeddings or OpenRouter cloud
embeddings — no Ollama, no raw provider SDKs).

### 9.1 HNSW vs IVFFlat recall/latency/build-time on the program's own embedding model
- What: build both index types over the same embedded corpus (a modest,
  synthetic/small real corpus — a few thousand to ~100K rows so it fits
  a Docker Postgres container comfortably) embedded once via an LM Studio
  local embedding model (or an OpenRouter embedding model for the cloud
  comparison arm).
- Measure: index build time, query p50/p99 latency at a few `ef_search`/
  `nprobe` settings, and recall@k against brute-force exact search as ground
  truth (per §1, §2 methodology).
- Compare against: exact/sequential scan baseline (no index) to quantify the
  actual speedup, matching the AWS methodology in §1.
- Infra: Docker Postgres + pgvector extension; Python (psycopg) for
  orchestration and recall computation.

### 9.2 halfvec quantization recall/latency tradeoff on the program's data
- What: repeat 9.1's corpus with a `halfvec`-quantized HNSW index alongside
  the full-precision `vector` HNSW index.
- Measure: storage size, build time, recall@k, QPS/p99 at matched
  `ef_search` — replicate the Katz/Neon methodology (§2) but on the
  program's own embeddings, since halfvec's near-zero-recall-loss claim was
  established on OpenAI/Cohere embeddings, not necessarily the local model.
- Decision output: whether halfvec is a safe default for this program's
  future vector tables.

### 9.3 Hybrid search (RRF) vs vector-only vs full-text-only on a query set with both exact-term and paraphrase queries
- What: construct (or reuse) a small labeled query set with two query types:
  (a) queries containing an exact rare term/ID that should be findable via
  full-text, (b) paraphrase queries with no literal term overlap that should
  only be findable via embeddings.
- Measure: recall/MRR per query type per method (full-text only, vector only,
  RRF hybrid per §3's SQL pattern) — this directly tests the claim in §3 that
  hybrid search recovers exact-match queries vector search alone misses,
  without relying on the single anecdotal number in source [8].
- This experiment doesn't need ParadeDB — stock `tsvector`/GIN is sufficient
  to test the RRF pattern itself; ParadeDB/pg_search (§4) is a reasonable
  follow-on once the RRF pattern is validated, to see if swapping in real
  BM25 changes results.

### 9.4 (lower priority, flagged infra-heavy) pgvectorscale StreamingDiskANN vs HNSW at a corpus size that exceeds available RAM
- What: only worth running if the program cares about corpora that don't fit
  in memory — the value of StreamingDiskANN's disk-resident design (§5) only
  shows up when the corpus doesn't fit in the Docker container's RAM budget.
  Flagging explicitly per SOUL.md working principle #7: this needs enough
  disk + a large-enough synthetic corpus to actually exceed the test
  environment's RAM, which is a bigger infra ask than 9.1-9.3 and should be
  scoped by DevOps before Data Engineer/Data Scientist build it, not assumed
  cheap.

## Summary table

| # | Topic | Status | Feeds experiment |
|---|-------|--------|-------------------|
| 1 | pgvector HNSW vs IVFFlat | established | 9.1 |
| 2 | halfvec / binary quantization | established | 9.2 |
| 3 | hybrid search via RRF | established (mechanism); anecdotal (magnitude) | 9.3 |
| 4 | ParadeDB pg_search (BM25) | active research direction | follow-on to 9.3 |
| 5 | pgvectorscale StreamingDiskANN | active research direction | 9.4 |
| 6 | in-database LLM calls (pgai) | active research direction; currency risk (pgai unmaintained) | not yet recommended for build-on |
| 7 | NL-to-SQL (Spider/BIRD) | active research direction, benchmark-driven, unsettled | separate track, not scoped here |
| 8 | "own model's index choice needs its own validation, not borrowed benchmarks" | hypothesis | motivates 9.1/9.2 design |
