# Proxy Approximation in HTAP Systems

Task: t_229676e2 — Research proxy approximation capabilities for semantic querying in
HTAP (Hybrid Transactional/Analytical Processing) systems.

Scope: TiDB, CockroachDB, ClickHouse, Apache Doris, StarRocks — how proxy approximation
for semantic classification and ranking can be implemented in each, what works, what
doesn't, and the biggest industry challenges.

Terminology note: "proxy approximation" here means the pattern described by the SIGMOD
2026 paper [1]: a lightweight ML classifier (typically embedding + logistic regression)
trained on a small LLM-labeled sample, deployed as a cheap substitute for LLM-invoked
AI operators (AI.IF for semantic filtering, AI.RANK for semantic ranking) within the
query path. The proxy is embedded either as an in-database UDF or as an application-layer
operator that receives rows from the database. For HTAP settings specifically, the paper
demonstrates the pattern in AlloyDB with offline-trained proxies decoupled from the
online execution path.

The program's LM/embedding provider policy applies: LM Studio (local) or OpenRouter
(cloud) — no raw provider SDKs, no Ollama.


## Background: the proxy approximation architecture in HTAP

Chung et al. (SIGMOD 2026) [1] is the key reference for the proxy pattern in HTAP context.
Their architecture in AlloyDB (a high-performance HTAP database) uses offline-trained
proxy models prepared for known or frequently recurring semantic tasks. Core design choices:

- Proxy = embedding-based logistic regression (or cross-attention re-ranker for ranking),
  trained on ~200 LLM-labeled samples drawn from the production data.
- Offline training decouples proxy preparation from query execution, meeting sub-second
  latency targets.
- Adaptive proxy selection: the system evaluates proxy accuracy against a held-out
  LLM-labeled test set; if accuracy drops more than threshold tau below the LLM baseline,
  it falls back to LLM inference.
- Embedding generation is the most expensive step even in the proxy path. Pre-computing
  and persisting embeddings eliminates this at inference time, yielding the largest gains:
  online proxy with pre-computed embeddings achieves 329x latency, 728x cost savings
  at 10M rows vs. pure LLM baseline [1].
- For HTAP (offline proxy, AlloyDB): 991x latency improvement is reported [1]. The gain
  is constant across table sizes because both LLM and proxy inference time scale linearly
  with rows, and the proxy-vs-LLM ratio is independent of data volume.

This is the benchmark and architecture to map against each system below.

Sources:
[1] Chung et al., "100x Cost & Latency Reduction: Performance Analysis of AI Query
    Approximation using Lightweight Proxy Models" — SIGMOD 2026 (accepted).
    arXiv: https://arxiv.org/abs/2603.15970
    ACM DL: https://dl.acm.org/doi/10.1145/3802002


## System 1: TiDB

### Architecture (established)

TiDB is a true HTAP system: TiKV (row-based OLTP, Raft-replicated) + TiFlash (columnar
analytical layer, asynchronously replicated from TiKV via Raft Learner). SQL goes through
the TiDB compute layer, which routes OLTP to TiKV and OLAP to TiFlash, or uses both in
mixed-mode MPP queries. The optimizer decides the routing; you can also hint it manually.

TiFlash replication from TiKV has sub-second lag in practice (GitHub README for TiFlash
states "real-time replication with sub-second latency" [2]). Consistency: TiFlash
achieves Snapshot Isolation by validating Raft index against the transaction timestamp
before serving reads — it stalls until replication catches up to that snapshot, so reads
are consistent but pay a latency penalty proportional to replication lag [3].

Sources:
[2] PingCAP / TiFlash GitHub, README — https://github.com/pingcap/tiflash/tree/master
[3] PingCAP Docs, "TiFlash Overview" — https://docs.pingcap.com/tidb/stable/tiflash-overview


### Vector search (established, beta)

TiDB added native vector search in v8.4.0 (recommended v8.5.0+); the feature is in
public beta and marked experimental for self-managed deployments [4]:

- VECTOR(n) data type, up to 16,383 dimensions.
- HNSW only (no IVFFlat, no product quantization built in).
- Distance functions: VEC_COSINE_DISTANCE() and VEC_L2_DISTANCE() only.
- Index is stored on TiFlash nodes, not TiKV. This means vector search lives entirely
  in the analytical tier; OLTP queries on TiKV cannot use the vector index.
- ANN search maintains recall above 90% in TiDB's testing [4].
- Hybrid search (BM25 + vector, hybrid + BM25) also available in TiDB AI docs [5].

Restrictions documented in official docs [4]:
- Cannot be a primary key or unique index.
- Cannot form composite indexes with other columns.
- Directly dropping a column with a vector index is not supported.
- Vector indexes are not built for data still in the TiFlash Delta layer (newly ingested
  data before persistence); search performance degrades until data is persisted and
  indexed. The docs recommend checking index build progress explicitly [6].
- Encryption at rest on TiFlash nodes disables vector index builds.

Sources:
[4] PingCAP Docs, "Vector Search Index" — https://docs.pingcap.com/tidb/stable/vector-search-index/
[5] PingCAP AI Docs, "AI-Powered Search with TiDB Vector" — https://www.pingcap.com/article/ai-powered-search-with-tidb-vector/
[6] PingCAP AI Docs, "Improve Vector Search Performance" — https://docs.pingcap.com/ai/vector-search-improve-performance


### Proxy approximation fit (assessment)

What works:
- The HTAP architecture is the best fit among the five systems for the offline proxy
  pattern from [1]. You can insert transactional data via TiKV, replicate to TiFlash,
  persist pre-computed embeddings in a VECTOR column, build an HNSW index on TiFlash,
  and run the proxy classifier against those embeddings in the analytical query path.
- Snapshot Isolation on TiFlash reads means the proxy sees a consistent snapshot of
  embeddings, not a torn mid-write view.
- The HTAP compute layer can route a proxy inference query (ANN + lightweight SQL
  scoring) to TiFlash while OLTP writes proceed on TiKV independently — no lock
  contention between the two workloads.

What doesn't work or needs workarounds:
- Embeddings need to be pre-computed outside TiDB (via an application using LM Studio
  or OpenRouter) and inserted as VECTOR columns alongside source data. TiDB has no
  built-in embedding generation as of v8.5; you must handle the embedding pipeline
  in application code.
- New data written to TiKV isn't indexed for vector search until it lands in TiFlash's
  persistent layer. During high-write periods, the HNSW index may lag the actual data
  by a window (seconds to potentially longer under load), meaning the proxy operates
  over a slightly stale embedding set. This is the "semantic freshness" gap: even
  if Snapshot Isolation ensures you read a consistent snapshot, that snapshot may not
  include embeddings for records written in the last few seconds.
- Embeddings for incoming transactions must be generated before or immediately after
  the write. If you use an async pipeline (write to TiKV, then generate embedding,
  then update the VECTOR column), there's a window where the row exists but has no
  embedding. Any proxy query hitting that window will either skip the row (missed
  recall) or require a NULL-safe filter (added complexity).
- The proxy model itself (logistic regression weights) must live in application code
  or a Python/SQL UDF — TiDB has no built-in ML model hosting. Calling the proxy is
  a Python-layer concern, not a TiDB-native one.
- Vector search is beta/experimental for self-managed TiDB. Not recommended for
  production as of v8.5 official docs [4].

HTAP-specific tradeoff (hypothesis, not yet benchmarked for TiDB):
The Snapshot Isolation validation step (TiFlash stalls reads until Raft index
catches up) adds latency per query. Under high-write load this can exceed single-digit
milliseconds. For a proxy inference path targeting sub-100ms end-to-end, this
validation overhead is a relevant factor to measure — especially when the embedding
pipeline itself runs asynchronously and TiFlash may have more Raft entries to validate.


## System 2: CockroachDB

### Architecture (established)

CockroachDB is a distributed OLTP system (strong consistency, serializable isolation via
MVCC, geo-distributed Raft groups). It is NOT a true HTAP system in the TiDB/Doris sense:
there is no separate columnar analytical tier. All data lives in the same row-based,
Raft-replicated KV store (Pebble storage engine). Analytical queries execute on the same
nodes as transactional ones. The database has invested heavily in the OLTP/HTAP
terminology but the architecture does not separate storage by workload type.

Key implication: running expensive ANN vector queries and OLTP transactions on the same
nodes competes for the same CPU and memory resources — there is no isolation.


### Vector search (established, recent)

CockroachDB added the VECTOR data type in v25.x and native vector indexes in v26.x [7][8]:

- VECTOR(n) data type, pgvector-compatible operators (<-> L2, <=> cosine, <#> inner product).
- Custom k-means clustering-based ANN (not HNSW, not IVFFlat from pgvector).
- Vector index explores a subset of k-means partitions at query time; tunable via
  vector_search_beam_size, min_partition_size, max_partition_size [7].
- Prefix column support: you can create vector indexes with prefix columns
  (department_id, category_id, embedding) and the index is used only when prefix
  columns are equality-constrained in the WHERE clause [7].
- Enabling requires SET CLUSTER SETTING feature.vector_index.enabled = true [7].
- Backfilling an index on a non-empty table blocks writes to that table during backfill.
  "Table writes are blocked to ensure vector index consistency" — a documented
  limitation [7].
- v25.1 docs note explicitly: "Vector indexing is NOT supported at this time" [8].
  v26.1+ docs show it as available but requiring the cluster setting. This is very
  new (2026).

Sources:
[7] CockroachDB Docs, "Vector Indexes" — https://www.cockroachlabs.com/docs/stable/vector-indexes
[8] CockroachDB Docs, "VECTOR" — https://docs.cockroachlabs.com/docs/v25.1/vector


### Proxy approximation fit (assessment)

What works:
- The pgvector-compatible API means the same Python client code used for pgvector-based
  proxy queries can work here with minimal changes.
- Strong MVCC consistency means embeddings stored alongside source rows are read at
  a consistent snapshot — no separate analytical tier lag.
- Prefix columns allow filtering (e.g., WHERE department_id = 100) before ANN search,
  which matches the proxy pattern's pre-filtering strategy.

What doesn't work or needs workarounds:
- No separate analytical tier. Heavy ANN queries (which need to load large HNSW
  graphs or scan many partitions) run on the same nodes handling OLTP. This is the
  fundamental HTAP gap: CockroachDB has not separated workloads architecturally.
- The k-means clustering implementation is proprietary (not HNSW). There are no
  independent benchmarks of its recall/latency profile at scale (>1M vectors). The
  system is very new (v26.x, 2026).
- Backfilling vector indexes blocks writes — a non-starter for production tables
  with continuous write workloads without careful scheduling.
- Large batch inserts degrade performance for VECTOR types (documented in official
  docs [8]). In the proxy pattern, inserting pre-computed embeddings alongside source
  rows is exactly this workload.
- No native ML model hosting. The proxy classifier must run in application code.
- The CockroachDB team has effectively endorsed a composable (OLTP + separate OLAP)
  architecture for heavier analytical workloads — their April 2026 webinar explicitly
  recommended Postgres + ClickHouse for agentic AI use cases [9].

HTAP-specific gap:
CockroachDB is better described as a distributed OLTP system that added vector
capabilities, not a true HTAP system with workload-isolated tiers. For proxy
approximation at scale (millions of vectors, high-frequency semantic queries alongside
OLTP writes), the lack of analytical tier isolation makes this the weakest HTAP fit
among the five.

Sources:
[9] Dev.to, "Why We Didn't Converge: ClickHouse's VLDB Paper and the Architecture
    Agents Actually Need" — https://dev.to/practiceoverflow/why-we-didnt-converge-...
    (references CockroachDB April 2026 ClickHouse webinar endorsing split architecture)


## System 3: ClickHouse

### Architecture (established)

ClickHouse is a columnar OLAP database — not a true HTAP system. It has no MVCC
transactions, no OLTP capability, and no row-based transactional writes in the
traditional sense. Writes land as immutable sorted parts (MergeTree LSM-style);
background merges compact them. Mutations (UPDATE, DELETE) rewrite entire parts and
are documented as expensive [10][11].

The recommended production pattern for teams needing both OLTP and OLAP is split
architecture: Postgres/MySQL for OLTP → CDC (Debezium/ClickPipes) → ClickHouse for
analytics [9][10]. ClickHouse themselves endorsed this composable approach. The VLDB
2026 paper from the ClickHouse team ("Lightning Fast Analytics for Everyone",
Schulze et al.) frames ClickHouse around four design choices (MergeTree, vectorized
execution, LLVM JIT, 90+ integrations) — all optimized for analytical read throughput,
not transactional consistency [9].

Sources:
[10] ChistaDATA Blog series on ClickHouse vector search (parts 1-2) —
     https://chistadata.com/clickhouse-vector-search-and-storage
     https://chistadata.com/vector-search-storage-clickhouse-part-2
[11] Robulka.com, "ClickHouse: An Engineering Doc" — https://robulka.com/clickhouse


### Vector search (established, partly experimental)

ClickHouse added ANN support in 23.5+ and continues developing it in 24.x-26.x [10][12]:

- ANNOY index (Approximate Nearest Neighbors Oh Yeah, Spotify's library): random
  projection trees. Parameters: distance (L2Distance or cosineDistance), NumTrees.
  More trees = higher accuracy, slower search. Still experimental; requires
  SET allow_experimental_annoy_index = 1.
- HNSW/USearch index: via the USearch library (Unum Cloud). Parameters: distance
  (L2Distance or cosineDistance), scalar format (i8, f16, f32, f64). In-memory
  data structure per granule; does not support splitting — large datasets require
  proportionally more RAM [12].
- QBit (new, 2025-2026): a data type that splits float values into bit planes and
  allows precision selection at query time. Lets users choose accuracy/speed tradeoff
  dynamically. This is ClickHouse's novel contribution to ANN; not available in
  other systems. Status: recently released in production [12].
- Vectors stored as Array(Float32) column; index declared as TYPE vector_similarity
  or TYPE usearch in the MergeTree CREATE TABLE.
- GRANULARITY default ~100M rows (coarser than normal skipping indexes).
- ClickHouse's vector search is described as "a useful colocation feature" for
  hybrid analytics-plus-vector workloads, not designed to compete with purpose-built
  vector databases on QPS or at high-billions scale [11].
- Production scale guideline cited in community docs: ~10M vectors with sub-100ms
  p99; larger scale would need a dedicated vector database [13].

Sources:
[12] ClickHouse Blog, "We built a vector search engine that lets you choose precision
     at query time" (QBit) — https://clickhouse.com/blog/qbit-vector-search
[13] JusDB, "ClickHouse Explained (2026)" — https://jusdb.com/blog/...


### Proxy approximation fit (assessment)

What works:
- For the OLAP leg of a composable architecture (Postgres for OLTP writes + ClickHouse
  for analytical batch proxy scoring), ClickHouse is an excellent substrate. If you
  pre-compute embeddings and store them as Array(Float32) in a MergeTree table, you
  can run ANN-based candidate retrieval plus SQL-based proxy scoring very efficiently
  — this is exactly the BigQuery OLAP pattern from [1], just on ClickHouse instead.
- Hybrid search (ANN + inverted index keyword filter) is supported in the same query
  via WHERE clauses and skipping indexes.
- Vectorized execution (SIMD over 65,536-row blocks) makes the linear-scan portion
  of brute-force distance calculation very fast for corpora that don't warrant an
  ANN index.
- QBit's runtime precision selection is genuinely useful for proxy approximation
  experiments: you can test accuracy/latency tradeoffs without rebuilding indexes.

What doesn't work for HTAP:
- ClickHouse is not an HTAP system. There is no transactional consistency for
  embeddings that are co-written with source rows. If you insert a row and its
  embedding in separate statements (or via CDC), they may land in different parts
  and be merged asynchronously — no ACID guarantee.
- The HNSW index is in-memory per-granule. Under heavy OLAP analytical workload
  the index must fit in RAM. For large corpora (>10M vectors at 1536 dims) this
  is a hard constraint.
- Mutations (updating embeddings when source data changes) are expensive: full part
  rewrites. Lightweight delete (bit-flipping, stable in 25.x) helps for deletions
  but not for embedding updates. Lightweight update is still experimental (2024+) [11].
- For real-time semantic freshness (e.g., new product listed → embedding available
  in <1s for proxy queries), ClickHouse via CDC will have ingestion lag (seconds to
  tens of seconds under normal CDC pipeline operation). For truly real-time HTAP proxy
  use cases, this is the binding constraint.

HTAP verdict for ClickHouse: appropriate as the analytical tier in a composable
architecture, not as a standalone HTAP system. The proxy approximation pattern maps
cleanly to its OLAP strengths; the HTAP freshness requirement must be addressed
at the CDC pipeline level, not within ClickHouse itself.


## System 4: Apache Doris

### Architecture (established)

Apache Doris is an MPP analytical database with growing HTAP ambitions. It has
multiple table models (DUPLICATE KEY for immutable event data, UNIQUE KEY for
upsert/update-in-place scenarios, AGGREGATE KEY for pre-aggregation). The UNIQUE KEY
model supports partial updates and delete propagation, making it more suitable for
HTAP-style write patterns than pure append-only OLAP. Real-time ingestion from Kafka
and Flink is well-documented. Transaction support exists but is not full MVCC in the
Postgres/TiDB sense; isolation is more limited.


### Vector search (established as of v4.0)

Apache Doris added native ANN vector indexes in v4.0 [14][15]:

- Backed by Faiss (Facebook AI Similarity Search); HNSW, in-memory IVF, and
  IVF-on-disk index types supported.
- Index is built at segment write time — no separate build job.
- Only DUPLICATE KEY table model supports vector indexes (not UNIQUE KEY or
  AGGREGATE KEY as of current docs). This is a significant restriction for
  HTAP-style workloads where you want upsert/update behavior.
- Column type: ARRAY<FLOAT> NOT NULL.
- Distance functions: l2_distance_approximate and inner_product_approximate.
  Cosine similarity is not directly configured; it requires normalizing vectors
  and using inner_product [14].
- ANN search is pushed down to the storage layer (AnnTopN operator); the planner
  rewrites ORDER BY l2_distance_approximate(...) LIMIT k into a storage-side ANN
  scan [15].
- Pre-filter then TopN: WHERE predicates are evaluated before ANN TopN, so
  pre-filtering columns must have their own secondary indexes (inverted) or the
  engine falls back to brute-force scan for those rows [15].
- Hybrid search (ANN vector + inverted index full-text) is supported in a single
  query via combined WHERE clauses [14].
- Per-segment TopN results merged to produce final output.

Sources:
[14] Apache Doris Docs, "Vector Search Overview" —
     https://doris.apache.org/docs/dev/table-design/index/vector-index/overview/
[15] Apache Doris Docs, "Vector Index Key Features" —
     https://doris.apache.org/docs/dev/key-features/vector-index/


### Proxy approximation fit (assessment)

What works:
- Faiss-backed HNSW and IVF indexes are mature and well-benchmarked in the broader
  ecosystem. Doris's integration is production-grade (not experimental) as of v4.0.
- Hybrid search (ANN + keyword) in a single SQL query maps directly to the
  proxy pattern's typical retrieval step.
- Real-time ingestion from Kafka/Flink means embeddings can be computed in a stream
  processing job and co-ingested with source data, reducing the embedding freshness gap.
- The per-segment index build at write time means no separate batch index rebuild is
  needed — new segments get indexed as data lands.

What doesn't work or needs workarounds:
- Vector indexes are restricted to DUPLICATE KEY tables. For HTAP-style workloads
  needing upsert (e.g., update a product's description → update its embedding), you
  cannot use vector indexes on UNIQUE KEY tables. You must insert new rows and rely
  on Doris's DUPLICATE deduplication or external orchestration. This is a real
  architectural constraint for transactional update patterns.
- Cosine similarity requires normalized vectors. If you're using an embedding model
  that doesn't output L2-normalized vectors by default, you need to normalize at
  insertion time or maintain normalized copies.
- Proxy classifier (logistic regression) must live in application code or a Python
  UDF. Doris does not natively host ML models.
- Transaction isolation for HTAP: Doris's transactional isolation guarantees are
  weaker than TiDB's Snapshot Isolation on TiFlash. For proxy queries that must
  correlate freshly-written transactional rows with historical analytical data, the
  consistency model needs careful validation.
- IVF indexes require a training step (computing cluster centroids from a
  representative data sample) before they can be built. For tables where data
  distribution shifts significantly (e.g., new product categories added), the
  IVF index may need retraining. HNSW does not have this problem.


## System 5: StarRocks

### Architecture (established)

StarRocks (a fork/evolution of Apache Doris v1.x) is an MPP analytical database
with shared-nothing clusters. Like Doris, it has growing HTAP capabilities via
Primary Key table model (which supports real-time upserts and deletions efficiently).
Strong OLAP performance is its primary identity; it competes with ClickHouse on
analytical throughput while offering better join support. The Primary Key model
supports partial column updates and delete propagation, making it more HTAP-capable
than Doris's DUPLICATE KEY restriction for vectors.


### Vector search (experimental, v3.4+)

StarRocks added ANN vector indexes in v3.4 (released 2024) [16][17]:

- Index types: IVFPQ (Inverted File Index with Product Quantization) and HNSW
  (Hierarchical Navigable Small World). Both backed by TenAnn library (StarRocks-
  developed).
- Requires FE config: set enable_experimental_vector=true.
- Shared-nothing clusters only (v3.4+). Shared-data clusters not supported.
- Distance functions via SQL: approx_l2_distance and approx_cosine_similarity.
- Strict query format requirements: ORDER BY clause must follow exactly the format
  ORDER BY <distance_func>(col, constant_array); cannot mix with other ORDER BY
  columns [16].
- Fine-tunable at query time via SQL hints: SET_VAR(ann_params='{efsearch=256}')
  for HNSW; SET_VAR(ann_params='{nprobe=256,...}') for IVFPQ [16].
- IVFPQ is well-suited for large-scale datasets (reduces search space + storage
  via product quantization). HNSW for high-quality near-neighbor search.
- Recall calculation: EXPLAIN shows VECTORINDEX: ON if the vector index is being used.
- Range search supported: WHERE approx_l2_distance(col, query) < threshold [16].

Sources:
[16] StarRocks Docs, "Vector Index" —
     https://docs.starrocks.io/docs/table_design/indexes/vector_index/
[17] StarRocks GitHub, "3.4.0 release notes" —
     https://github.com/StarRocks/starrocks/releases/tag/3.4.0


### Proxy approximation fit (assessment)

What works:
- IVFPQ's product quantization reduces memory requirements compared to HNSW —
  more viable at large scale (>10M vectors) without running into RAM limits.
- The SQL hint mechanism (SET_VAR for efsearch, nprobe) allows query-time tradeoffs
  between recall and latency — useful for proxy experiment tuning without schema changes.
- Range search (distance threshold filter) maps well to proxy classification: you
  can pre-filter candidates within a semantic distance band before scoring.
- Primary Key table model (separate from the vector-indexed DUPLICATE KEY tables)
  supports real-time upserts — though whether vector indexes work on Primary Key
  tables is not clearly documented (needs validation).

What doesn't work or needs workarounds:
- The feature is still experimental (requires enable_experimental_vector=true).
- The strict ORDER BY format requirement is a usability friction: you cannot
  easily combine vector distance ranking with other business-logic ORDER BY columns
  in a single pass, requiring two-step queries.
- Shared-nothing cluster requirement is an ops constraint — this is not the shared-
  data (cloud-native) architecture, which limits elastic scaling.
- Like all systems here, the proxy model itself must live outside StarRocks. There
  is no built-in ML model hosting.
- No documented guarantee of which table models support vector indexes; the DUPLICATE
  KEY restriction documented in Doris may or may not apply (needs verification
  against current StarRocks docs).


## Cross-system analysis: what works and what doesn't

### What works across HTAP systems for proxy approximation

1. ANN index-based candidate retrieval. All five systems now support some form of
   ANN search — HNSW is available in TiDB (sole option), CockroachDB (custom k-means),
   ClickHouse (USearch HNSW + ANNOY), Doris (Faiss HNSW + IVF), and StarRocks
   (TenAnn HNSW + IVFPQ). This covers the retrieval leg of the proxy pipeline.

2. Pre-filter + ANN (hybrid filtering). Doris, StarRocks, and ClickHouse all support
   WHERE predicate pre-filtering before ANN search in the same SQL query. CockroachDB
   supports prefix-column filtering. TiDB supports filtered ANN search via SQL WHERE.
   This matches the proxy pattern's need to filter by structured attributes (e.g.,
   category, date) before semantic scoring.

3. Hybrid vector + keyword search. Doris (inverted index + ANN), TiDB (BM25 + vector),
   and ClickHouse (text skipping index + ANN) all support hybrid retrieval. This is
   valuable for proxy configurations where semantic scoring needs to be anchored to
   keyword constraints.

4. Application-layer proxy deployment. The proxy model (embedding + logistic regression
   classifier) runs in the application layer (Python), not inside the database. All five
   systems support this pattern: execute an ANN query to get top-K candidates, pull
   their embeddings, score with the proxy model, return ranked results. This is
   implementable with any SQL client.

### What doesn't work or is consistently problematic

1. Embedding generation at write time. None of the five systems generate embeddings
   natively. An external call to an embedding API (LM Studio, OpenRouter) must occur
   before or after the write, and the resulting vector must be written back to the
   database. This creates an embedding freshness gap: new rows exist in the database
   before their embeddings do. The gap varies by implementation (synchronous vs. async
   embedding pipelines) but is a universal constraint across all systems.

2. Transactional atomicity of (data, embedding) pairs. Writing a source row and its
   embedding in the same atomic transaction is possible in CockroachDB and TiDB but
   introduces a write-latency cost (synchronous embedding call blocks the transaction).
   In ClickHouse and Doris (without explicit transaction scope), a row and its embedding
   can be written in separate batches with no atomicity guarantee. This means proxy
   queries may encounter rows with NULL embeddings, requiring defensive query logic.

3. Proxy model drift under HTAP write patterns. The proxy model is trained on a sample
   of historical data. In HTAP workloads with high write rates (e.g., e-commerce with
   continuously changing product catalog, user reviews arriving in real time), the
   data distribution can shift significantly. The SIGMOD 2026 paper explicitly flags
   this as "an important consideration that needs to be carefully monitored and verified"
   for offline-trained proxies [1]. None of the five databases have built-in mechanisms
   to detect or respond to proxy model drift — this is entirely an application-layer
   concern.

4. ML model hosting in-database. No system among the five hosts a trained proxy model
   natively. Inference requires: (a) a Python application layer, (b) custom UDFs
   (possible in Doris and StarRocks via Java/Python UDFs, and ClickHouse via WASM
   UDFs in 26.3+), or (c) a sidecar service. UDF-based inference is possible but
   has non-trivial serialization overhead (data must move from the DB execution engine
   to the UDF runtime and back).

5. Performance at large scale for in-memory ANN indexes. HNSW indexes are memory-
   resident in TiDB (TiFlash), ClickHouse (per-granule USearch), and StarRocks
   (per-segment TenAnn). At 10M+ vectors with 1536 dimensions, memory requirements
   become significant: 1536 * 4 bytes/float * 10M vectors = ~58 GB for raw vectors
   alone, plus the HNSW graph overhead (roughly 1.5-2x). Product quantization (Doris
   IVF, StarRocks IVFPQ) mitigates this but sacrifices recall.


## Key challenges for proxy approximation in HTAP (ranked by severity)

### Challenge 1: Transaction isolation vs. semantic freshness (HTAP-specific)

Severity: High. This is the defining tension for HTAP proxy adoption.

The proxy model operates over embedding vectors. For the proxy's output to accurately
reflect the current database state, embeddings must be fresh — both in the sense that
new rows have embeddings (no null gap) and in the sense that embedding content reflects
the current row content (no stale embedding for updated rows).

In true HTAP systems like TiDB, Snapshot Isolation on TiFlash guarantees reads are
consistent with a snapshot, but that snapshot may exclude embeddings for rows written
in the last seconds (replication lag) and definitely excludes any row whose embedding
hasn't been generated yet (embedding pipeline lag). These are two different freshness
gaps operating on different timescales.

For CockroachDB, serializable consistency means you can write (data + embedding) in a
single transaction, but each transaction must synchronously call the embedding API,
adding hundreds of milliseconds to every write. For high-throughput OLTP workloads
(e.g., 1000+ inserts/second), synchronous embedding is not viable.

The only practical resolution is to accept a bounded freshness lag and size the
application architecture to minimize it: async embedding generation with near-real-time
updates (sub-second to a few seconds), query-time NULL-handling for unembedded rows,
and proxy accuracy monitoring that accounts for the fraction of corpus without embeddings.

### Challenge 2: Proxy model drift without feedback loops

Severity: High. Documented in [1] as a key open challenge for HTAP.

The offline proxy model is trained on a sample of the historical corpus. In HTAP
workloads, the data distribution changes continuously. Product sentiment trends shift,
new categories emerge, user intent patterns evolve. A proxy trained last week may perform
significantly worse today on new data segments.

None of the five databases provide automatic retraining triggers or drift detection.
An operational solution requires: (a) continuous evaluation of proxy accuracy against a
held-out LLM-labeled test set (drawn from the most recent data), (b) an automated
retraining pipeline that fires when accuracy drops below threshold, and (c) versioned
proxy model deployment so rollback is possible.

This is purely an application-layer engineering problem — the databases contribute
nothing to solve it. It is listed as an "important consideration" in [1] without a
solved solution, making it an open challenge.

### Challenge 3: OLTP/OLAP workload interference (except TiDB)

Severity: Medium-High for CockroachDB and Doris; Low for TiDB; varies for ClickHouse/StarRocks.

TiDB's separated TiKV+TiFlash architecture provides genuine workload isolation: OLTP on
TiKV, analytical proxy queries on TiFlash, independent resource pools. This is the best
HTAP design for the proxy pattern.

CockroachDB shares the same nodes for OLTP and ANN queries. A proxy scoring query
scanning millions of vectors will compete directly with OLTP for CPU and memory on
the same hardware. Under combined load, OLTP latency degrades.

ClickHouse and StarRocks (OLAP-primary) accept this as a feature: they are tuned for
analytical throughput at the cost of OLTP. The composable pattern (OLTP elsewhere,
ClickHouse for analytics) avoids the interference problem by design.

Doris's DUPLICATE KEY restriction for vector-indexed tables means update-heavy HTAP
workloads cannot use vector indexes at all — they must land in UNIQUE KEY tables that
don't support ANN indexes, forcing a double-table architecture (write to UNIQUE KEY,
replicate to a DUPLICATE KEY table for vector search).

### Challenge 4: Vector index build lag on new segments

Severity: Medium.

In all five systems, ANN index building is not instantaneous. Data written to new
segments or parts is not immediately searchable via ANN. During high-write periods
(batch loads, backfills), there is a window where the proxy cannot find recently-written
rows via ANN and would need to fall back to brute-force scan or accept reduced recall.

TiDB explicitly documents that data in the Delta layer (not yet persisted to TiFlash)
is not indexed [6]. The recommended mitigation is to check index build progress before
running latency-sensitive queries. For the proxy pattern, this means the operational
SLA must account for index build lag, or the proxy must accept reduced recall during
high-ingestion periods.

### Challenge 5: No native multi-step proxy pipeline in SQL

Severity: Medium.

The proxy pattern requires: (1) ANN retrieval of top-K candidates by embedding distance,
(2) loading candidate embeddings into the proxy model, (3) scoring each candidate with
the lightweight classifier, (4) re-ranking and returning results. Steps 1-2 can be
expressed in SQL; steps 2-4 require either a UDF (with serialization overhead) or
an application round-trip (fetching embeddings from DB, scoring in Python, optionally
writing back scores).

None of the five systems offer a native SQL function for "run this Python classifier
against these rows." ClickHouse 26.3's WASM UDFs (Wasmtime) could enable step 3
in-database via a Rust or Go implementation, but this is new (2026) and not
production-proven for ML inference workloads at scale. Doris and StarRocks support
Python/Java UDFs with comparable caveats (latency, serialization overhead, resource
isolation).

The practical implication: the proxy pipeline has an unavoidable application layer
that fetches embeddings from the database, scores them, and may or may not write back
results. This adds one network round-trip to every proxy query. For sub-100ms targets,
this is manageable but must be accounted for in latency budgets.


## Recommended direction for experiments (feasibility-checked)

The following is a concrete experiment recommendation, based on the evidence above.
It is feasible with the program's stack: Python + SQL + local (LM Studio) or cloud
(OpenRouter) embedding model, minimal Docker for services.

### Primary experiment: TiDB as HTAP proxy substrate

Rationale: TiDB is the only system among the five that provides true HTAP workload
isolation (TiKV for OLTP, TiFlash for ANN proxy queries), Snapshot Isolation
consistency on the analytical tier, and a shipping HNSW vector index implementation
(beta, v8.5+).

Setup sketch:
1. Run TiDB via Docker (PingCAP provides a TiDB Playground Docker image).
   Use TiDB Cloud Serverless as the alternative if local Docker proves unstable.
2. Define a source table (e.g., product_reviews) in TiDB with a VECTOR(1536) column
   for pre-computed embeddings alongside text content and structured metadata.
3. Build an async embedding pipeline: on each new row write, call the embedding model
   (LM Studio / OpenRouter) asynchronously and update the VECTOR column.
4. Create an HNSW index on the VECTOR column (requires TiFlash replicas enabled on
   the table).
5. Train an offline proxy model (logistic regression, sklearn) on a labeled sample
   (~200-500 rows, labeled by an LLM via OpenRouter).
6. At query time: (a) convert the user's query to an embedding, (b) run ANN retrieval
   in SQL (top-K by cosine distance), (c) fetch candidate embeddings from TiDB, (d)
   score with the proxy model in Python, (e) return ranked results.

What to measure:
- End-to-end proxy query latency (p50, p95, p99) under mixed OLTP write load.
- Recall of proxy queries vs. brute-force exact search (accuracy baseline).
- Embedding freshness gap: fraction of rows in the target corpus that have a non-NULL
  embedding at query time, as a function of write rate.
- TiFlash Snapshot Isolation overhead: time added by Raft index validation under
  varying write load (this is the HTAP-specific variable not measured elsewhere).
- Proxy accuracy drift: re-evaluate proxy F1 on a rolling recent-data sample over time.

Comparison baseline: brute-force cosine similarity scan on TiFlash without HNSW index
(establishes the recall ceiling and the latency of exact search).

### Secondary experiment: ClickHouse OLAP-only proxy (composable architecture)

If TiDB's HTAP complexity is too high for an initial experiment, a simpler alternative
is to run the OLAP-side of the proxy pattern on ClickHouse:

1. Use Postgres or SQLite as the OLTP source (standard Python insert).
2. Replicate to ClickHouse via a CDC pipeline (or direct batch copy for initial data).
3. Store pre-computed embeddings as Array(Float32) with a USearch HNSW index.
4. Run the same proxy pipeline (ANN → candidate embeddings → logistic regression → reranking).
5. Measure latency and recall on ClickHouse's OLAP strengths.

This experiment does not test the HTAP tradeoffs (transaction isolation, freshness gap)
but provides a clean upper-bound baseline for proxy latency/recall on the analytical
retrieval leg alone, which is useful context for interpreting the TiDB HTAP results.


## What's established vs. contested vs. open

### Established (peer-reviewed or well-documented):
- Proxy approximation (embedding + logistic regression) achieves >100x cost and
  latency improvement vs. LLM baseline for semantic filtering with near-equal accuracy
  on most benchmark tasks [1] — SIGMOD 2026, accepted, peer-reviewed.
- TiDB's TiFlash provides Snapshot Isolation with sub-second replication lag [2][3].
- HNSW indexes in all five systems achieve >90% recall at typical query-time parameter
  settings [4][14][16].
- ClickHouse is not designed for HTAP; its HNSW is in-memory and best for <=10M
  vectors [11][12][13].
- Doris v4.0 vector index is restricted to DUPLICATE KEY tables [14][15].
- CockroachDB's vector index backfill blocks table writes [7].

### Contested or uncertain:
- Whether TiFlash's Snapshot Isolation validation overhead is significant in practice
  for proxy query latency (no independent benchmark found for high-write HTAP scenarios).
- StarRocks vector index behavior on Primary Key (upsert) table model — documentation
  is ambiguous.
- Whether ClickHouse WASM UDFs (v26.3) are production-viable for ML inference (feature
  is new, no production case studies found in this pass).

### Open (not resolved by current literature):
- Proxy model drift detection and automated retraining in HTAP contexts — explicitly
  flagged as open in [1].
- How to guarantee (data, embedding) atomicity without unacceptable OLTP write latency
  in any of the five systems.
- Optimal proxy refresh frequency under different HTAP write rates (no benchmarks found).
- Whether product quantization (IVF/IVFPQ) in Doris and StarRocks provides sufficient
  recall for proxy classification tasks at 1536-dim embeddings (recall is
  distribution-dependent and no HTAP-workload benchmarks were found).


## Comparison matrix summary (for downstream use)

System         | True HTAP | Vector Index | Index Type  | Status       | OLTP/OLAP Isolation | Proxy Pattern Fit
TiDB           | Yes       | Yes          | HNSW only   | Beta/v8.5+   | Separate (TiKV+TiFlash) | Best
CockroachDB    | Partial   | Yes (v26+)   | k-means ANN | Experimental  | Shared nodes        | Weakest
ClickHouse     | No (OLAP) | Yes (23.5+)  | HNSW+ANNOY  | Experimental  | N/A (OLAP only)     | Good for OLAP leg
Apache Doris   | Partial   | Yes (v4.0+)  | HNSW+IVF    | Stable (v4)   | Limited             | Good, but DUPLICATE KEY restriction
StarRocks      | Partial   | Yes (v3.4+)  | HNSW+IVFPQ  | Experimental  | Limited             | Good at scale

Key: "Partial" HTAP = has HTAP aspirations but lacks full workload-isolated separation.
