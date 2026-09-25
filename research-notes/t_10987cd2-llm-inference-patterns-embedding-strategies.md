# LLM Inference Patterns and Embedding Strategies for Proxy Approximation

Task: t_10987cd2
Research focus: LLM inference patterns, embedding generation strategies, and
integration architectures for proxy approximation across database categories
(SQL-on-Hadoop, OLAP, HTAP, OLTP, NoSQL), with particular reference to the
SIGMOD 2026 paper "100x Cost & Latency Reduction: Performance Analysis of AI
Query Approximation using Lightweight Proxy Models" (Chung et al., 2026,
arXiv:2603.15970).

Findings are grouped: established technique / active-research direction /
hypothesis/open question. LM/embedding provider policy: LM Studio (local) or
OpenRouter (cloud) only; no Ollama, no raw provider SDKs.

---

## 0. Background: What Proxy Approximation Is

This section defines the reference architecture so downstream sections make
sense without re-reading the source paper.

The proxy approximation pattern (formalised in Chung et al. 2026, building on
UQE from Dai et al., NeurIPS 2024) works as follows:

1. A high-cost "oracle" LLM is available but expensive -- either a proprietary
   API (e.g., Gemini 2.5 Flash) or a self-hosted large model. It is accurate
   but slow and/or costly at table scale (millions of rows).

2. For each incoming AI query operator (semantic filter AI.IF, semantic rank
   AI.RANK), the system asks: can a lightweight proxy model approximate the
   LLM's output for THIS specific prompt and column, on THIS specific dataset?

3. If yes: generate embeddings for the column, sample ~200-500 rows, label them
   with the LLM (the only LLM calls made), train a logistic-regression
   classifier on those embeddings + labels, evaluate it on the training sample
   to estimate accuracy, and if accuracy is within threshold (e.g., <10%
   absolute F1 drop vs. LLM), deploy the proxy for the whole table.

4. If no: fall back to the LLM for the full table.

5. The result: >100x cost and latency reduction on the semantic filter operator
   over BigQuery (OLAP architecture, online training), and up to 991x latency
   reduction on AlloyDB (HTAP architecture, offline pre-trained models).

Critically: the embedding generation step -- computing vector representations
of the unstructured column -- is the foundational infrastructure requirement.
The quality of embeddings controls how separable the classes are in embedding
space, which determines whether a simple linear classifier (logistic regression)
can serve as a proxy. Better embeddings => broader applicability of the proxy
approach.


---

## 1. Established: The Two-Phase Pipeline (LLM as Teacher, Proxy as Inference Engine)

Source: Chung et al. (2026), arXiv:2603.15970 [peer-reviewed, SIGMOD 2026]
Source: Dai et al. (UQE, NeurIPS 2024), arXiv:2407.09522

The core established finding is that the proxy approximation is not a general
"use a smaller model" strategy -- it is a specific workflow:

Phase 1 (LLM as Teacher):
  - Generate embeddings for the unstructured column once.
  - Sample a small representative subset (typically ~200-500 rows for online;
    more for offline with hyperparameter search).
  - Call the LLM on that sample ONLY to produce ground-truth labels.
  - Train a logistic regression (LR) classifier (sklearn default parameters,
    class_weight="balanced" for imbalanced datasets).
  - Evaluate proxy accuracy on the labeled sample; deploy if within threshold.

Phase 2 (Proxy as Inference Engine):
  - For all subsequent rows (or the entire table in one shot): run the proxy
    model for inference. No LLM calls.
  - Fall back to LLM for rows or queries where proxy confidence is low or
    accuracy threshold not met.

Established results (from Table 1 and Table 6 in Chung et al. 2026):

  OLAP (BigQuery, online proxy):
    Table size      | Cost reduction | Latency reduction
    10,000 rows     | 9x             | 1.6x
    100,000 rows    | 81x            | 6x
    1,000,000 rows  | 422x           | 30x
    10,000,000 rows | 728x           | 320x

  HTAP (AlloyDB, offline pre-trained proxy):
    Table size      | Cost reduction | Latency reduction
    10,000 rows     | 9x             | 111x
    (constant across sizes; gain is fixed by inference time ratio)

  Reported accuracy (macro F1 Proxy vs. macro F1 LLM, relative):
    Most datasets: 0.97-1.16 (proxy matches or slightly exceeds LLM)
    Harder cases (e.g., Emotion, Mental Health): ~0.90-0.93 relative accuracy
    Failure cases: highly imbalanced IR ranking tasks where <5 relevant docs/query
      makes balanced sampling near-impossible.

These numbers are from a prototype implementation evaluated at scale (up to
10M rows) on production cloud infrastructure. They are peer-reviewed and
represent the strongest evidence available for this pattern as of 2026.


---

## 2. Established: Embedding Generation Strategies

### 2a. Pre-computed (offline) embeddings

Established technique. The paper explicitly distinguishes "pre-computed" from
"on-the-fly" embedding generation and shows the numbers:

  Pre-computed embeddings (Table 6 in Chung et al. 2026):
    At 10M rows: 728x cost reduction, 320x latency reduction
  On-the-fly (generated per-query, no reuse):
    At 10M rows: 2.5x cost reduction, 5x latency reduction
    (The 2.5x cost reduction reflects that embedding generation costs ~1/3 as
    much as LLM inference, so on-the-fly still avoids the expensive labeling
    step. But the bulk of the gain comes from pre-computation.)

Practical implication: if you have the storage budget, pre-compute and store
column embeddings once. The paper notes that pre-computed embeddings can be
"provided by users" or "available from previous runs" -- they need not be
regenerated for each query if the data is stable. This is the dominant cost-
reduction lever for OLAP workloads.

### 2b. Dense embeddings: model choice matters

Established: the paper uses Google's Gecko (text-embedding-005) as the default.
The Google Cloud blog on this work references "Gemini embedding generators"
(arXiv:2503.07891) as the default, noting these "do the heavy lifting of
bringing semantics to your data."

The practical reason: the proxy model (logistic regression) is a linear
classifier in embedding space. Its accuracy depends entirely on whether the
classes (e.g., "positive review" vs. "negative review") are linearly separable
in the embedding space. High-quality embeddings from a large model produce richer
and more separable representations, which is why simple LR can match or exceed
LLM accuracy on many tasks.

Published benchmark data on embedding model latency (AWS SageMaker JumpStart,
ml.g5.2xlarge / ml.c6i.xlarge instances):
  all-MiniLM-L6-v2:  19.5ms GPU / 27.9ms CPU
  BGE Base En:       21.2ms GPU / 114ms CPU
  E5 Large V2:       32.5ms GPU / 331ms CPU
  GTE Large:         39.7ms GPU / 347ms CPU

For local (CPU) embedding generation (LM Studio context):
  The getzep.com benchmark found open-source sentence-transformer models
  running on CPU outperformed API embedding services in raw latency for
  single-sentence requests, with all-MiniLM-L6-v2 (~5ms GPU, fast on CPU)
  being the fastest. However, MTEB retrieval score for all-MiniLM-L6-v2 is
  ~42.69, vs. ~49.25 for OpenAI text-embedding-ada-002.

  Trade-off: faster local models may produce less separable embeddings,
  requiring a non-linear proxy (e.g., gradient-boosted trees, MLP) rather
  than logistic regression. This is flagged as a hypothesis/open question
  in Section 6 of the paper: "non-linear classifiers will be useful to
  identify even more complex semantic patterns."

Source: getzep.com survey (independent benchmark, not peer-reviewed, but
directionally consistent with AWS numbers)
Source: AWS SageMaker JumpStart embedding latency table (vendor blog, but
directly measured benchmarks)
Source: MTEB leaderboard (community benchmark, widely referenced)

### 2c. Batch vs. real-time embedding generation

Established principle (documented by theneuralbase.com and AWS SageMaker
documentation, consistent with GPU batching fundamentals):

  Batch embedding is 10-100x more GPU-efficient than per-document streaming
  embedding because transformer inference is highly parallelizable. A batch
  of 1000 documents may take 5 seconds total, while 1000 sequential single-
  document requests take 5000ms+ of wall-clock time and leave GPU utilization
  at ~5%.

  For the proxy approximation use case, the column being queried is already
  in the database at query time. Batch pre-computation of all embeddings once
  (at data-load time or as a periodic background job) eliminates the embedding
  step from the query critical path entirely.

  When batch pre-computation is not feasible (new/streaming data), the paper
  shows "on-the-fly" still delivers 5x latency reduction and 2.5x cost
  reduction for OLAP workloads -- the proxy model inference itself is cheap
  even if embedding generation is real-time.

### 2d. Sparse embeddings and hybrid search

Hybrid search (combining sparse/BM25 representations with dense vectors) is
an established technique in information retrieval (Pinecone hybrid search,
pgvector + pg_trgm + RRF), but its role in the proxy approximation pipeline
is different from general semantic search:

  In proxy approximation, the proxy's input features ARE the dense embedding
  dimensions. Sparse features (TF-IDF, BM25) could in principle be concatenated
  with dense embedding dimensions as proxy model input features. The paper does
  not evaluate this; it's an open research direction.

  The paper does note that "for simpler text classification problems, high-
  quality embedding generation can sometimes be skipped in favor of using a
  basic word frequency-based classifier." This is the sparse-feature analogy
  -- but it only applies to very simple tasks and is not the general case.

Active research direction: LOTUS (Patel et al., 2024/2025, VLDB 2025) uses
embedding-based similarity as a "proxy scorer" for semantic join approximation,
orthogonal to the LR classification approach. These two proxy mechanisms
(embedding similarity threshold vs. embedding+LR classification) represent
different points on the accuracy/cost curve and could be combined adaptively.

---

## 3. LLM Inference Patterns: Established Taxonomy

This section covers the inference patterns (synchronous, async, streaming,
cached) and their relevance to each database category.

### 3a. Synchronous (blocking) inference

The baseline pattern: the application makes an LLM API call and blocks until
a response is received. This is the most common pattern and the one the proxy
approximation is designed to REPLACE for the labeling step.

For the labeling step (sampling ~200-500 rows), synchronous inference is
acceptable: latency is bounded because the number of calls is fixed (not
proportional to table size). The paper reports that the labeling step is a
small fraction of total pipeline time.

Latency reference: Gemini 2.5 Flash (the LLM baseline in the paper) runs
at OpenRouter prices; typical API inference for a single classification call
is O(100ms-1s) depending on prompt length and output tokens.

### 3b. Asynchronous / batch inference

Established: for the labeling step (sending 200-500 rows to the LLM), async
batching is more efficient than sequential synchronous calls. The paper
mentions the labeling step can be parallelized ("distributed execution").

For the proxy approximation workflow specifically:
  - The sampling step is parallelizable over multiple workers and shards.
  - The labeling step sends N samples to the LLM -- async batching here
    reduces total labeling time from N * (LLM latency) to
    ceil(N/batch_size) * (LLM latency).
  - The training step (sklearn LR) is serial in the paper's prototype to
    "minimize communication and scheduling overheads" -- LR training on
    200-500 rows is sub-second anyway.

For LLM serving infrastructure: vLLM (continuous batching, PagedAttention) is
the established pattern for maximizing GPU utilization on a self-hosted LLM.
vLLM achieves 85-92% GPU utilization under high concurrency vs. 68-74% for
HuggingFace TGI (arXiv:2511.17593v1). For the labeling step in proxy
approximation, the LLM is called on a small fixed sample, so high-throughput
serving infrastructure is less critical than for the full-table case.

### 3c. Streaming inference

Streaming (token-by-token output from the LLM) is relevant for generative
tasks (summarization, generation), NOT for classification-type AI operators
(AI.IF semantic filter, AI.RANK semantic rank). The proxy approximation
targets classification operators. Streaming inference is not a pattern that
applies here, except if the LLM is used for labeling in a chain-of-thought
(CoT) setting where the full reasoning trace is streamed. The paper uses
Gemini 2.5 Flash for labeling and does not mention streaming output.

### 3d. Semantic caching

Established technique for reducing LLM costs in repeated-query scenarios
(GPTCache, Bang 2023; GPT Semantic Cache, arXiv:2411.05276; MeanCache,
arXiv:2403.02694):

  The core idea: store embeddings of past queries; when a new query arrives,
  check if any stored embedding is within a cosine similarity threshold; if
  yes, return the cached LLM response without calling the LLM.

  Published results (GPT Semantic Cache, arXiv:2411.05276): 61.6-68.8% cache
  hit rates across query categories; >97% positive hit precision (i.e., when
  a cache hit is declared, the response is appropriate).

  Semantic caching sits ABOVE the proxy approximation layer in the stack:
  - If the same (or near-identical) AI query prompt arrives again for the
    same table, semantic caching can serve the cached proxy model's output
    without re-training.
  - The proxy model itself is already a form of caching: once trained, it
    serves the entire table without further LLM calls.

Relevance to proxy approximation: semantic caching is most useful when the
AI query prompt is repeated across multiple sessions or users. The proxy model
already handles within-session re-use (once trained, it covers the whole
table). Cross-session re-use of the proxy model (offline strategy) is what
AlloyDB implements via "offline trained proxy models for known workload
patterns" -- which is semantically equivalent to caching the trained proxy
model keyed on (prompt, table).

### 3e. Quantized / distilled models for the labeling step

Active research direction: the paper uses Gemini 2.5 Flash (a capable but not
the largest model) for labeling. The key insight is that the LLM is called on
a small SAMPLE, so the per-query cost of even a large model is bounded. Using
a smaller/quantized model for labeling would reduce cost further but might
produce lower-quality labels, which could degrade proxy accuracy.

The paper notes that for the offline training case, one can "scale the test-
time compute (Snell et al., 2024; Muennighoff et al., 2025) to improve the
LLM labeling accuracy (e.g., extra thinking and verification)" -- i.e., use a
LARGER and more careful model for offline labeling than for online labeling.

Hypothesis: for simple binary classification tasks (positive/negative
sentiment), a quantized small model (e.g., Llama 3.1-8B-Instruct via LM
Studio, 4-bit quantized) could label a 200-row sample accurately enough
for the proxy to be trained effectively. For harder tasks (multi-class,
nuanced reasoning), a larger model matters more. This is testable.

---

## 4. Integration Points by Database Category

### 4a. OLAP databases (BigQuery, Redshift, Azure Synapse, Athena, Microsoft Fabric)

The paper's primary OLAP architecture (BigQuery) is the reference:

  Integration point: application layer (external to the database)
    - Python application or query engine middleware manages the pipeline:
      embed column, sample, label via LLM API, train proxy, predict.
    - The database itself executes the data retrieval (SELECT) and the proxy
      prediction scores are applied as a post-processing filter or ranking.
    - SQL-level integration: the proxy could be wrapped as a Remote Function
      or UDF (BigQuery Remote Functions, Redshift Lambda UDF, Spark UDF on
      Synapse), but the paper's prototype invokes the proxy in the application
      layer, not as a UDF.

  Recommended pattern for OLAP (established, from the paper):
    Online training (for ad hoc queries):
      1. SELECT column FROM table -- fetch the column data.
      2. Generate embeddings (batch, pre-computed or on-the-fly).
      3. Sample ~200-500 rows; label with LLM (async batch calls).
      4. Train LR proxy on labeled sample.
      5. Predict across entire column using proxy.
      6. Apply filter/rank using proxy scores to return final result rows.
    Offline training (for recurring queries):
      1. At data-load time, generate and store embeddings for the column.
      2. For known query patterns, pre-train proxy models offline.
      3. At query time: load pre-trained proxy, predict, filter/rank.

  Bottleneck: at 10M rows with 1536-dimensional embeddings (float32), storing
  the embedding column requires 10M * 1536 * 4 bytes = ~60GB. For OLAP
  systems that charge for storage, this is a non-trivial cost. The paper does
  not directly address storage cost; this is a practical constraint.

  Latency profile (from Redshift research note, task t_7f188f7b):
    Redshift has no native vector type; embeddings stored as SUPER (JSON array).
    Brute-force cosine similarity is O(N) per query; only feasible for small N
    or via offloading to a co-deployed vector store (OpenSearch, pgvector).
    For proxy approximation in Redshift, the proxy would run in the application
    layer (Python/Spark), not inside Redshift SQL.

  SQL-on-Hadoop (Athena, task t_4e7a5728):
    Athena is serverless; UDF support (Lambda UDFs) exists but has cold start
    latency. The proxy model would most naturally run as a Spark UDF on EMR
    (for bulk prediction) or as a Python lambda alongside Athena. Pre-computed
    embeddings stored in S3/Parquet, loaded by the proxy. Same architecture
    as BigQuery OLAP pattern but with Spark as the execution layer.

### 4b. HTAP databases (AlloyDB, MySQL, PostgreSQL, CockroachDB, TiDB)

The paper's AlloyDB HTAP architecture is the reference:

  Integration point: middleware (a sidecar process inside the database VM)
    - AlloyDB implements AI operators (AI.IF, AI.RANK) as SQL functions.
    - The proxy model is pre-trained offline and loaded as a sidecar service.
    - At query time, the SQL function calls the sidecar to score the column.
    - AlloyDB's ML integration (google-cloud-aiplatform, or a local model
      service) handles embedding generation for the query vector at query time.
    - Column embeddings are pre-computed and stored.

  For PostgreSQL + pgvector (OLTP/HTAP pattern, task t_9fe0b568):
    - pgvector stores pre-computed column embeddings as vector columns.
    - The proxy model could be deployed as a Postgres function via PL/Python
      or as an external service called from a trigger or stored procedure.
    - Alternatively: the application layer runs the proxy prediction and uses
      the scores to construct a WHERE clause or ORDER BY for a subsequent SQL
      query.

  For MySQL (task t_6f5097bc):
    - MySQL has limited vector support (no native ANN index); embeddings would
      be stored in a BLOB or via MySQL 9.0+ vector column type (brute-force).
    - Proxy model would run in the application layer, not inside MySQL.

  Latency constraint for HTAP:
    Sub-second query latency is required. This means:
    - Column embeddings MUST be pre-computed and indexed; no on-the-fly
      embedding at query time for the full column.
    - The proxy model MUST be pre-trained offline; no sampling/labeling/
      training during query execution.
    - Proxy inference (LR scoring on pre-computed embeddings) is O(N * D)
      where N is the number of candidate rows and D is embedding dimensionality.
      For N=10,000 rows and D=768, this is ~7.7M floating-point operations --
      sub-millisecond on a single CPU core.
    - The paper reports "constant latency gain" for AlloyDB offline proxy
      across table sizes, driven purely by the difference in LR vs. LLM
      inference time.

### 4c. OLTP databases (PostgreSQL, MySQL standalone, SQL Server)

For OLTP, the semantic filter is not typically applied to full-table scans
(OLTP queries are row-oriented, indexed by primary key or indexed columns).
The proxy approximation is most relevant when:
  - A WHERE clause includes a semantic predicate (e.g., "filter reviews that
    mention delivery issues" applied to a reviews table).
  - The semantic predicate is applied AFTER a conventional indexed lookup
    narrows the candidate set to a manageable size (e.g., 100-10,000 rows).

In this scenario, the proxy approximation becomes a post-filter rather than
a full-table scan. For 100-10,000 rows, even LLM inference may be feasible;
the proxy's advantage grows with candidate set size.

Integration point for OLTP: application layer
  - The application runs the conventional SQL query to retrieve candidates.
  - The application calls the proxy model (pre-loaded in memory) to score
    and filter the candidate rows.
  - The proxy model is pre-trained offline for known semantic predicates.

### 4d. NoSQL databases (MongoDB, Cassandra, DynamoDB, Cosmos DB)

NoSQL databases generally lack SQL-level semantic operators. The proxy
approximation pattern applies at the application layer:

  MongoDB Atlas Vector Search / Cosmos DB with DiskANN: these provide native
  ANN vector search over pre-computed embeddings. The proxy approximation is
  less relevant here because the vector search itself is already efficient
  (no LLM calls needed for retrieval). Where it applies: when the query
  requires a semantic classification decision AFTER the ANN retrieval
  (e.g., "is this retrieved document actually about X?" -- a re-ranking step).

  Document databases without vector search (Cassandra, DynamoDB):
  The pattern is identical to OLAP -- embeddings stored as a column (JSON or
  binary), proxy model runs in the application layer.

### 4e. Summary table: integration point by database category

  Category            | Integration Point         | Training Strategy | Embedding Storage
  SQL-on-Hadoop       | App layer / Spark UDF     | Online or offline | Parquet on S3
  OLAP (BigQuery-type)| App layer / Remote Fn     | Online preferred  | Table column (managed)
  HTAP (AlloyDB-type) | Middleware sidecar / SQL Fn| Offline required | Pre-indexed column
  OLTP (Postgres type)| App layer post-filter     | Offline preferred | pgvector column
  NoSQL (doc store)   | App layer                 | Offline preferred | Document field / separate index


---

## 5. Sampling Strategies for Proxy Training

Established findings from Section 5.4 of Chung et al. (2026):

  Three strategies evaluated:
    Random sampling: cheap, works well when population class balance is low
      (imbalance ratio < ~5). For well-balanced tasks, random sampling is as
      effective as active learning.
    Top-K similarity (retrieve rows most similar to query): biases toward one
      class; produces WORSE class balance than random sampling. Not recommended
      for the labeling step.
    Active Learning / stratified (AL): uses proxy model confidence to identify
      likely minority-class examples, ensuring balanced training. More expensive
      (requires iterative proxy training during sampling) but critical for
      highly imbalanced datasets.

  Default recommendation (established):
    Use random sampling by default. If population imbalance ratio > 5:1,
    switch to AL/stratified sampling. This heuristic is derived from the
    paper's ablation study.

  Failure mode: IR-type ranking tasks where the number of relevant
  documents per query is very small (e.g., 1-5 out of 5000+ documents).
  In these cases, even stratified sampling cannot produce a balanced training
  set, and the proxy falls back to the LLM baseline. The cross-attention
  re-ranker (non-proxy, embedding-based) outperforms the LR proxy on such
  tasks.


---

## 6. Imbalanced Label Handling

Established from Section 4.2 of Chung et al. (2026):

  The default fix: class_weight="balanced" in sklearn LogisticRegression.
  This assigns higher loss weight to minority-class examples inversely
  proportional to class frequency. The paper validates this as the "most
  stable, cost-efficient solution."

  When class_weight="balanced" is insufficient (not enough minority examples):
    Apply SMOTE (Synthetic Minority Over-sampling Technique). More expensive
    but handles extreme imbalance.

  The paper uses all default sklearn hyperparameters except class_weight.
  Its ablation study (Section 5.7) shows that hyperparameter tuning does not
  significantly improve results over defaults when using high-quality embeddings.
  This is a useful practical constraint: no tuning budget is required.


---

## 7. Adaptive Proxy Model Selection

Established from Section 4.4 and 6.1 of Chung et al. (2026):

  The quality threshold (epsilon): the proxy is deployed only if its accuracy
  on the training sample is within epsilon = 0.1 (10 absolute percentage
  points) of the LLM baseline F1. Otherwise, the system falls back to the LLM.

  The adaptive selection framework can be extended (future direction per
  Section 6.1): instead of choosing between one proxy and the LLM, choose
  from a set of proxy models of increasing sophistication:
    1. Simple LR on embedding vectors (current default)
    2. Non-linear classifiers (gradient-boosted trees, MLP)
    3. Cross-attention re-ranker (for ranking tasks)
    4. LLM baseline (most expensive, most accurate)

  This hierarchical selection is not yet implemented in the paper's prototype
  but is identified as the primary future direction.

  Practical implication: for implementation, start with LR (cheapest) and
  add a re-ranker as a second tier for ranking tasks. Adding a third tier
  (non-linear classifier) is speculative pending further evidence.


---

## 8. Embedding Model Dimensionality Trade-offs

The paper uses Gecko (text-embedding-005), which is a 768-dimensional model.
Section 5.6 of the paper evaluates embedding dimensionality but the specific
results are not extracted in the retrieved text. General established findings
from the MTEB literature (arXiv:2406.01607):

  Matryoshka Representation Learning (MRL): trains embeddings at multiple
  nested granularities so truncating to lower dimensions preserves quality.
  Models like text-embedding-3-small (OpenAI) and Gecko support MRL-style
  dimension reduction.

  Trade-off: lower dimensions (e.g., 256 vs. 768) reduce storage and proxy
  training/inference cost but may reduce class separability in embedding space,
  degrading proxy accuracy. The right choice depends on the task.

  For pre-computed embedding storage at 10M rows:
    768-dim float32:  ~30GB
    768-dim float16:  ~15GB (pgvector halfvec analogy)
    256-dim float32:  ~10GB
    768-dim int8:     ~7.5GB (scalar quantization)

  Hypothesis: using MRL-capable models (e.g., text-embedding-3-small at 256
  dims via OpenAI API, or a local equivalent) could reduce storage by 3-4x
  with modest accuracy loss -- worth benchmarking before committing to full-
  dimension storage.


---

## 9. Practical Constraints and Bottlenecks

### 9a. Embedding generation cost

For 10M rows at 256 tokens/row, generating embeddings via API:
  OpenAI text-embedding-3-small: $0.02/1M tokens => 10M * 256 / 1M * 0.02 = $51.20
  OpenAI text-embedding-3-large: $0.13/1M tokens => ~$332.80
  Local embedding model (LM Studio, all-MiniLM-L6-v2 on CPU): ~$0 per-token,
    but at 27.9ms per batch item on CPU * 10M rows (with batching of 100 =>
    100,000 batches * ~500ms each) = ~50,000 seconds = ~14 hours single-threaded.
    GPU acceleration would cut this to ~2-3 hours. One-time cost.

  Key point: embedding generation is a one-time batch cost (for pre-computed
  embeddings), not a per-query recurring cost. The amortized cost over many
  queries makes even expensive embedding models viable.

### 9b. Proxy model training latency

From Section 5.2 of Chung et al. (2026): "the cost of model training is
insignificant even at small data size." sklearn LR on 200-500 rows with
768-dimensional features trains in <1 second on a single CPU core. This is
not a bottleneck.

### 9c. Data freshness / proxy staleness

For offline pre-trained proxies (HTAP pattern): the proxy model is trained
on a sample of the table at training time. If the data distribution shifts
(e.g., new product categories added to a reviews table), the proxy may
become inaccurate. The paper acknowledges this requires "periodic retraining."

No specific retraining cadence is prescribed. This is an open operational
question: how to detect distribution shift in the data that would invalidate
the proxy. Hypothesis: monitoring proxy accuracy on a rolling held-out sample
of recent rows (labeled periodically with the LLM) is a feasible detection
mechanism.

### 9d. Column-level granularity

The proxy model is trained per (prompt, column). If the same table has
multiple semantic filter predicates on different columns, each (prompt, column)
pair requires its own proxy model. For a table with M semantic predicates and
P columns, this requires M*P proxy models. In practice, queries tend to
reuse a small set of predicates; the offline strategy naturally captures this.

### 9e. Compatibility with existing query optimizers

The paper discusses how the proxy approximation is "orthogonal" to plan-level
optimizations (operator reordering, model cascading used by LOTUS, DocETL).
Integrating proxy approximation INTO a plan-aware optimizer is identified as
a future direction (Section 6.2 of the paper). For the current implementation:
the proxy runs in the application layer, independent of the database's query
optimizer.


---

## 10. Open Questions and Active Research Directions

1. Non-linear proxy models (hypothesis, from paper's Section 6.1):
   For tasks where simple LR fails (highly nuanced semantic reasoning),
   gradient-boosted trees or shallow MLPs over embedding features might
   serve as intermediate-tier proxies. No published evaluation yet.

2. Multi-modal embeddings (from paper's Section 4.1): the proxy model
   "easily extends to non-textual data embeddings generated with various
   and multimodal embedding models." The implication for databases with
   image or audio columns (e.g., product catalogs, media databases) is
   unexplored but structurally the same pattern.

3. AI JOIN operator: the Google Cloud blog (cloud.google.com/blog/products/
   data-analytics/more-than-100x-faster-and-cheaper-llm-powered-sql-queries-
   with-proxy-models) mentions extending proxy applicability to AI joins.
   The paper's current scope is semantic filter (AI.IF) and rank (AI.RANK).
   Proxy-based join approximation is explicitly an open direction.

4. Embedding model for labeling vs. embedding model for proxy features:
   The paper uses the same model (Gecko) for both query embedding (used in
   sampling/Top-K) and as proxy model features. Using a different, cheaper
   model for proxy features (while using a higher-quality model for sampling)
   is unexplored.

5. Integration with semantic caching (hypothesis): combining offline proxy
   models with semantic caching of query-level results would provide two
   layers of acceleration: (1) proxy avoids LLM inference per row, (2)
   semantic cache avoids re-running the proxy for semantically repeated
   queries. The interaction between these two layers is not studied.


---

## 11. Testable Experiment Specification

The following is a minimal experiment that can be run with Python/SQL on the
program's stack (LM Studio local or OpenRouter cloud, no proprietary cloud
databases required).

Goal: replicate the core proxy approximation finding at small scale and
measure embedding model quality vs. proxy accuracy.

Dataset: Amazon Polarity (400K rows, binary sentiment; used in the paper).
  Available at HuggingFace: datasets.load_dataset("amazon_polarity").

Components:
  1. Embedding generation: compare three embedding models available locally
     via LM Studio or OpenRouter:
       a. all-MiniLM-L6-v2 (fast, 384-dim, CPU-feasible)
       b. text-embedding-3-small via OpenRouter (1536-dim, higher quality)
       c. text-embedding-3-large via OpenRouter (optional, slower)
     Generate embeddings for 10K rows (manageable on local hardware).
     Store in a DuckDB or SQLite table (column: embedding BLOB or float array).

  2. LLM labeling: sample 200 rows; send to an LLM via OpenRouter (e.g.,
     Llama-3.1-8B-Instruct, quantized) with the prompt
     "Review is positive: <review_text>". Collect binary labels.

  3. Proxy training: fit sklearn LogisticRegression(class_weight="balanced")
     on the 200 labeled rows * embedding features.

  4. Proxy evaluation: predict on the remaining 9,800 rows. Compare against
     ground-truth labels (available in the dataset). Report macro F1.

  5. LLM baseline: for a random 200-row held-out test set, run the full LLM
     for comparison. Report macro F1 and latency.

  6. Vary: embedding model (a vs. b vs. c), sample size (50 vs. 200 vs. 500),
     imbalance technique (default vs. class_weight="balanced" vs. SMOTE).

What to measure:
  - Proxy macro F1 vs. LLM macro F1 (relative accuracy)
  - Proxy inference latency (per 10K rows)
  - LLM labeling latency (per 200 rows)
  - Total pipeline latency (end-to-end for first-time query)

This is fully feasible with Python + DuckDB + sklearn + sentence-transformers
+ OpenRouter API. No cloud database infrastructure required for the initial
experiment.

---

## Sources

[1] Chung, Yeounoh et al. "100x Cost & Latency Reduction: Performance Analysis
    of AI Query Approximation using Lightweight Proxy Models." SIGMOD 2026.
    arXiv:2603.15970. [peer-reviewed, SIGMOD 2026]

[2] Dai, Z. et al. "UQE: A Query Engine for Unstructured Databases." NeurIPS
    2024. arXiv:2407.09522. [peer-reviewed, NeurIPS 2024]

[3] Patel, Liana et al. "Semantic Operators and Their Optimization: Enabling
    LLM-Based Data Processing with Accuracy Guarantees in LOTUS." VLDB 2025.
    arXiv:2407.11418. [peer-reviewed, VLDB 2025]

[4] Google Cloud Blog. "More than 100x Faster & Cheaper LLM-Powered SQL Queries
    with Proxy Models."
    https://cloud.google.com/blog/products/data-analytics/more-than-100x-faster-
    and-cheaper-llm-powered-sql-queries-with-proxy-models [vendor blog, same team]

[5] "GPT Semantic Cache: Reducing LLM Costs and Latency via Semantic Embedding
    Caching." arXiv:2411.05276. [preprint, not peer-reviewed]

[6] MeanCache: "Privacy-Aware Semantic Cache for Large Language Models."
    arXiv:2403.02694. [preprint, not peer-reviewed]

[7] vLLM Blog. "Inside vLLM: Anatomy of a High-Throughput LLM Inference
    System." https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html [vendor docs]

[8] arXiv:2511.17593v1. "Comparative Analysis of LLM Inference Serving Systems:
    vLLM and HuggingFace TGI." [preprint, empirical benchmark]

[9] AWS SageMaker JumpStart blog. "Text embedding and sentence similarity
    retrieval at scale."
    https://aws.amazon.com/blogs/machine-learning/text-embedding-and-sentence-
    similarity-retrieval-at-scale-with-amazon-sagemaker-jumpstart/
    [vendor blog, directly measured latency numbers]

[10] getzep.com survey. "A Survey of Embedding Models (and why you should look
    at latency)." https://blog.getzep.com/text-embedding-latency-a-semi-
    scientific-look/ [independent benchmark, not peer-reviewed]

[11] arXiv:2406.01607v2. "Recent advances in universal text embeddings."
    [survey paper, not independently peer-reviewed on each claim]

[12] theneuralbase.com. "Real-time vs batch indexing."
    https://theneuralbase.com/semantic-search/learn/advanced/real-time-vs-batch-
    indexing/ [educational/editorial, consistent with GPU batching fundamentals]

[13] Prior program research notes:
    t_9fe0b568 (PostgreSQL semantic querying)
    t_7f188f7b (Redshift semantic querying)
    t_52851042 (Microsoft Fabric semantic querying)
    t_4e7a5728 (Athena semantic querying)
    t_66c2feb4 (Azure Synapse semantic querying)
    t_6f5097bc (MySQL semantic querying)
