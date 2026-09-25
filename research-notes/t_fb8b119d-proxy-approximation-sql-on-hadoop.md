# Proxy Approximation in SQL-on-Hadoop Systems (Athena, Presto, Trino, Spark SQL)

Task: t_fb8b119d -- Research proxy approximation capabilities for semantic querying
in SQL-on-Hadoop systems: AWS Athena, Presto, Trino, Apache Spark SQL.

Scope note: "proxy approximation" here covers two related but distinct concepts:

  (A) The academic/industry research sense: using cheap, lightweight "proxy"
      models (embedding-based classifiers, SVM, XGBoost, linear regression)
      trained on a small LLM-labeled sample to approximate expensive LLM-based
      semantic operators (semantic filter, semantic ranking) at orders-of-
      magnitude lower cost. This is the framing from the Google SIGMOD '26 paper
      (Chung et al., 2026) and its predecessor work (UQE, LOTUS).

  (B) The architectural approximation sense: approximating nearest-neighbor
      or semantic similarity search within a SQL-on-Hadoop engine that lacks
      native vector indexing, using techniques like LSH, K-Means pruning,
      embedding quantization, or offloaded vector retrieval.

Both framings are addressed. LM/embedding provider policy for any experiment
built from this doc: LM Studio (local) or OpenRouter (cloud) only -- no Ollama,
no raw provider SDKs.

AWS Athena's baseline capabilities are covered in the prior research note
t_4e7a5728. This document focuses on what is new -- the proxy approximation
framing, Presto/Trino specifics, and Spark SQL's distinct capabilities --
and provides the cross-system comparison requested for the matrix.

---

## Hard architectural constraint: none of these systems has native vector support
## as of mid-2026 in their open-source form

This is the foundational constraint before any other finding.

Open-source Presto, Trino, and Apache Spark SQL do not have a native VECTOR
column type, ANN index, or approximate nearest-neighbor execution path in their
standard releases as of September 2026:

  - Trino: feature request #29214 ("Add Native Vector Data Type Support") was
    opened April 22, 2026, labeled "syntax-needs-review", and has no assigned
    developer or scheduled milestone as of this writing. The proposal covers a
    phased roadmap: phase 1 (read vector columns from Elasticsearch/Oracle),
    phase 2 (basic similarity functions), phase 3 (ANN push-down, future). [1]

  - Presto: IBM watsonx.data (a commercial Presto distribution) has a JVector
    integration in private preview -- described explicitly as "early
    experimentation and feedback only and is not recommended for production use."
    It stores embeddings as ARRAY (no native vector type), creates JVector-based
    indexes in S3, and executes ANN top-K queries. The feature is controlled by
    a disabled-by-default flag. It is NOT in open-source Presto as of this
    research. [2]

  - Spark SQL (open-source Apache Spark): Spark 4.2 (released July 2026) added
    vector distance and similarity functions, vector normalization, vector
    aggregation, and the NEAREST BY top-K ranking join. However, the NEAREST BY
    implementation is explicitly brute-force only. The SPARK-56395 JIRA states:
    "This proposal adds the SQL syntax and brute-force (exact) execution path
    for top-K ranking joins. It does NOT cover: Vector index creation or
    management. Index DDL and indexed approximate nearest neighbor (ANN)
    execution are planned as subsequent work." [3]

  - AWS Athena: no vector support; covered extensively in t_4e7a5728.

The commercial/managed variants diverge: Databricks (built on Spark) has Mosaic
AI Vector Search (GA May 2024, renamed Databricks AI Search in 2026), which is a
full HNSW-indexed vector database integrated with Delta Lake and Unity Catalog.
This is a Databricks-proprietary feature, not part of open-source Spark. [4]

Sources:
[1] GitHub trinodb/trino issue #29214, "Add Native Vector Data Type Support"
    (opened Apr 22, 2026, status: open) --
    https://github.com/trinodb/trino/issues/29214
[2] IBM Cloud Docs, "JVector integration with Presto (Private preview)" --
    https://cloud.ibm.com/docs/watsonxdata?topic=watsonxdata-jvector
[3] SPARK-56395 JIRA and Databricks/Spark 4.2 release notes (July 2026);
    discussion source: https://reasoncore.dev/post/apache-spark-42-adds-native-vector-search-when-you-can-skip-a-vector-db
[4] Databricks documentation, "Vector Search" (AWS), GA May 2024 --
    https://docs.databricks.com/aws/en/generative-ai/vector-search


---

## 1. Established technique: Trino/Presto ML plugin as a lightweight proxy classifier

Trino ships a machine learning plugin that exposes SVM-based in-SQL model
training and inference functions:

  learn_classifier(label, features) -> Classifier
  learn_libsvm_classifier(label, features, params) -> Classifier
  classify(features, model) -> label

The pattern is: aggregate over labeled rows to produce a model, then apply
the model in a subquery to unlabeled rows. This is the structural pattern
proxy approximation needs: train on a labeled sample, apply to full corpus.

Key constraint: the features argument takes MAP<BIGINT, DOUBLE>, not a float
array. This was designed for sparse structured feature vectors, not
high-dimensional dense embeddings (768-1536 dimensions). If embeddings are
stored as ARRAY<DOUBLE>, they must be converted to MAP<BIGINT, DOUBLE> (with
integer index keys for each dimension) to be passed to the ML functions. This
conversion is possible in SQL (using a sequence-based unnest and map_from_entries
pattern) but is verbose and likely carries significant overhead for high-dim
embeddings.

A further limitation: the trained model cannot be saved natively. The Trino ML
docs state: "The trained model can not be saved natively, and needs to be passed
in the format of a nested query. As a result you need to run the training process
at the same time when predicting values." This means every query re-trains the
classifier from scratch on the labeled sample, which is expensive for online
queries. This eliminates efficient online proxy approximation as defined in the
Google SIGMOD '26 paper.

For proxy approximation in the semantic classification sense, this is usable
only in batch-offline mode:
  - Pre-select a labeled sample (rows with known LLM-assigned labels)
  - Write a query that trains the classifier in a CTE over those rows
  - Apply classify() to all remaining rows in the outer query

This is technically feasible but computationally expensive relative to Python-
side sklearn or equivalent, which can train faster outside the database and
produce a serialized model. There is no benchmark in the literature comparing
the Trino ML plugin to external Python proxy model training for this use case.

Verdict: the ML plugin is a real, established capability, but its MAP<BIGINT,
DOUBLE> input format, inability to persist models, and joint train-and-infer
design make it an awkward fit for high-dimensional embedding-based proxy
approximation. It was designed for structured feature vectors, not LM embeddings.

Sources:
[5] Trino documentation, "Machine learning functions" --
    https://trino.io/docs/current/functions/ml.html


---

## 2. Established technique: LSH-based approximate similarity in Spark MLlib

Apache Spark MLlib provides Locality-Sensitive Hashing as a standard library
feature since Spark 2.x, with two concrete algorithms:

  (a) BucketedRandomProjectionLSH: approximate nearest neighbor search for
      Euclidean (L2) distance. Projects vectors to random hyperplanes and
      hashes them to buckets. Supports approxNearestNeighbors() and
      approxSimilarityJoin() operations.

  (b) MinHashLSH: approximate similarity for Jaccard distance (set similarity).
      Not useful for dense embedding similarity.

Critical limitation: Spark MLlib's LSH does NOT natively support cosine
similarity. BucketedRandomProjectionLSH approximates Euclidean distance, which
for unit-normalized vectors gives the same ranking as cosine similarity -- but
only if vectors are normalized to unit length. Most embedding models (e.g.,
sentence-transformers, OpenAI text-embedding models) output approximately-
normalized vectors, but explicit normalization before LSH bucketing is required
to make L2 approximate cosine ranking.

The approxNearestNeighbors() API returns "fewer than k rows when there are not
enough candidates in the hash bucket" -- which is an acknowledged limitation,
not an error condition. Recall is not guaranteed and depends on the number of
hash tables (numHashTables parameter) and bucket width.

No peer-reviewed independent recall benchmark for Spark MLlib LSH was found
in this research pass. The Spark docs mark approxNearestNeighbors as
experimental. This is established tooling but with accuracy characteristics
that are corpus- and parameter-dependent and not well-characterized by
independent literature.

Sources:
[6] Apache Spark MLlib docs, "LSH Operations" --
    https://spark.apache.org/docs/latest/ml-features
[7] Apache Spark source, LSH.scala -- https://github.com/apache/spark/blob/master/mllib/src/main/scala/org/apache/spark/ml/feature/LSH.scala


---

## 3. Established technique: Spark 4.2 brute-force vector SQL primitives

Apache Spark 4.2 (July 2026) introduced native SQL vector functions:
  - vector_distance(v1, v2, metric) and vector_similarity functions
  - Vector normalization and aggregation
  - NEAREST BY top-K ranking join (exact/brute-force)

The NEAREST BY syntax is:
  SELECT ...
  FROM corpus
  NEAREST BY <distance_expression> LIMIT k

This scans all rows, computes the distance to the query vector, and returns
the top k. It is O(N) per query in terms of data touched.

The EXACT vs. APPROX contract is part of the syntax but only EXACT is
implemented: "future index-backed ANN" is the roadmap, not the current release.

Arrow-optimized Python UDFs are enabled by default in Spark 4.2. This is
practically important: a PySpark UDF that calls an embedding model (LM Studio
or OpenRouter) via Python has lower per-row overhead than in earlier Spark
versions where Python UDF serialization was a bottleneck.

Use case for proxy approximation:
  1. Store embeddings in a Spark/Delta table (computed once offline via PySpark
     UDF calling the embedding model).
  2. At query time, serialize the query embedding as a literal ARRAY and use
     NEAREST BY or ORDER BY vector_distance(...) LIMIT k.
  3. For semantic classification (proxy model): apply a pre-trained model's
     weights as a SQL expression or via a UDF over the stored embeddings.

For step 3, the proxy model's predict function can be expressed as:
  - Dot product of stored embedding with learned weight vector (linear model):
    reducible to a dot product SQL expression using built-in Spark 4.2 vector
    functions.
  - SVM/XGB: requires a UDF, but Arrow UDFs in Spark 4.2 make this feasible.

This is the cleanest architectural path for proxy approximation within an open-
source SQL-on-Hadoop system. It requires:
  - A one-time batch embedding step (PySpark calling LM Studio or OpenRouter)
  - Offline proxy model training in Python (sklearn SVM, logistic regression,
    or XGBoost) on a labeled sample
  - Model weights stored and applied at query time via a Spark SQL expression
    or Arrow UDF

No published benchmark for this specific combination (Spark 4.2 vector
functions + proxy model application) was found; this is an area where
independent measurement is warranted.

Sources:
[3] Spark 4.2 NEAREST BY, SPARK-56395 (see above)
[8] Reasoncore, "Apache Spark 4.2 Adds Native Vector Search" (July 25, 2026) --
    https://reasoncore.dev/post/apache-spark-42-adds-native-vector-search-when-you-can-skip-a-vector-db


---

## 4. Academic foundation: proxy approximation theory and results

This section covers the research literature that defines what "proxy
approximation" means technically and what results have been demonstrated.

### 4.1. UQE (Universal Query Engine) -- NeurIPS 2024

Bo Dai, Yuchen Zhuang, Xingchen Wan, Dale Schuurmans (Google DeepMind)
proposed the foundational approach: sample a small fraction of rows, run
expensive LLM inference to get labels, train a cheap proxy model on the
labeled embeddings, apply it to the rest of the dataset. UQE focused on
binary classification (filter) semantics. Published at NeurIPS 2024.
ArXiv: 2407.09522. [9]

### 4.2. LOTUS -- VLDB 2025 (published July 2025)

Patel, Jha, Pan, Gupta, Asawa, Guestrin, Zaharia (Stanford/Berkeley).
Published in Proceedings of the VLDB Endowment, Volume 18, Issue 11, July 2025.
Citations: 7 (rapidly growing field).

LOTUS extends the proxy approximation idea to a full programming model of
"semantic operators" (sem_filter, sem_topk, sem_join, sem_agg, sem_group_by)
with formal accuracy guarantees. Key differences from UQE:
  - Statistical accuracy guarantees (probabilistic bounds on result quality
    rather than purely empirical).
  - Model cascade: use embedding-based retrieval as a pre-filter, then apply
    LLM only to the retrieved candidates.
  - Optimizations: up to 1,000x speedups on semantic filter/join/top-k by
    algorithmic approximation.

LOTUS uses FAISS for vector similarity search internally. It is implemented
as a Python/pandas-like API over dataframes, not as in-SQL operators.

Accuracy results (peer-reviewed):
  - Semantic top-k: 5.9-49.4% higher nDCG@10 than vanilla retriever and
    reranker baselines, while 1.67-10x faster.
  - Semantic filter: can run 7-34x faster than naive LLM-over-all-rows
    implementation with accuracy preservation.
  - Semantic join: 800x faster than naive join on BioDEX dataset.

The LOTUS results are benchmarked, peer-reviewed (VLDB), and reproducible
(code at https://github.com/lotus-data/lotus). They are the strongest
published evidence base for proxy approximation's accuracy/cost properties.

LOTUS is built on pandas-like Python APIs, not SQL. Integrating it with a
SQL-on-Hadoop engine requires extracting the relevant data via SQL, processing
with LOTUS in Python, and returning results. It does not plug into
Presto/Trino/Spark SQL as a native operator. [10]

### 4.3. Google SIGMOD '26 paper (accepted, published 2026)

Chung, Desai, He, Xiao, Hottelier, Kom Samo, Khadilkar, Chen, Idicula, Ozcan,
Halevy, Papakonstantinou (Google Cloud). Accepted at ACM SIGMOD 2026.
ArXiv: 2603.15970.

This is the most directly applicable paper to the program's question. Key
findings:

  (a) >100x cost and latency reduction for AI.IF (semantic filter) using
      proxy models over embedding vectors. The proxy is trained on a small
      sample (LLM called on ~1-5% of rows), then applied to the full dataset.

  (b) Significant gains also for AI.RANK (semantic ranking).

  (c) Accuracy: proxy models preserve or slightly improve accuracy in most
      benchmark cases. Example results from the paper:
       - BBC News (5 labels): Proxy Macro F1 = 0.830 vs. LLM F1 = 0.823
         (proxy is 0.8% better)
       - IMDB Movie Reviews (2 labels): Proxy F1 = 0.940 vs. LLM = 0.950
         (proxy is 1% worse, i.e., <2% accuracy cost for 100x cost reduction)
      These are specific dataset results, not universal claims.

  (d) Proxy model options evaluated: linear regression, SVM, XGBoost.
      Embedding models as the feature representation.

  (e) Two architectures tested:
       - Online (OLAP, ad hoc queries): proxy trained during query execution
         on the fly. Demonstrated for BigQuery.
       - Offline (HTAP): proxy trained ahead of time and stored. Demonstrated
         for AlloyDB. Offline training enables lower latency.

  (f) Adaptive model selection: cascade of proxy models of varying cost/accuracy
      used to handle heterogeneous datasets.

The paper is peer-reviewed and accepted at SIGMOD '26, which is the premier
academic venue for database systems research. Benchmarks tested across 11
datasets including an Amazon reviews benchmark with 10M rows. This is strong
evidence for the technique's generality.

The paper does NOT demonstrate or evaluate proxy approximation running inside
Presto, Trino, or vanilla Spark SQL. The architectural demonstrations are
BigQuery (OLAP) and AlloyDB (HTAP). SQL-on-Hadoop applicability is this
document's inference, not the paper's claim.

Sources:
[9] Dai, Zhuang, Wan, Schuurmans, "UQE" (NeurIPS 2024) -- arXiv:2407.09522
[10] Patel et al., "Semantic Operators and Their Optimization" (VLDB 2025) --
     https://www.vldb.org/pvldb/vol18/p4171-patel.pdf
[11] Chung et al., "100x Cost & Latency Reduction: Performance Analysis of AI
     Query Approximation using Lightweight Proxy Models" (SIGMOD '26) --
     arXiv:2603.15970; Google Cloud blog:
     https://cloud.google.com/blog/products/data-analytics/more-than-100x-faster-and-cheaper-llm-powered-sql-queries-with-proxy-models


---

## 5. Active research direction: filtered vector search in lakehouse tables

A notable recent arXiv paper (2608.05441) titled "Filtered Vector Search in a
Disaggregated Lakehouse: Composing Table-Format Pruning with Per-File ANN"
proposes embedding IVF indexes inside Parquet file footers in Apache Iceberg
tables, and composing the lakehouse's existing file pruning (partition pruning,
zone maps) with per-file ANN:

  - On 11.5M x 768 table, warm IVF search is ~32x faster than brute force at
    recall@10 >= 0.90, when a selective predicate prunes 355 of 444 data files
    before ANN runs.
  - On 5M real IBM Granite embeddings: a filter arriving via join prunes 4/5
    region partitions, achieving ~94x speedup (14.7s to 157ms) at identical
    top-k.

This is directly relevant to Presto/Trino/Spark SQL users who work with Iceberg
tables. The key insight: when the filter predicate is selective (eliminates most
files via partition pruning), per-file ANN is effective. When the predicate is
not selective, brute-force wins.

The architecture is non-destructive (metadata-only Iceberg replace), so every
other engine still reads the table normally. This would allow Trino/Presto to
benefit from the index via predicate push-down without any engine changes --
though the ANN execution itself would need a custom plugin or connector.

The paper's limitations: it requires file-level locality on the filter column
(the filter must actually prune files, not just rows), and the ANN residual
predicate is only safe to push into search over a provably pure (partitioned)
column. This is an active research direction, not a production feature -- but
it is the most architecturally promising path toward native lakehouse vector
search in SQL-on-Hadoop without a dedicated vector database.

Status: preprint (arXiv), no peer review confirmation noted in the metadata.
Treat as active research, not established. [12]

Sources:
[12] arXiv:2608.05441, "Filtered Vector Search in a Disaggregated Lakehouse"
     https://arxiv.org/pdf/2608.05441v1


---

## 6. Databricks (commercial Spark): established production path for the lakehouse

Databricks Mosaic AI Vector Search (GA May 2024; renamed Databricks AI Search
in 2026) is the only SQL-on-Hadoop-adjacent production-ready ANN solution as
of this research:

  - HNSW algorithm for ANN, L2 distance metric (cosine-equivalent if normalized)
  - Delta Sync Index: automatically syncs from a source Delta table when it
    changes (continuous or triggered modes). Databricks manages embedding
    generation via Foundation Model APIs (pay-per-token).
  - Direct Vector Access Index: you push pre-computed vectors; useful for
    embeddings generated outside Databricks.
  - Hybrid search: vector similarity + BM25 keyword search, merged via RRF
    with rrf_param=60 (same technique as documented for pgvector/Redshift).
  - Unity Catalog governance: index inherits same access control as source table.
  - Metadata filtering: structured filter predicates applied before ANN search.
  - VECTOR_SEARCH() SQL function available, enabling joins with semantic search
    results in standard Spark SQL queries.
  - Storage-optimized endpoints: serve billions of vectors at higher latency
    (~hundreds of ms) for cost; standard endpoints: tens-of-ms latency in
    memory.

This is documented, GA, and independently reproducible (not just a vendor
claim). No independent ANN recall benchmark against competing systems was found
in this research pass specifically for Databricks Vector Search, beyond what
vendors publish. Treat vendor-published benchmark numbers with appropriate
skepticism. [4]

For proxy approximation specifically: the Databricks path would be:
  1. Embed rows via Foundation Model APIs or self-managed model (LM Studio
     would require a Databricks Model Serving endpoint pointing to a self-hosted
     model -- feasible but adds infrastructure).
  2. Train proxy model offline in a Databricks Notebook using sklearn or MLlib.
  3. Apply proxy classification via a PySpark UDF over the vector index results
     or via a SQL expression.
  4. The proxy model eliminates the need to call the expensive LLM on every row.

This is feasible with the program's locked stack (Python + SQL) if the
experiment runs on Databricks, but requires Databricks-specific infrastructure
that goes beyond "Python + SQL + Docker." Flag: Databricks is not free tier
and requires an active workspace.


---

## 7. What works: summary by capability

The following is based on confirmed documentation and research evidence, with
status labels: Established (confirmed in docs/papers), Active-experiment
(demonstrated in non-peer-reviewed contexts), Planned (roadmap items).

+------------------------------------+----------+--------+--------+----------+
| Capability                         | Athena   | Trino  | Spark  | Databricks|
+------------------------------------+----------+--------+--------+----------+
| Native vector type                 | No       | No     | No*    | Yes(Vec) |
| ANN index (native)                 | No       | No     | No     | Yes(HNSW)|
| Brute-force cosine similarity      | LSH only | No**   | 4.2+   | Yes      |
| In-SQL SVM/proxy classification    | No       | Yes*** | Yes*** | Yes      |
| In-SQL LLM inference               | No       | No     | No     | No(need  |
|                                    |          |        |        | ext UDF) |
| Embedding generation in-SQL        | No       | No     | UDF    | Model Svc|
| LSH approximate similarity         | Yes(LSH) | No     | MLlib  | Via LOTUS|
| JVector/ANN via extension          | No       | PvtPrev| No     | Mosaic   |
+------------------------------------+----------+--------+--------+----------+

Notes:
* Spark SQL stores ARRAY<FLOAT> columns; Spark 4.2 adds vector functions.
  No native VECTOR type, no ANN index.
** Trino can compute dot products via transform/zip functions on ARRAY columns;
   no native cosine similarity function as of this writing.
*** SVM classification in Trino's ML plugin takes MAP<BIGINT,DOUBLE> features;
    PySpark UDF can call sklearn or the proxy model directly.

The cells above represent the systems' own capabilities. The proxy
approximation pattern using external Python + stored embeddings works across
all of these via an application-layer pipeline (see Section 8).


---

## 8. What doesn't work: architectural gaps and constraints

### 8.1. Online (ad hoc) proxy model training does not fit SQL-on-Hadoop

The SIGMOD '26 paper distinguishes online training (proxy trained within a
single ad hoc query execution) from offline training (proxy pre-trained and
stored). Online training in BigQuery is feasible because BigQuery supports
TRANSFORM and ML.EVALUATE in SQL (BigQuery ML), allowing the entire sample-
label-train-apply pipeline in one statement.

Presto, Trino, and vanilla Spark SQL do not have equivalents to BigQuery ML.
The Trino ML plugin supports in-query SVM training, but it re-trains from
scratch on every query (no model persistence), making it expensive for large
labeled samples, and it doesn't support LLM-as-labeler in SQL. There is no
documented path to trigger an LLM inference call from inside a Trino/Presto/
Spark SQL query without an external UDF or Lambda (Athena-specific).

Consequence: proxy approximation in SQL-on-Hadoop requires a multi-step
pipeline with Python orchestration, not a single SQL statement.

### 8.2. No in-SQL LLM inference for the label-generation step

Generating LLM labels for the sample rows -- the critical input to proxy model
training -- cannot happen inside a Presto/Trino/Spark SQL query natively.
Options:
  - Athena: Lambda UDF can call an external LLM API, but Lambda UDFs add cold-
    start latency and are expensive per-invocation.
  - Trino: REST connector or HTTP functions can call external APIs, but this
    is non-standard and not designed for per-row LLM inference.
  - Spark: Python UDF or Arrow UDF can call LM Studio/OpenRouter; this is the
    cleanest path. The UDF overhead is manageable with Arrow UDFs in Spark 4.2.

In all cases the LLM-labeling step is an external call from the SQL engine,
not an in-SQL operation. This is not a fatal limitation but it means the
pipeline has a hard dependency on Python glue code and LLM API availability.

### 8.3. Full-table scan cost at scale

Brute-force similarity (Spark 4.2 NEAREST BY, or any embedding-column scan in
Athena/Trino) requires a full-table scan. For S3-backed systems (Athena, Trino
on Iceberg/Hive, Spark on Delta/Iceberg), this means reading all Parquet files
containing the embedding column. At scale:
  - Athena: $5/TB scanned; a 10M-row table with 1536-dim float embeddings
    (4 bytes * 1536 * 10M = ~61 GB compressed) costs ~$0.30 per query at
    list price. At high query frequency this is unsustainable.
  - Spark: cluster compute cost scales with data size; brute-force over 10M
    768-dim embeddings on a small cluster takes minutes, not milliseconds.

Proxy approximation mitigates this differently: the proxy classification step
(applying a linear model to stored embeddings) is cheaper than computing
cosine similarity to find nearest neighbors, because it's a dot product of
the stored embedding with a fixed weight vector -- essentially the same compute
as ANN ranking but applied as a filter. The total data scan cost is unchanged;
the CPU cost per row is approximately equal or lower.

If the goal is to avoid scanning the whole table, the only current options are:
  - Partition pruning on metadata columns (not semantic content)
  - External ANN index lookup (returns IDs), followed by `WHERE id IN (...)` --
    the pattern documented in t_4e7a5728 (Section 4)
  - The lakehouse per-file IVF approach from [12], if it becomes available

### 8.4. Embedding storage in SQL-on-Hadoop is unstructured

Athena, Presto, Trino, and Spark SQL all store embeddings as ARRAY<DOUBLE> or
ARRAY<FLOAT> columns in Parquet files on S3. There is no type system support
for semantic invariants (expected dimensionality, metric, normalization state)
-- these are tracked only by application convention, not enforced by the
database. This contrasts with pgvector (which enforces dimension at CREATE
TABLE time) and purpose-built vector databases.

Practical consequence: schema drift (embedding model change results in
dimension change or normalization change) is silent. Any experiment pipeline
must explicitly version its embedding model and ensure dimensional consistency.

### 8.5. Concurrency limitations

Athena has query concurrency limits (default 20 concurrent DDL queries, higher
for DML but still bounded). High-frequency semantic queries (e.g., a real-time
search application) cannot be served from Athena alone. Trino can be tuned for
higher concurrency but each full-table scan query competes with other queries
for cluster resources. Spark is batch-oriented; Spark Streaming or Structured
Streaming can handle moderate throughput but latency is measured in seconds,
not milliseconds.

None of these systems is viable for low-latency (<100ms p99) interactive
semantic search at any meaningful scale without an external ANN index.


---

## 9. Industry challenges specific to this system category

### Challenge 1: No standardized vector abstraction

The open-source SQL-on-Hadoop ecosystem lacks consensus on how to represent
embeddings. ARRAY<DOUBLE>, ARRAY<FLOAT>, JSON-encoded strings, and binary
columns are all used in practice. The Trino issue #29214 proposal aims to add
a VECTOR type, but it is unscheduled as of September 2026. Until there is a
standard type with enforced dimension and distance semantics, every team builds
its own convention, making it hard to share tooling and benchmarks.

### Challenge 2: Proxy model training does not fit the SQL execution model

SQL-on-Hadoop systems execute queries as DAGs of map/reduce or exchange-sort-
aggregate operations. Training a proxy model (sample -> LLM-label -> sklearn
fit) is a sequential, iterative computation that doesn't fit this model natively.
BigQuery ML sidesteps this via its own training runtime. Presto/Trino/Spark
cannot natively do the "call LLM on sample -> receive results -> train proxy"
within a single SQL statement.

This means the proxy approximation pattern always requires a Python orchestration
layer outside the SQL engine, which increases operational complexity (separate
process management, model versioning, re-training triggers) relative to systems
like BigQuery where training is a SQL primitive.

### Challenge 3: Cost of the initial embedding pass

Before any proxy approximation or similarity search can run, embeddings must be
generated for every row. At 10M rows with a 768-dim embedding model:
  - Local (LM Studio): embedding throughput depends on GPU; for a sentence-
    transformers all-MiniLM-L6-v2 class model, roughly 1,000-5,000 sentences/
    second on consumer GPU -- 2,000-10,000 seconds (33-167 minutes) for 10M rows.
  - OpenRouter: API rate limits and per-token cost. At 50 tokens/row and $0.0001
    per 1K tokens (rough estimate for a light embedding model), 10M rows costs
    ~$50 in embeddings alone. This is before any LLM inference for labels.

This upfront cost is the same whether you're using Athena, Trino, or Spark as
the query engine -- it's a property of the embedding step, not the query
engine. But it is a non-trivial operational cost that must be planned for.

### Challenge 4: Write-heavy analytical pipelines strain the proxy update model

If new rows arrive continuously (streaming Athena writes via Kinesis Firehose,
Spark Structured Streaming, etc.), maintaining fresh embeddings and an up-to-date
proxy model is operationally non-trivial:
  - New rows need embeddings generated.
  - If the proxy model was trained on an earlier distribution, concept drift
    can degrade classification accuracy over time.
  - Databricks's Delta Sync Index handles this with continuous sync, but adds
    infra cost; open-source alternatives have no equivalent.

The SIGMOD '26 paper discusses proxy model applicability bounds but does not
directly address streaming/incremental scenarios. This is an open problem.

### Challenge 5: Accuracy under distribution shift is not characterized

The SIGMOD '26 benchmarks demonstrate proxy accuracy on static datasets
(Amazon reviews, BBC News, IMDB). The open question for SQL-on-Hadoop deployments
is: how quickly does the proxy model's accuracy degrade as data distribution
shifts? For an Athena-backed data lake that receives new S3 data daily, the
proxy might be trained on last week's review distribution and applied to this
week's; if the distribution shifts materially, accuracy guarantees from the
paper no longer hold. This is an active research gap (noted in SIGMOD '26
Section 6) and a deployment challenge the existing literature does not resolve.


---

## 10. Concrete, testable experiment directions

All scoped to the program's locked stack: Python + SQL, LM Studio (local) /
OpenRouter (cloud), Docker for Postgres/pgvector, Spark (if data volume demands),
no Ollama, no raw provider SDKs.

### 10.1 Proxy approximation pipeline in Spark (PySpark): baseline experiment

Setup:
  - Take a medium-scale dataset (e.g., 50K-500K row text corpus) stored in
    Delta or Parquet format on local filesystem or S3.
  - Step 1 (embedding): PySpark Arrow UDF calls LM Studio embedding endpoint
    to embed each row's text column; store results as ARRAY<FLOAT> column.
  - Step 2 (sampling + labeling): PySpark samples 1-5% of rows; Python code
    calls LM Studio or OpenRouter LLM to classify each sampled row (binary or
    multi-class predicate -- e.g., "does this review describe a quality issue?").
  - Step 3 (proxy training): Python sklearn logistic regression or linear SVM
    trained on sampled embedding + labels. Model serialized.
  - Step 4 (proxy application): PySpark Arrow UDF applies serialized model to
    all rows; produces a proxy_label and proxy_confidence column.
  - Step 5 (comparison): hold-out evaluation comparing proxy labels to true
    LLM labels on the remaining 95-99% of rows. Compute F1, precision, recall.

Measure:
  - Proxy model accuracy (F1) vs. LLM accuracy on unlabeled rows.
  - Total LLM cost (tokens) for step 2 only, vs. naive LLM-on-all-rows.
  - Step 4 throughput (rows/second) for proxy application vs. step 2 LLM rate.
  - Feasibility: requires PySpark (available with the locked stack), LM Studio
    embedding + generation endpoint, Python sklearn. Docker not needed unless
    running Spark in a container; local PySpark install is sufficient for
    small-to-medium scale. Fully within the locked stack.

### 10.2 Spark 4.2 NEAREST BY vs. external pgvector: latency and recall comparison

Setup:
  - Same corpus as 10.1, embedded as above.
  - Store embeddings in two places: (a) Spark Delta table with ARRAY<FLOAT>
    column; (b) pgvector in Docker Postgres (HNSW index, same embeddings).
  - Run the same top-k semantic queries against both systems.

Measure:
  - Query latency (p50, p95) for k=10, k=50.
  - Recall@10 vs. exact brute-force (ground truth from pgvector exact scan).
  - For Spark: measure with both brute-force NEAREST BY (Spark 4.2) and
    MLlib BRP-LSH.
  - Infra ask: Docker Postgres (pgvector, per t_9fe0b568), local Spark 4.2,
    no additional services needed. Fully locked-stack compatible.
  - Expected result (hypothesis, not measured): pgvector HNSW will win on
    latency by 1-2 orders of magnitude for online queries; Spark brute-force
    is acceptable for batch/analytical use cases.

### 10.3 Trino ML plugin proxy: feasibility check with high-dim embeddings

Setup:
  - Small dataset (1K-10K rows) with pre-computed 384-dim embeddings (all-
    MiniLM-L6-v2 from LM Studio).
  - Convert embeddings from ARRAY<DOUBLE> to MAP<BIGINT, DOUBLE> using Trino
    SQL (sequence-based unnest).
  - Train Trino's learn_classifier on 100-500 labeled rows; apply classify()
    to the rest.

Measure:
  - Training latency for 100, 500 labeled samples.
  - Classification latency per row.
  - F1 accuracy vs. LLM baseline.
  - Qualitatively assess: is the MAP<BIGINT, DOUBLE> conversion viable at
    384 dims? At 768 dims? (Expected: increasingly slow and memory-intensive.)
  - Infra ask: Trino Docker container (standard), small S3 or Hive metastore.
    Feasible with Docker; Trino does not require additional managed services.
  - This is a lower-priority experiment because the expected result (slow,
    awkward at 768+ dims) is predictable from the design. Value is in measuring
    the actual overhead to provide a concrete recommendation.

### 10.4 Athena-specific: Lambda UDF proxy for per-row LLM classification

Setup (Athena-specific, requires AWS credentials):
  - Small Athena-backed dataset (Glue catalog, S3 Parquet, <1M rows).
  - A Lambda function wrapping the LM Studio endpoint or OpenRouter API.
  - Athena Lambda UDF: calls Lambda for LLM classification of each row's
    text column.
  - Measure: Lambda invocation cost, cold-start latency, throughput (rows/sec).
  - Compare with proxy approach: train proxy offline (sklearn, LM Studio
    embeddings), serialize, deploy as a second Lambda UDF that applies the
    proxy model -- no LLM call per row.

Measure:
  - Lambda UDF throughput: rows/second for LLM path vs. proxy path.
  - Cost per 1K row classifications (Lambda + LLM tokens vs. Lambda alone).
  - Infra ask: AWS account with Athena, Lambda, S3, Glue. Requires AWS costs
    (scan + Lambda invocation). Not zero-cost, but manageable for a small corpus.
  - This validates whether Lambda UDFs are a viable production path for proxy
    inference in Athena (the only in-query inference path available).

Note: Python UDFs in Athena are not supported; Lambda UDFs are the only path.
This is distinct from the Redshift Python UDF deprecation issue documented
in t_7f188f7b -- Athena's Lambda UDF is the standard mechanism.


---

## 11. Assessment: comparison matrix inputs

This section provides structured findings ready for the cross-system comparison
matrix.

System category: SQL-on-Hadoop (Athena/Presto/Trino/Spark SQL)

### Native semantic/vector capability
None in open-source. Databricks (commercial Spark) has Mosaic AI Vector Search
(HNSW, Delta Sync, Unity Catalog, GA May 2024).

### Proxy approximation: implementation path
Multi-step Python-orchestrated pipeline. Training outside the SQL engine
(Python sklearn/scipy), inference via PySpark Arrow UDF or Lambda UDF. Not
a single-SQL-statement operation; always requires Python glue code.

### Proxy approximation: accuracy
Following SIGMOD '26 results on similar embedding-based proxy approaches:
F1 within 1-2% of full LLM inference in most cases; 100x+ cost reduction.
These are results from BigQuery/AlloyDB contexts -- SQL-on-Hadoop-specific
validation is a gap.

### Proxy approximation: cost-effectiveness vs. vector DBs
For semantic classification (binary/multi-class filter/rank), proxy
approximation is more cost-effective than a vector DB because:
  - A vector DB finds nearest neighbors; proxy approximation avoids calling
    the expensive LLM on each row while keeping all data in the existing
    SQL-on-Hadoop system (no additional vector DB to operate or sync).
  - However, the embedding storage and full-scan cost is the same with or
    without proxy approximation.
If the goal is k-nearest-neighbor retrieval (not classification), a vector
DB dominates SQL-on-Hadoop systems at any scale above trivial.

### Performance at scale
  - Brute-force similarity: linear O(N) cost in all systems. Acceptable for
    batch workloads up to ~1M rows on a reasonable Spark cluster.
  - ANN performance: only Databricks Mosaic AI Vector Search provides
    sub-linear ANN at production scale in this category.
  - Proxy model application: approximately equal cost to brute-force
    similarity (single dot product per row), but can be applied as a pre-
    filter to reduce how many rows need further processing.

### Biggest gaps relative to Postgres/pgvector category
  1. No persistent ANN index in open-source (Spark 4.2 brute-force only).
  2. No in-SQL embedding generation or LLM inference (requires external UDF).
  3. No model persistence for in-SQL proxy classifiers (Trino re-trains per query).
  4. Full-table scan cost is higher for SQL-on-Hadoop due to S3 I/O overhead
     vs. Postgres's buffer cache and local I/O.
  5. Schema enforcement for embeddings is absent (no dimension/metric types).


---

## 12. My own hypothesis (not literature-backed -- flagging explicitly)

Given the locked stack (Python + SQL + LM Studio/OpenRouter, Docker, Spark
if scale demands), the highest-value experiment path for this category is:

  (a) Use Spark (PySpark) as the embedding and proxy-training compute layer.
      Spark's Arrow UDFs + LM Studio local embedding model are the cleanest
      path to generating embeddings at scale without cloud costs.

  (b) For proxy classification (semantic filter): offline proxy training in
      sklearn on a labeled sample, applied via Arrow UDF. This is the SIGMOD '26
      pattern ported to the locked stack and is the most direct test of whether
      the 100x cost reduction claim holds for a local embedding model + local
      LLM (LM Studio) labeler.

  (c) For k-nearest-neighbor retrieval: Spark 4.2 NEAREST BY is the right
      baseline for batch workloads; pgvector in Docker is the right baseline
      for latency comparison. The expectation is that pgvector will win on
      latency and Spark will win on throughput for bulk batch processing.

  (d) Trino/Athena proxy experiments are lower priority than Spark because
      Spark has better Python integration (Arrow UDFs) and Spark 4.2's native
      vector functions make the experiment more self-contained.

This is inference from the architecture, not a measured result.


---

## Summary table

| # | Topic | Status | Confidence |
|---|-------|--------|------------|
| Hard constraint | No native vector type or ANN in open-source Presto/Trino/Spark SQL | Established | High |
| 1 | Trino ML plugin (SVM) as limited proxy classifier | Established | High |
| 2 | Spark MLlib LSH (BRP: Euclidean, MinHash: Jaccard, not cosine) | Established | High |
| 3 | Spark 4.2 brute-force NEAREST BY vector SQL | Established (documented) | High |
| 4.1 | UQE proxy approximation theory (NeurIPS 2024) | Established research | High |
| 4.2 | LOTUS semantic operators with accuracy guarantees (VLDB 2025) | Established research | High |
| 4.3 | Google proxy models: 100x reduction, 11 benchmarks (SIGMOD '26) | Established research | High |
| 5 | Per-file IVF in Iceberg lakehouse (arXiv 2608.05441) | Active research (preprint) | Medium |
| 6 | Databricks Mosaic AI Vector Search / HNSW / Delta Sync (GA 2024) | Established (commercial) | High |
| Gap A | Online proxy training (sample->LLM->train->apply in one SQL query) not feasible | Established gap | High |
| Gap B | In-SQL LLM inference not available natively | Established gap | High |
| Gap C | Full-table scan cost makes high-frequency semantic queries expensive | Established gap | High |
| Gap D | No standard vector type or dimension enforcement | Established gap | High |
| 10.1 | Proxy pipeline in PySpark (Arrow UDF + sklearn) | Experiment candidate | -- |
| 10.2 | Spark 4.2 NEAREST BY vs. pgvector latency/recall | Experiment candidate | -- |
| 10.3 | Trino ML plugin with 384-dim embeddings | Low-priority experiment | -- |
| 10.4 | Athena Lambda UDF proxy vs. LLM baseline | Experiment candidate (requires AWS) | -- |


## Relationship to prior research notes

t_4e7a5728 (Athena): covers Athena's LSH workaround, NL-to-SQL path, and
external vector DB + Athena hybrid pattern. This document builds on that:
the Lambda UDF proxy experiment (10.4) is the proxy-approximation-specific
extension of t_4e7a5728's §3 (LSH workaround). The two are complementary.

t_7f188f7b (Redshift): covers K-Means clustering in Redshift as an approximate
similarity path. The Spark MLlib BRP-LSH (Section 2 here) is Spark's equivalent
of that K-Means IVF pattern -- both are SQL-engine-internal approximations
without a true ANN index.

t_9fe0b568 (Postgres/pgvector): the pgvector experiments there are the natural
comparison baseline for Experiment 10.2. The hybrid pgvector + Athena pattern
from t_4e7a5728 §8.3 extends to hybrid pgvector + Spark SQL.

t_66c2feb4 (Azure Synapse), t_52851042 (Microsoft Fabric), t_6f5097bc (MySQL):
the proxy approximation framing from the SIGMOD '26 paper (Section 4.3 here)
applies to those systems too, with the same online-training limitation: none
of them support in-SQL LLM labeling natively.
