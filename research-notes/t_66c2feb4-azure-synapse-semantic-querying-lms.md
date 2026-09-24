# Semantic Querying via Language Models in Azure Synapse Analytics

Task: t_66c2feb4 — Research semantic querying capabilities using language models
within Azure Synapse Analytics (dedicated pool and serverless pool).

Scope: "Semantic querying" means retrieving/ranking rows by meaning/intent
using LM-produced vector representations, not exact keyword matching — plus
the adjacent question of generating and storing those embeddings within or
alongside each pool type. Findings are grouped established / active-research /
hypothesis per the program's workflow. All LM/embedding provider policy for
experiments: LM Studio (local) or OpenRouter (cloud) only.

---

## CRITICAL FRAMING NOTE: Azure Synapse vs. Azure SQL vs. Microsoft Fabric

This is the most important navigation point for anyone building from these findings:

Microsoft has published VECTOR data type support, VECTOR_DISTANCE, VECTOR_SEARCH,
and DiskANN vector indexing for several SQL products. Those products are:

  - Azure SQL Database (GA as of 2025)
  - Azure SQL Managed Instance (public preview, Always-up-to-date policy required)
  - SQL Server 2025 (preview)
  - SQL database in Microsoft Fabric (GA / preview depending on feature)

Azure Synapse Analytics dedicated pool and serverless pool are NOT on that list.
The dedicated pool's supported data type documentation (last updated May 2026 per
docs.azure.cn mirror) lists the same unsupported-data-type workarounds it has
always had — geometry→varbinary, xml→varchar, etc. — and does not list VECTOR
as a supported type. No Microsoft documentation or announcement was found
confirming that VECTOR type or VECTOR_SEARCH T-SQL functions work in a Synapse
dedicated or serverless pool endpoint.

Separately: Microsoft has been progressively steering customers toward Fabric Data
Warehouse as the successor to dedicated SQL pools. The Fabric blog post from 2025
says explicitly: "Synapse continues to be supported. We will fix bugs, patch
security vulnerabilities, and ensure stability for existing workloads. But the
future of analytics is evolving rapidly, and Fabric is now the best option."
Fabric Data Warehouse *does* have the VECTOR type and is effectively the migration
path where native vector features land.

Sources for this framing:
[A] Microsoft Learn, "Table data types in Synapse SQL" —
    https://learn.microsoft.com/en-us/azure/synapse-analytics/sql/develop-tables-data-types
[B] Microsoft Learn, "Vector Data Type - SQL Server" (covers Azure SQL DB, MI, Fabric,
    SQL Server 2025; Synapse dedicated pool not listed) —
    https://learn.microsoft.com/en-us/sql/t-sql/data-types/vector-data-type?view=sql-server-ver17
[C] Azure SQL Dev Corner, "Announcing General Availability of Native Vector Type &
    Functions in Azure SQL" —
    https://devblogs.microsoft.com/azure-sql/announcing-general-availability-of-native-vector-type-functions-in-azure-sql/
[D] Microsoft Fabric Blog, "Two years on: how Fabric redefines the modernisation path
    for Synapse users" —
    https://blog.fabric.microsoft.com/en-us/blog/two-years-on-how-fabric-redefines-the-modernization-path-for-synapse-users/

---

## 1. Dedicated SQL Pool — What Exists and What Does Not

### 1a. What does NOT exist (established gap — document-grounded)

The VECTOR data type, VECTOR_DISTANCE function, VECTOR_SEARCH function, and
CREATE VECTOR INDEX command are not available in Azure Synapse dedicated SQL pool.
These features are confirmed absent from the dedicated pool T-SQL surface area in
every Microsoft data-type documentation page reviewed. There are no known
third-party extensions or stored-procedure workarounds that replicate them inside
the pool engine itself. The feature gap is not a temporary preview limitation — it
reflects that Microsoft has invested this feature set in Azure SQL Database and
Fabric, not in Synapse dedicated pool.

Practical consequence: any experiment that requires native vector similarity search
inside a Synapse dedicated pool T-SQL query cannot be implemented as-is. The pool
is a T-SQL MPP data warehouse; it does not run Postgres extensions, pgvector, or
any equivalent.

### 1b. Workaround A: Embedding stored as NVARCHAR(MAX) (JSON) with hand-rolled
    cosine similarity — Established pattern (but very slow)

Before native VECTOR types existed in any Microsoft SQL product, the established
pattern was to store embeddings as a JSON array string in NVARCHAR(MAX) and compute
cosine similarity by shredding the JSON with OPENJSON and doing the math in T-SQL.

A concrete example of this pattern (from Azure SQL Dev Corner, 2023, which predates
native vector support and applies equally to Synapse dedicated pool since neither
had a native type then):

  SELECT TOP 10
      doc_id,
      SUM(a.value * b.value) /
        (SQRT(SUM(a.value * a.value)) * SQRT(SUM(b.value * b.value)))
      AS cosine_similarity
  FROM   embeddings_table
  CROSS  APPLY OPENJSON(embedding_col) WITH (value FLOAT '$') AS a
  CROSS  APPLY OPENJSON(@query_embedding_json) WITH (value FLOAT '$') AS b
  WHERE  a.key = b.key
  GROUP BY doc_id
  ORDER BY cosine_similarity DESC;

This is a full table scan (no index can be built on a NVARCHAR column for ANN).
For any non-trivial corpus this is impractically slow at query time. The pattern
is documented but the SQLServerCentral post (2025) explicitly says: "The old way...
Don't actually use this."

Sources:
[1] Azure SQL Dev Corner, "Vector Similarity Search with Azure SQL database and
    OpenAI" (2023, pre-GA baseline) —
    https://devblogs.microsoft.com/azure-sql/vector-similarity-search-with-azure-sql-database-and-openai/
[2] SQLServerCentral, "Vector Search in SQL Server 2025: Storing Embeddings,
    Querying Them, and What to Watch Out For" —
    https://www.sqlservercentral.com/articles/vector-search-in-sql-server-2025-storing-embeddings-querying-them-and-what-to-watch-out-for

### 1c. Workaround B: Store embeddings externally, compute similarity externally,
    join results back — Established pattern (operationally sound but architectural)

Because the dedicated pool excels at massive parallelism and columnar storage for
structured data, the practical pattern used in production architectures is:

  1. Run batch embedding generation outside the pool (Python script calling
     LM Studio local model or OpenRouter API, or SynapseML in a Spark pool —
     see §2 below).
  2. Store the embeddings in an external vector store (Azure AI Search with vector
     search enabled, Qdrant, pgvector in a separate Postgres, or Fabric Data
     Warehouse if migrating) as separate infrastructure from the Synapse pool.
  3. At query time: send the user query to the embedding model, search the vector
     store for top-K matching IDs, then issue a filtered T-SQL query to the
     dedicated pool using the returned IDs: SELECT * FROM big_fact_table WHERE
     id IN (<top_K_ids>). This is the "fan-out then filter" pattern.

This is not a native Synapse capability — it's architectural separation. The Synapse
pool is doing what it's good at (structured retrieval on a filtered keyset, benefit
from MPP distribution), and the vector similarity step is delegated to an engine
that supports it.

The bconcepts.pt architecture writeup (a practitioner article, not a peer-reviewed
paper — treat as one team's operational report) describes exactly this pattern for
a Fabric-based pipeline: "ingestion pipelines (Synapse/Power Query) → normalization
and cleaning → call to embedding service (Azure OpenAI/internal service) in batch
→ store vectors and metadata in OneLake/Delta → index vectors in Azure Cognitive
Search or a dedicated vector store → expose results via Synapse SQL or APIs." [3]

This is an active production pattern, not a research direction. It's architecturally
sound but it introduces a dependency on a second system.

Sources:
[3] bconcepts.pt, "Embeddings and semantic search in Microsoft Fabric for BI" —
    https://bconcepts.pt/en/insights/embeddings-e-pesquisa-semantica-no-microsoft-fabric-para-bi
    (practitioner article, not peer-reviewed)

### 1d. Workaround C: Per-row columnstore table for embeddings (legacy pattern)

An even older pattern (2023 Azure SQL Dev Corner post) stores one row per vector
dimension, using COLUMNSTORE indexes for fast aggregation on the float column:

  CREATE TABLE embedding_values (
      doc_id      INT NOT NULL,
      dim_id      INT NOT NULL,
      dim_value   FLOAT NOT NULL
  );
  CREATE CLUSTERED COLUMNSTORE INDEX ON embedding_values;

Cosine similarity is computed as a GROUP BY aggregation across all rows for a
given doc_id vs. the query vector's rows. For 1536 dimensions per document and
a million documents, this is 1.5 billion rows. This is more structured-SQL-friendly
than OPENJSON shredding, and columnstore compression makes it viable for warm-query
patterns, but it is still a full scan unless filtered heavily. The dedicated pool's
MPP architecture distributes the scan, which is the only thing that makes this
remotely practical at scale — but it still has no ANN capability.

This pattern is confirmed as the pre-native-vector approach for Azure SQL; it
applies equally to Synapse dedicated pool. No benchmark comparing this approach's
recall/latency against an actual ANN index on real embedding distributions was found.
This is an architectural stopgap, not a recommended pattern for new development.

Source: [1] (same as 1b above)

---

## 2. Spark Pool (Apache Spark via Azure Synapse) — Established Technique

### 2a. SynapseML + OpenAIEmbedding: batch embedding generation at scale

Azure Synapse Analytics includes native Apache Spark pool support. Synapse's open-
source ML library (SynapseML, formerly MMLSpark) provides a Spark ML–compatible
transformer called OpenAIEmbedding that calls an Azure OpenAI deployment to embed
a text column across a Spark DataFrame, distributing the API calls across Spark
workers with built-in throttle handling and exponential backoff.

This is established, GA capability per the SynapseML docs (version 1.1.3 is the
latest documented; the library is on GitHub at microsoft/SynapseML and supported
as part of Azure Synapse Analytics enterprise support).

  from synapse.ml.services.openai import OpenAIEmbedding

  embedding = (
      OpenAIEmbedding()
      .setSubscriptionKey(key)
      .setDeploymentName("text-embedding-3-large")
      .setTextCol("content")
      .setOutputCol("embedding")
  )
  df_with_embeddings = embedding.transform(df)

The embedding column produced is a Spark DenseVector (or array<float>) that can
be saved to Delta Lake on ADLS Gen2 (the Synapse data lake layer).

Important constraint for this program: SynapseML's OpenAIEmbedding calls Azure
OpenAI endpoints only — it does not support arbitrary OpenAI-compatible endpoints
(e.g., LM Studio or OpenRouter). The Spark pool is the compute layer; you can use
Python's requests library in a Spark UDF to call LM Studio or OpenRouter instead
of SynapseML's abstraction, but you lose the built-in batching/throttle logic.

Sources:
[4] SynapseML Docs, "Quickstart - OpenAI Embedding" (version 1.1.3) —
    https://microsoft.github.io/SynapseML/docs/Explore%20Algorithms/OpenAI/Quickstart%20-%20OpenAI%20Embedding
[5] Azure Synapse Analytics Docs, "SynapseML and its use in Azure Synapse Analytics" —
    https://docs.azure.cn/en-us/synapse-analytics/machine-learning/synapse-machine-learning-library

### 2b. SynapseML KNN estimator: in-Spark ANN indexing for retrieval

SynapseML also provides a KNN (k-nearest neighbors) estimator that builds a fast
cosine-similarity retrieval index *inside Spark*. This is a batch-retrieval tool:
you fit() the index on your embeddings DataFrame, then transform() a query DataFrame
to get top-K matches.

  from synapse.ml.nn import *

  knn = (
      KNN()
      .setFeaturesCol("embedding")
      .setValuesCol("id")
      .setOutputCol("output")
      .setK(10)
  )
  knn_index = knn.fit(df_with_embeddings)
  results = knn_index.transform(query_df)

This is a Spark-side index, not a persistent SQL-queryable index. It is appropriate
for batch analytics jobs (e.g., "find top-10 similar items for each item in this
batch") but is not suitable for real-time query serving from a SQL endpoint.
Documentation does not specify the underlying algorithm (ball tree, HNSW, brute
force) in what was accessible — treat performance claims about this component
skeptically without independent verification of the underlying implementation.

Source: [4] (same as above)

---

## 3. Serverless SQL Pool — What Exists and What Does Not

### 3a. What does NOT exist (established gap — document-grounded)

The serverless SQL pool is a stateless, pay-per-query engine over Azure Data Lake
Storage (ADLS). It does NOT:
- Have local table storage (external tables pointing to ADLS only; no INSERT, no
  CREATE TABLE for persistent data)
- Support columnstore indexes
- Support result set caching
- Support materialized views
- Support table distribution, triggers, or table variables

Critical from the T-SQL feature comparison table in Microsoft docs:
"Serverless SQL pool can query only external tables that reference data stored in
Azure Data Lake storage or Dataverse. In-database tables are not supported." [6]

Supported types in serverless pool: all T-SQL types except cursor, hierarchyid,
ntext, text, image, rowversion, Spatial Types, sql_variant, xml, and Table type.
VECTOR is not in either the supported or excluded list — confirming it is not
available in serverless pool (as expected, given it's not even in dedicated pool).

Source:
[6] Microsoft Learn, "T-SQL feature in Synapse SQL pool" —
    https://learn.microsoft.com/en-us/Azure/synapse-analytics/sql/overview-features

### 3b. What serverless pool CAN do for a semantic query pipeline (established)

The serverless pool can read Delta Lake, Parquet, and JSON files from ADLS via
OPENROWSET or external tables. This means:

Pattern 1 — Read pre-computed embeddings from ADLS and do JSON-shredded cosine
similarity in T-SQL:
  If embeddings are stored as JSON arrays in Parquet on ADLS (written by Spark),
  a serverless pool query can open the file, shred the JSON with OPENJSON, and
  compute cosine similarity. This is the same "OPENJSON hand-rolled cosine" from
  §1b — equally slow, no ANN, full scan — but applied to lake files rather than
  in-database tables. This is viable as an ad-hoc exploration tool for small
  corpora, not a production query pattern.

Pattern 2 — Serve structured metadata joined against top-K IDs from an external
vector search (the "fan-out then filter" pattern for serverless):
  Same architecture as §1c but using the serverless endpoint: external system
  returns top-K IDs → serverless pool queries the relevant Parquet partition using
  OPENROWSET with a WHERE clause on those IDs. The serverless pool is doing what
  it does well: filtered, parallelized reads from a data lake without provisioning
  compute.

Pattern 3 — Read Delta Lake embeddings written by Spark, expose them as a view,
and consume via BI/reporting tools:
  Serverless pool can query Delta Lake format directly via OPENROWSET FORMAT='delta'.
  This allows a Power BI or SQL tool to query embeddings/similarity scores that were
  pre-computed by the Spark pipeline (§2) without needing to copy data into a
  dedicated pool. This is a reporting/read pattern, not an interactive semantic
  search pattern.

Sources:
[6] (above)
[7] Microsoft Learn, "Query Delta Lake v1 format using serverless SQL pool" —
    https://learn.microsoft.com/en-us/azure/synapse-analytics/sql/query-delta-lake-format

---

## 4. Active Research Direction: Microsoft Fabric Data Warehouse as the Vector-Capable Successor

Microsoft Fabric's Data Warehouse (not Synapse dedicated pool) now has the
VECTOR data type (GA), VECTOR_DISTANCE (GA), and VECTOR_SEARCH with DiskANN
approximate vector indexing (in preview/rolling deployment as of 2025). From
the Microsoft Learn page for VECTOR_SEARCH:

  "Applies to: SQL Server 2025 (17.x), Azure SQL Database, SQL database in
  Microsoft Fabric"

  -- Step 3: Create a vector index
  CREATE VECTOR INDEX vec_idx ON Articles(embedding)
  WITH (METRIC = 'cosine', TYPE = 'diskann');

  -- Step 4: ANN search
  DECLARE @qv VECTOR(5) = '[0.3, 0.3, 0.3, 0.3, 0.3]';
  SELECT TOP(3) WITH APPROXIMATE t.id, t.title, s.distance
  FROM VECTOR_SEARCH(
      TABLE = Articles AS t,
      COLUMN = embedding,
      SIMILAR_TO = @qv,
      METRIC = 'cosine'
  ) AS s
  ORDER BY s.distance;

The DiskANN index is graph-based (similar in motivation to HNSW, but disk-resident
for corpora that exceed memory), enabling ANN search. Key constraints noted in
the documentation:
- Max 1998 dimensions (float32); float16 preview allows up to 3996 dimensions
- No B-tree, columnstore, or CHECK/UNIQUE constraints on vector columns
- ORDER BY must use only the distance column from VECTOR_SEARCH
- Earlier-version indexes used a deprecated TOP_N parameter; new indexes use
  SELECT TOP (N) WITH APPROXIMATE syntax
- Post-filtering: on older index versions, predicates apply after the top-N
  vector search; newer index versions support iterative filtering during search

This is the "active research direction" designation because: (a) it is a rollout
in progress and availability varies by region, (b) the newer DiskANN index syntax
is still marked as preview in some environments, (c) there is no peer-reviewed
independent benchmark of Fabric DW vector search performance published yet — only
Microsoft's own documentation and limited practitioner reports.

If the program is considering whether to experiment against a Synapse endpoint or
Fabric endpoint, this is where vector capability actually lives as a SQL-native
feature.

Sources:
[8] Microsoft Learn, "VECTOR_SEARCH (Transact-SQL)" —
    https://learn.microsoft.com/en-us/sql/t-sql/functions/vector-search-transact-sql?view=sql-server-ver17
[9] Microsoft Learn, "Overview of vector search and vector indexes in the SQL
    Database Engine" —
    https://learn.microsoft.com/en-us/sql/relational-databases/vectors/vectors-sql-server?view=sql-server-ver17
[C] (above, GA announcement for Azure SQL)

---

## 5. Active Research Direction: AI_GENERATE_EMBEDDINGS — In-Database Embedding
   Generation (Azure SQL / Fabric only, not Synapse)

SQL Server 2025 and Azure SQL preview a new family of T-SQL AI functions, including
AI_GENERATE_EMBEDDINGS(), which allows calling a configured embedding model
directly from a T-SQL query:

  DECLARE @qv VECTOR(1536) =
      AI_GENERATE_EMBEDDINGS(N'Pink Floyd music style' USE MODEL Ada2Embeddings);

  SELECT t.id, s.distance, t.title
  FROM VECTOR_SEARCH(
      TABLE = [dbo].[wikipedia_articles_embeddings] AS t,
      COLUMN = [content_vector],
      SIMILAR_TO = @qv,
      METRIC = 'cosine',
      TOP_N = 10
  ) AS s
  ORDER BY s.distance;

This pattern — generating embeddings in-flight inside a SQL query using a deployed
model — is analogous to the pgai pattern described in the PostgreSQL research notes
for this program, but within the Azure SQL / Fabric surface area. It is currently
in preview for SQL Server 2025 and announced as "coming soon to Azure SQL" per the
GA announcement [C]. It is not available in Synapse dedicated or serverless pool.

This is classified as "active research direction" because: it is in preview with
no confirmed Synapse pool support; in-database LLM calls via a configured model
endpoint introduce latency and cost considerations that have not been independently
benchmarked for high-throughput scenarios; and there is no peer-reviewed evaluation
of in-database embedding generation quality or failure modes (rate limits, quota
exhaustion during large-batch DDL operations, etc.).

Sources: [8], [9], [C] (above)

---

## 6. My Own Hypotheses (flagging explicitly — not literature-backed)

6a. The dedicated pool's MPP architecture (60 distributions, massively parallel
    aggregation) might make the "one row per dimension" columnstore pattern (§1d)
    faster than the equivalent on a single-node SQL Server for large corpora —
    but I have not found any benchmark of this, and I strongly suspect that even
    with MPP, the full-scan cosine similarity cost at 1M documents × 1536 dimensions
    (= 1.5B rows) would be prohibitive for interactive query latency. This is an
    inference, not a cited result.

6b. For any new work on this program that targets Azure infrastructure, the most
    pragmatic path for native vector search is Fabric Data Warehouse (which has the
    VECTOR type and DiskANN index) rather than attempting a workaround in Synapse
    dedicated pool. However, this is a product-direction recommendation that depends
    on the program's existing Azure footprint, migration risk tolerance, and license/
    capacity commitments. The research does not determine those — it only notes that
    Synapse dedicated pool is a dead end for native vector features and Fabric is
    where Microsoft has placed that investment.

---

## 7. Summary Table

| #  | Topic                                              | Pool          | Status                                   | Usable for ANN? |
|----|-----------------------------------------------------|---------------|------------------------------------------|-----------------|
| 1a | Native VECTOR type / VECTOR_SEARCH                 | Dedicated     | Not available — confirmed gap             | No              |
| 1b | NVARCHAR(MAX) JSON + hand-rolled cosine similarity  | Dedicated     | Established workaround (very slow)        | No              |
| 1c | External vector store + ID-filter join back        | Dedicated     | Established pattern (architectural)      | Yes (external)  |
| 1d | One-row-per-dimension columnstore table            | Dedicated     | Established legacy pattern (full scan)   | No              |
| 2a | SynapseML OpenAIEmbedding (Spark pool)             | Spark         | Established (GA, enterprise support)     | N/A (batch gen) |
| 2b | SynapseML KNN estimator (Spark pool)               | Spark         | Established (batch retrieval only)       | Yes (in-Spark)  |
| 3a | Native VECTOR type / VECTOR_SEARCH                 | Serverless    | Not available — confirmed gap             | No              |
| 3b | OPENROWSET + JSON cosine / ID-filter join          | Serverless    | Established workaround / query pattern   | No (full scan)  |
| 4  | Fabric DW VECTOR type + DiskANN vector index       | Fabric (not Synapse) | Active research direction (preview/GA rollout) | Yes    |
| 5  | AI_GENERATE_EMBEDDINGS() in T-SQL                  | Azure SQL / Fabric (not Synapse) | Active research direction (preview) | Yes (in-DB) |
| 6a | Dedicated pool MPP makes columnstore cosine fast   | Dedicated     | My hypothesis — unverified               | No              |
| 6b | Fabric is the right migration path for vector work | All           | My recommendation — not a cited result   | —               |

---

## 8. Testable Experiment Candidates for the Program's Roles

Stack constraint reminder: SQL + Python glue; LM Studio local or OpenRouter cloud
embeddings only; no Ollama, no raw vendor SDKs. Spark is permitted if data volume
demands it.

### 8.1 (Feasible — highest value) Dedicated pool: external vector store + ID-filter
    join latency measurement

What to measure:
  - Round-trip latency for a semantic query: embed query → ANN search in external
    vector store (Azure AI Search or Qdrant in Docker) → retrieve top-K IDs →
    issue parameterised T-SQL to dedicated pool for full-row retrieval.
  - Compare dedicated pool T-SQL latency for the final join/filter step at K=10,
    K=100, K=1000 (to understand how expensive the final SQL fetch is at different
    candidate set sizes).
  - Compare against a baseline where the full-row retrieval is from external
    storage (ADLS Parquet via serverless pool) rather than dedicated pool.

Setup required: small dedicated SQL pool (DW100C is sufficient for testing), a
running external vector store (Qdrant runs in Docker; Azure AI Search needs an Azure
subscription), pre-embedded corpus written to both stores.

Stack feasibility: Python calls the embedding provider (LM Studio or OpenRouter),
then Qdrant or AI Search API, then pyodbc/sqlalchemy to the dedicated pool. All
SQL + Python glue. Terraform/Docker for Qdrant and provisioning.

### 8.2 (Feasible — Spark pool) Batch embedding generation via Python UDF calling
    LM Studio / OpenRouter, saving to Delta Lake

What to measure:
  - Throughput (embeddings/second) for batch embedding via a Spark UDF calling
    LM Studio (local model) vs. OpenRouter (cloud model) — since SynapseML's
    OpenAIEmbedding only targets Azure OpenAI, a Python UDF is required for the
    program's provider constraint.
  - Storage cost of saving embeddings as float arrays in Delta Lake on ADLS.
  - Whether a Spark-computed cosine similarity join (brute force in Spark, no
    SynapseML KNN) is fast enough for ad-hoc exploration on a test corpus.

Setup required: Azure Synapse Spark pool (small — 4-8 vCores), ADLS Gen2 storage.
Python UDF in PySpark calling the embedding API. No additional extensions.

Stack feasibility: this is Python + Spark (allowed per the stack if data volume
demands it). The Spark pool needs to be provisioned (Terraform) but the code is
plain Python/PySpark.

### 8.3 (Requires Fabric subscription, not Synapse — flag before scheduling)
    Fabric DW DiskANN vector index recall/latency measurement

What to measure:
  - Replicate the methodology from the PostgreSQL HNSW experiments (prior research
    notes t_9fe0b568 §9.1): build a vector index on a test corpus in Fabric DW,
    measure ANN recall@K vs. brute-force exact search baseline, measure p50/p99
    query latency at varying K, compare against sequential VECTOR_DISTANCE scan.
  - This directly parallels the Postgres pgvector experiments and gives a
    cross-platform comparison for the program.

Setup required: Microsoft Fabric capacity (not a standard Azure subscription item;
requires Fabric license/F-SKU). This is a non-trivial infra ask relative to the
experiments that can run against Synapse. Flagging per SOUL.md working principle #7:
DevOps should scope whether a Fabric trial capacity is available before Data
Scientist/Data Engineer build against it.

Stack feasibility: once Fabric capacity is available, experiments run via T-SQL
from Python (pyodbc). No extensions, no Docker. But the Fabric provisioning
requirement is the binding constraint.

---

## 9. Decision for Locked Choices (documenting explicitly)

Decision 1 — Synapse dedicated pool is NOT a viable native vector search platform.
  Rationale: confirmed document-backed gap; no VECTOR type, no ANN index, no
  VECTOR_SEARCH function. Any semantic query capability here requires architectural
  separation (external vector store + ID-filter join back).

Decision 2 — Serverless pool has no persistent storage and cannot build ANN indexes.
  Rationale: serverless pool is a stateless query layer over ADLS; it can read
  pre-computed embeddings from Delta Lake/Parquet and do OPENROWSET-based querying,
  but it is structurally incapable of holding or indexing vectors itself.

Decision 3 — Spark pool is the right embedding-generation layer within the Synapse
  workspace for batch workloads.
  Rationale: SynapseML provides proven, distributed embedding generation with
  retry/throttle logic. For the program's LM provider constraint, a Python UDF
  replaces SynapseML's embedding call while keeping the Spark distribution benefit.

Decision 4 — Fabric Data Warehouse, not Synapse, is where Microsoft has put native
  vector capabilities. Framing any experiment as "Synapse" when the actual target
  is a Fabric DW endpoint would conflate distinct products with different T-SQL
  surface areas. If the program has or can get a Fabric capacity, experiment 8.3
  is the right test; if not, experiment 8.1 is the fallback for Synapse.
