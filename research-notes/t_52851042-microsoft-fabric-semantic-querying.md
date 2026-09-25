# Semantic Querying in Microsoft Fabric via Language Models

Task: t_52851042 — Research semantic querying capabilities using language models
within Microsoft Fabric.

Scope: "semantic querying" means retrieving or ranking data by meaning/intent
using LM-produced vector representations, plus using LMs inside the query path
itself (NL→SQL, in-database embedding generation). Findings are grouped
established / active-research / open-question per the program's workflow.

Stack constraint note: the program uses LM Studio (local) or OpenRouter (cloud)
as LM/embedding providers — not Azure OpenAI directly. Where a Fabric feature
requires Azure OpenAI specifically, that constraint is flagged explicitly.


## Architecture map: four distinct paths in Fabric

Microsoft Fabric is a platform that bundles several engines under one umbrella:
Eventhouse (KQL / Kusto), Lakehouse + Data Warehouse (Delta Lake / T-SQL via
Spark and SQL analytics endpoint), Cosmos DB in Fabric (NoSQL document store),
and Data Agent (conversational NL2SQL layer on top of any SQL/KQL source).
Each engine has its own semantic query story, and they do not converge into a
single uniform API.


---

## Path 1: Eventhouse as a Vector Store (KQL / Real-Time Intelligence)

### 1a. Established: Vector16 encoding + cosine similarity in KQL

Eventhouse (backed by the Kusto/ADX engine) is Microsoft's primary documented
path for storing and searching embeddings inside Fabric. The core mechanism:

- Dynamic columns hold vector arrays. Declaring them with the Vector16 policy
  stores each coefficient in BFloat16 (16-bit) instead of the default float64,
  cutting storage 4x and materially accelerating series_cosine_similarity() and
  series_dot_product() because less data moves from storage to CPU.
- series_cosine_similarity() is a native KQL function that scores each row in a
  full table scan against a query vector.
- The query pattern in KQL looks like:
    let queryVec = ...; 
    MyTable
    | extend similarity = series_cosine_similarity(queryVec, embedding_col)
    | top 10 by similarity desc

Source: Microsoft Fabric docs "Vector Database" and "Tutorial: Use an Eventhouse
as a vector database"
  https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database
  https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database-eventhouse

### 1b. Established: Parallelized brute-force scan — NOT an ANN index

Important distinction from pgvector or Cosmos DB DiskANN: Eventhouse does NOT
provide an HNSW or IVF approximate nearest-neighbor graph index. Its performance
model is a parallelized exhaustive scan distributed across shard extents on all
cluster nodes. Scaling levers:

- Set ShardEngineMaxRowCount on the table's sharding policy to limit rows per
  shard, so data spreads across all CPUs on all nodes.
- Set RowCountUpperBoundForMerge on the merge policy to prevent the engine from
  collapsing shards after ingestion (which would undo the distribution).
- Example from the official docs for a 1M-vector table on a 20-node cluster with
  16 CPUs each: ShardEngineMaxRowCount = 1,000,000 / (20 * 16) = 3,125.

Practical implication: at moderate scale (tens of thousands to a few million
vectors), this distributed scan approach can return results in seconds according
to the Microsoft blog ("calculates similarity score for thousands of vectors in
the table within seconds"). At very large scales where an ANN index would
dominate, there is no published independent benchmark comparing Eventhouse to
pgvector HNSW or Pinecone — that comparison is an open question.

Source: Microsoft Fabric docs vector-database.md (shard policy section), and
Microsoft blog "Empowering Real-Time Searches: Vector Similarity Search with
Eventhouse"
  https://blog.fabric.microsoft.com/en-us/blog/empowering-real-time-searches-vector-similarity-search-with-eventhouse/

### 1c. Established: ai_embeddings plugin (Azure OpenAI, production path)

The ai_embeddings KQL plugin calls an Azure OpenAI embedding endpoint inline
inside a KQL query. The query embedding is generated and used for similarity
search without leaving the KQL query:

    let queryVec = toscalar(evaluate ai_embeddings(
        "famous female scientists",
        "https://<deployment>.openai.azure.com/openai/deployments/text-embedding-3-small/embeddings?api-version=2024-06-01;impersonate"
    ));
    MyTable
    | extend similarity = series_cosine_similarity(queryVec, embedding_col)
    | top 5 by similarity desc

Requires: Azure OpenAI resource with a deployed embedding model; callout policy
configured on the Eventhouse; managed identity or impersonation setup.

Stack constraint: the ai_embeddings plugin URL format is Azure OpenAI-specific.
It does not accept an OpenAI-compatible endpoint (LM Studio, OpenRouter). If the
program wants to avoid Azure OpenAI, embeddings must be generated externally
(Python notebook, external service) and passed into KQL as a literal vector.
That means a two-step flow: (1) Python calls LM Studio/OpenRouter to get the
query embedding, (2) the resulting float array is substituted into a KQL query
as a dynamic literal.

Source: Microsoft Fabric blog "Introducing new OpenAI Plugins for Eventhouse
(Preview)" (2025)
  https://blog.fabric.microsoft.com/en-gb/blog/introducing-new-openai-plugins-for-eventhouse-preview
Docs: https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database

### 1d. Active: slm_embeddings_fl() — local SLMs inside the KQL Python sandbox

Released January 2026 (blog announcement), this is a user-defined function that
runs small embedding models locally in the Kusto Python sandbox (no external
endpoint, no Azure OpenAI), invoked as a tabular UDF:

    T | invoke slm_embeddings_fl(text_col, embeddings_col [, batch_size] [, model_name] [, prefix])

Supported models as of the Jan 2026 announcement:
- jina-v2-small: long-context (8192 tokens), good for chunked documents
- e5-small-v2: retrieval-optimized, prefix "query:" / "passage:" convention
- harrier-v1-270m: up to 32,768 tokens context (announced in docs but note this
  is listed in official docs, not the original blog — status should be confirmed)

Setup: Python plugin must be enabled on the Eventhouse; SLM model artifacts must
be uploaded to a Lakehouse and made accessible to the Python sandbox.

This path is significant for the program's stack: the models run locally within
Fabric's compute, avoiding external LLM API calls entirely. However the models
are not LM Studio or OpenRouter models — they are open-source SLMs bundled by
Microsoft for this specific feature. Whether a custom open-source model from
LM Studio can be loaded into this sandbox is not documented.

Status: Active-research / preview. The feature is new (Jan 2026), behavior and
supported models are subject to change. No independent quality benchmark
comparing jina-v2-small or e5-small-v2 on a Fabric-relevant dataset (e.g. BEIR
or MTEB) is cited in the announcement.

Source: Microsoft Fabric community blog "Create Embeddings in Fabric Eventhouse
with built-in Small Language Models (SLMs)" (Jan 8, 2026)
  https://community.fabric.microsoft.com/blog/fbc_fabricupdatesblogs/create-embeddings-in-fabric-eventhouse-with-built-in-small-language-models-slms/5161118
Docs table (LLM vs SLM method comparison):
  https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database


---

## Path 2: Fabric Data Agent — NL2SQL

### 2a. Established: NL2SQL (GA) — single-pass T-SQL generation

The Fabric Data Agent provides a conversational interface over SQL sources in
OneLake (Lakehouse, Data Warehouse, SQL Database, Mirrored Databases). Under the
hood it:

1. Reads the schema for tables/views the creator selected.
2. Retrieves the most relevant example queries from a user-supplied library using
   vector similarity over the question (this is itself a semantic retrieval step
   inside the NL2SQL pipeline).
3. Generates a T-SQL query in a single pass, validates it against the approved
   schema, and executes via the SQL analytics endpoint.

The GA NL2SQL tool is production-stable and is the recommended choice when
consistent, predictable output across releases is required.

Source: Microsoft Fabric docs "SQL sources in Fabric data agent"
  https://learn.microsoft.com/en-us/fabric/data-science/data-agent-sql-sources

### 2b. Active: Advanced NL2SQL (Preview) — multi-step reasoning

Advanced NL2SQL is the preview-runtime successor, with multi-step reasoning
before committing to a query. Documented improvements over the GA tool:

- Follows example queries more closely (less hallucinated logic).
- Resolves ambiguous categorical/boolean filters via reasoning steps.
- Detects ambiguous questions and asks a clarifying question rather than
  committing to a wrong assumption.
- Uses schema object descriptions (table/column-level business context set by the
  creator) to improve query accuracy.

Status: explicitly in preview, behavior can change between releases. Not
recommended for production workloads requiring stable output.

Source: same Microsoft docs page as above.

### 2c. Established: Data Agent evaluation SDK (Python)

Fabric provides a Python SDK for programmatic evaluation of a Data Agent:
define ground-truth question/answer pairs, run evaluate_data_agent(), retrieve
accuracy metrics (correct/incorrect/unclear counts). A custom critic_prompt
parameter enables domain-specific semantic equivalence checks. This allows
benchmarking the NL2SQL accuracy on your own data without manual spot-checking.

Source: Microsoft Fabric docs "Evaluate your data agent"
  https://learn.microsoft.com/en-us/fabric/data-science/evaluate-data-agent

### 2d. Key limitations for the program's stack

- The Data Agent uses Microsoft's own LLM backend for NL2SQL translation. This
  is not configurable to LM Studio or OpenRouter — the LLM call is internal to
  the Data Agent service.
- Requires F2+ Fabric capacity (Copilot capacity tier).
- Data Agent can be exposed via the Fabric Data Agent Python SDK or Azure AI
  Foundry, allowing external apps to call it, but only with Entra ID auth. Raw
  API calls from a Python-only environment require the SDK.
- The example-query retrieval that feeds NL2SQL uses vector similarity
  internally, but the embedding model for that retrieval is also Microsoft's —
  not substitutable.


---

## Path 3: Cosmos DB in Fabric — Hybrid Search

### 3a. Established: Vector + hybrid search with RRF

Cosmos DB in Fabric (NoSQL document API) supports:

- Vector search: three index types — flat (brute-force, 100% recall, max 505
  dimensions per Microsoft docs), quantizedFlat (DiskANN quantization, brute-
  force but compressed, min 1000 vectors required), and diskANN (approximate
  nearest-neighbor, also requires 1000+ vectors; DiskANN is an algorithm
  developed by Microsoft Research).
- Full-text search (BM25): scored by FULLTEXTSCORE().
- Hybrid search via Reciprocal Rank Fusion (RRF): combines VECTORDISTANCE and
  FULLTEXTSCORE into a single ranked result with optional per-component weights.

Query syntax:

    SELECT TOP 10 *
    FROM container c
    ORDER BY RANK RRF(VECTORDISTANCE(c.vector, @queryVector), FULLTEXTSCORE(c.content, @term))

Weighted hybrid (weight vector 2x, BM25 1x):

    ORDER BY RANK RRF(VECTORDISTANCE(...), FULLTEXTSCORE(...), [2, 1])

Source: Microsoft Fabric docs "Hybrid Search in Cosmos DB Database"
  https://learn.microsoft.com/en-us/fabric/database/cosmos-db/hybrid-search
  https://github.com/MicrosoftDocs/fabric-docs/blob/main/docs/database/cosmos-db/hybrid-search.md
  https://github.com/MicrosoftDocs/fabric-docs/blob/main/docs/database/cosmos-db/index-vector-data.md

### 3b. Limitations

- Cosmos DB in Fabric is a NoSQL document store, not a relational SQL engine.
  Using it requires moving data into a Cosmos DB collection; it is not a drop-in
  layer on top of Delta Lake / Lakehouse tables.
- The flat index has a hard 505-dimension cap. Models like text-embedding-3-large
  (3072 dims) or text-embedding-ada-002 (1536 dims) require diskANN or
  quantizedFlat, both of which require 1000+ vectors before the index activates.
- No published independent benchmark for Cosmos DB in Fabric vector search vs
  Eventhouse cosine similarity at equivalent scale.

Stack note: vector generation (embedding) is external to Cosmos DB and must be
done before inserting documents. Python + LM Studio/OpenRouter can generate
embeddings and insert them via the Cosmos DB NoSQL SDK. The vector and hybrid
search then runs server-side in Cosmos DB. This is compatible with the program's
stack.


---

## Path 4: Azure AI Search + OneLake Integration

This is technically outside Fabric itself but directly relevant because Azure AI
Search gained a native OneLake files indexer (GA in Sept 2025 REST API version
2025-09-01).

### 4a. Established: OneLake files indexer

Azure AI Search can index files from the Lakehouse Files area (PDF, Office,
XML, etc.) using an OneLake connector. It supports:
- HNSW vector search (the industry-standard ANN graph index, unlike Eventhouse)
- BM25 full-text search
- Hybrid search with RRF
- Neural semantic reranker (cross-encoder style reranking)
- Integrated vectorization: embedding on ingest via a skills pipeline, with
  support for Azure OpenAI and other embedding endpoints

Source: Azure TechCommunity blog "Azure AI Search: Microsoft OneLake integration
plus more features now generally available" (2025)
  https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/azure-ai-search-microsoft-onelake-integration-plus-more-features-now-generally-a/4456452

### 4b. Critical limitation: files only, not Delta tables

The OneLake indexer reads the Lakehouse Files area, not the Lakehouse Tables
area. It does not index Delta Parquet files or Dataverse table shortcuts in the
Tables area. For structured, row-level semantic search over a Lakehouse table,
Azure AI Search is not a native fit — it is designed for document/file content.

Source: "Index Microsoft OneLake Files with Azure AI Search" blog
  https://d365phoebe.com/posts/index-microsoft-onelake-files-azure-ai-search-dataverse-fabric

### 4c. Infrastructure and stack notes

Azure AI Search is a separate Azure service, not bundled in Fabric capacity.
It introduces its own SKU pricing and vector index size limits (Serverless:
300 MB hard cap per index; Dedicated SKUs scale with reserved memory).
The semantic ranker is rate-limited by search units (2 concurrent requests/SU
on Basic; 3 on S1). Throughput constraints must be sized carefully.

For the program's minimal stack: this path adds a significant external service
dependency. The integrated vectorization pipeline hooks into Azure OpenAI
natively; using LM Studio / OpenRouter would require a custom skill in the
indexer pipeline — feasible but adds non-trivial configuration overhead.


---

## Established: Semantic Link (note on naming)

"Semantic Link" in Fabric refers to the sempy Python library that connects
Fabric notebooks/Spark to Power BI semantic models (DAX execution, measure
reuse, schema inspection). It became GA in February 2026.

This is NOT semantic search in the embedding/vector sense. The term "semantic"
here refers to the Power BI semantic layer — business definitions, measures,
hierarchies. Semantic Link gives data scientists Pythonic access to Power BI
business logic in notebooks, which is valuable for ML feature engineering and
data augmentation, but it is orthogonal to the vector search / NL2SQL problem.

Do not conflate "Semantic Link" with semantic querying via embeddings. They share
a marketing word but are architecturally unrelated.

Source: Microsoft Fabric blog "Supercharge AI, BI, and data engineering with
Semantic Link (Generally Available)" (Feb 10, 2026)
  https://blog.fabric.microsoft.com/en-US/blog/supercharge-ai-bi-and-data-engineering-with-semantic-link-generally-available
Docs: https://learn.microsoft.com/en-us/fabric/data-science/semantic-link-overview


---

## Summary: established / contested / open

### Established

1. Eventhouse + series_cosine_similarity() + Vector16 is a working, documented
   vector store path inside Fabric. Microsoft's own tutorial and the Kusto docs
   confirm it. It is a distributed exhaustive scan, not an ANN graph index.

2. ai_embeddings KQL plugin works inline in KQL but is Azure OpenAI-specific
   (not compatible with LM Studio/OpenRouter out of the box).

3. slm_embeddings_fl() (Jan 2026) enables local SLM embeddings (jina-v2-small,
   e5-small-v2) inside the Kusto Python sandbox with no external endpoint. New
   enough that it is still active-research territory.

4. NL2SQL via Data Agent (GA) is production-grade for T-SQL generation over
   Lakehouse/Warehouse/SQL Database sources. Example-query retrieval inside NL2SQL
   uses vector similarity but this is internal to the service.

5. Cosmos DB in Fabric supports hybrid search (vector + BM25 via RRF) with
   DiskANN-backed approximate nearest neighbor indexing.

6. Azure AI Search OneLake integration indexes Lakehouse files (not Delta tables).
   HNSW + BM25 + RRF + neural reranker is available but requires a separate Azure
   service with its own pricing and size constraints.

### Contested / active-research

1. Advanced NL2SQL (preview runtime): multi-step reasoning NL2SQL is an open
   research area; Microsoft's preview is one approach. Behavior changes between
   releases; no published accuracy benchmarks against Spider or BIRD from
   Microsoft for Fabric specifically.

2. slm_embeddings_fl() model quality: jina-v2-small and e5-small-v2 are
   peer-reviewed-class models with public MTEB scores (e5-small-v2 was evaluated
   on BEIR by the original paper authors), but no published evaluation of these
   models specifically inside the Eventhouse pipeline on Fabric-relevant datasets
   exists.

3. Eventhouse exhaustive scan at scale: at what vector count does the distributed
   scan approach become the bottleneck vs. an ANN index? The Kusto blog claims
   "seconds" for thousands of vectors; there is no independent third-party
   benchmark at millions of vectors. This is an open empirical question.

### Open / gaps

1. No ANN index in Eventhouse: Eventhouse does not have an HNSW or IVF index.
   If exact nearest-neighbor at million-vector scale with sub-50ms latency is
   required, the exhaustive scan with sharding may not suffice. The alternative
   within Fabric would be Cosmos DB with diskANN, but that requires a schema
   migration from Lakehouse to Cosmos DB.

2. LM Studio/OpenRouter embedding integration: none of the native Fabric
   embedding paths (ai_embeddings plugin, slm_embeddings_fl, Data Agent internal
   LLM) are configurable to use LM Studio or OpenRouter endpoints. The practical
   workaround is: Python notebook calls LM Studio/OpenRouter → writes embedding
   vectors to Eventhouse or Cosmos DB → KQL/NoSQL query does similarity search.
   This is a two-step external-embedding + internal-retrieval pattern, which is
   fully feasible with the program's stack but adds a layer not tested by any
   of the official Fabric tutorials.

3. Hybrid search in Eventhouse: series_cosine_similarity is a pure vector
   similarity function. There is no native BM25 + vector hybrid search in KQL
   akin to what Cosmos DB or Azure AI Search provide. A BM25-style keyword filter
   would have to be implemented manually in KQL (substring matching, has_cs, etc.)
   and then fused with cosine similarity scores. No official documentation covers
   this pattern.

4. Delta table → semantic search without ETL: if the source of truth is Delta
   tables in the Lakehouse, no native Fabric path does vector search directly on
   Delta without ETL. The options are: (a) write embeddings alongside data into
   Eventhouse (ETL step); (b) use Cosmos DB in Fabric (schema migration); (c) use
   Azure AI Search (external service, files only). This gap is not addressed in
   any official Microsoft documentation found.


---

## Experiment recommendations for the data engineering / data science roles

These are concrete, actionable starting points for implementation assessment.
They are ordered by setup cost from lowest to highest given the minimal-stack
constraint.

### Experiment A: Eventhouse parallelized scan with external embeddings

What to measure: semantic similarity search recall and latency at 10k, 100k,
and 500k vectors. Compare Vector16 vs float64 storage on latency and size.

Setup:
- Fabric workspace with Eventhouse enabled (F2+ capacity minimum).
- Python script (LM Studio/OpenRouter) embeds a fixed test corpus → writes to
  Eventhouse table with Vector16 encoding and tuned shard policy.
- KQL queries measure p50/p95 latency for series_cosine_similarity top-10.
- Recall measured against brute-force ground truth (trivially exact since this
  IS a brute-force approach, so recall is 100% — but latency is the variable).

What it tests: whether Eventhouse's distributed scan architecture meets latency
targets as data scales, and at what point (if any) it degrades.

Stack feasibility: high. Python + Fabric KQL API (kqlmagic, azure-kusto-data,
or Spark KQL connector) is sufficient. No Azure OpenAI needed (embeddings
generated externally). Docker or Terraform not required if Fabric capacity
is already provisioned.

### Experiment B: Data Agent NL2SQL accuracy on a structured Lakehouse table

What to measure: execution accuracy (EX) for the NL2SQL GA tool vs Advanced
NL2SQL preview, using the Fabric Data Agent evaluation SDK on a known-answer
question set derived from the program's own schema.

Setup:
- Fabric Data Agent configured over a Lakehouse table (Data Warehouse or SQL
  analytics endpoint).
- Ground-truth Q/A pairs derived from the target schema (20–50 pairs covers a
  useful accuracy signal).
- evaluate_data_agent() called via the Python SDK; correct/incorrect/unclear
  tallied.
- Compare: GA runtime (NL2SQL) vs preview runtime (Advanced NL2SQL).

What it tests: whether the out-of-the-box NL2SQL accuracy is sufficient for the
use case, and whether the more complex multi-step preview approach materially
helps.

Stack feasibility: high for Fabric-native evaluation. The evaluation SDK is
Python-based. The Data Agent LLM is Microsoft-internal and not swappable —
this experiment accepts that constraint and measures the product capability.

### Experiment C: Cosmos DB in Fabric hybrid search (vector + BM25)

What to measure: hybrid search quality (MRR@10 or NDCG@10) vs pure vector vs
pure keyword on the program's target dataset. Measure effect of RRF weighting.

Setup:
- Ingest a representative corpus into Cosmos DB in Fabric (NoSQL).
- Python script generates embeddings (LM Studio/OpenRouter) and inserts documents
  with vector fields.
- Create diskANN index (need 1000+ vectors).
- Run queries: VECTORDISTANCE only, FULLTEXTSCORE only, RANK RRF combined.
- Evaluate using relevance judgments.

What it tests: whether hybrid fusion (RRF) meaningfully improves over pure vector
or pure keyword. Cosmos DB in Fabric is the only path in Fabric that has both
ANN indexing and BM25 hybrid search natively.

Stack feasibility: moderate. Requires creating a Cosmos DB instance in Fabric
and using the Cosmos DB NoSQL Python SDK. No Spark required for this experiment.
Adds a Cosmos DB resource dependency on top of Fabric.

### Experiment D (lower priority): Azure AI Search over Lakehouse files

What to measure: end-to-end retrieval quality for unstructured documents stored
in Lakehouse Files (PDF/Office), comparing HNSW vector search alone vs hybrid
(BM25 + RRF) vs semantic reranker.

Setup:
- Load document files into Lakehouse Files area (not Tables).
- Configure Azure AI Search OneLake indexer with integrated vectorization
  (requires Azure OpenAI embedding model — or custom skill with an
  OpenAI-compatible endpoint if feasible).
- Run BEIR-style queries.

Stack feasibility: moderate-to-high for the file indexing part; lower for
integrated vectorization because Azure OpenAI is the easiest path. Custom skill
with LM Studio would add effort. Also adds Azure AI Search as a separate service.
Only valid for document retrieval, not structured row-level queries.


---

## Sources

Microsoft Fabric docs "Vector Database":
  https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database

Microsoft Fabric docs "Tutorial: Eventhouse as a vector database":
  https://learn.microsoft.com/en-us/fabric/real-time-intelligence/vector-database-eventhouse

Microsoft Fabric blog "Empowering Real-Time Searches: Vector Similarity Search
with Eventhouse":
  https://blog.fabric.microsoft.com/en-us/blog/empowering-real-time-searches-vector-similarity-search-with-eventhouse/

Microsoft Fabric blog "Introducing new OpenAI Plugins for Eventhouse (Preview)":
  https://blog.fabric.microsoft.com/en-gb/blog/introducing-new-openai-plugins-for-eventhouse-preview

Microsoft Fabric community blog "Create Embeddings in Fabric Eventhouse with
built-in Small Language Models (SLMs)" (Jan 8, 2026):
  https://community.fabric.microsoft.com/blog/fbc_fabricupdatesblogs/create-embeddings-in-fabric-eventhouse-with-built-in-small-language-models-slms/5161118

Microsoft Fabric docs "SQL sources in Fabric data agent":
  https://learn.microsoft.com/en-us/fabric/data-science/data-agent-sql-sources

Microsoft Fabric docs "Add a datasource to Data Agent":
  https://learn.microsoft.com/en-us/fabric/data-science/data-agent-add-datasources

Microsoft Fabric docs "Evaluate your data agent":
  https://learn.microsoft.com/en-us/fabric/data-science/evaluate-data-agent

Microsoft Fabric docs "Hybrid Search in Cosmos DB Database":
  https://learn.microsoft.com/en-us/fabric/database/cosmos-db/hybrid-search

Microsoft Fabric docs "Index vector data in Cosmos DB in Fabric":
  https://github.com/MicrosoftDocs/fabric-docs/blob/main/docs/database/cosmos-db/index-vector-data.md

Azure TechCommunity "Azure AI Search: Microsoft OneLake integration — GA" (2025):
  https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/azure-ai-search-microsoft-onelake-integration-plus-more-features-now-generally-a/4456452

"Index Microsoft OneLake Files with Azure AI Search" (limitation note on Delta
tables):
  https://d365phoebe.com/posts/index-microsoft-onelake-files-azure-ai-search-dataverse-fabric

"Building high scale RAG applications with Microsoft Fabric Eventhouse"
(TechCommunity, March 2025):
  https://techcommunity.microsoft.com/blog/startupsatmicrosoftblog/building-high-scale-rag-applications-with-microsoft-fabric-eventhouse/4217816

Microsoft Fabric blog "Supercharge AI, BI, and data engineering with Semantic
Link (Generally Available)" (Feb 10, 2026):
  https://blog.fabric.microsoft.com/en-US/blog/supercharge-ai-bi-and-data-engineering-with-semantic-link-generally-available

NL2SQL survey (peer-reviewed): "Rethinking data in NL2SQL: a survey of what we
have and what we expect", Vicinagearth / Springer Nature (2025):
  https://link.springer.com/article/10.1007/s44336-025-00026-9

Azure AI Search docs "Hybrid Search Scoring (RRF)":
  https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking
