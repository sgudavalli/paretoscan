# Proxy Approximation in OLAP / Data Warehouse Systems
# BigQuery, Snowflake, Amazon Redshift, Azure Synapse

Task: t_8deb1ef0 -- Research proxy approximation capabilities for semantic
querying in OLAP / Data Warehouse systems.

Scope: "Proxy approximation" here means the use of lightweight, non-LLM
models -- typically embedding-based classifiers or cross-attention rerankers --
to approximate the results of expensive LLM-based semantic operators (AI.IF /
AI_FILTER, AI.RANK / AI_CLASSIFY, semantic search) at dramatically lower cost
and latency, without invoking a full LLM per row at query time. This concept
is distinct from (but related to) ANN vector indexing: the latter approximates
nearest-neighbor search over static embedding stores; the former approximates
the LLM decision function itself over live query-time data.

Findings below are grouped: established / active research direction /
hypothesis / open question. LM/embedding provider policy: LM Studio (local)
or OpenRouter (cloud) as the program's standard. Where specific cloud-platform
embedding services are described (Vertex AI Gecko, Snowflake Arctic Embed),
they are noted as the platform's native path; OpenRouter-compatible
alternatives are flagged where relevant.


-----------------------------------------------------------------------
## THE DEFINING PAPER: SIGMOD 2026 (arXiv:2603.15970)
-----------------------------------------------------------------------

The most directly relevant piece of literature for this task is:

  Chung et al. (Google Cloud), "100x Cost & Latency Reduction: Performance
  Analysis of AI Query Approximation using Lightweight Proxy Models"
  arXiv:2603.15970v6, accepted at SIGMOD '26.
  https://arxiv.org/abs/2603.15970

This paper is the primary academic reference for "proxy approximation" as the
program uses the term. The key findings are:

1. The core observation: LLM-based semantic SQL operators (semantic filter
   AI.IF, semantic rank AI.RANK) are economically infeasible at OLAP scale
   (millions of rows) because each row invokes a full LLM call. On a 10M-row
   table running a semantic filter, the LLM-only baseline is the cost and
   latency wall the proxy approach tears down.

2. The proxy approach: use a lightweight embedding-based classifier (logistic
   regression on text embeddings -- the paper uses Gecko/text-embedding-005
   from Vertex AI) trained on a small LLM-labeled sample (~200 examples) to
   approximate the LLM's decisions. The proxy runs on all rows; the LLM is
   only invoked when the proxy's confidence falls below a threshold.

3. Measured results on BigQuery (OLAP) with online proxy training:
   - 329x latency improvement vs. LLM baseline
   - 728x cost savings vs. LLM baseline
   (on a 10M-row Amazon Polarity semantic filter task)

4. Measured results with offline pre-trained proxy:
   - 991x latency improvement
   - 792x cost savings

5. Accuracy: proxy models achieve relative accuracy >=0.9 on most benchmark
   datasets vs. the LLM baseline (Table 5 of the paper). On several
   easier datasets (Amazon Polarity, BBC News, Toxic Conversations), the proxy
   *exceeds* LLM accuracy because the simple LR decision boundary acts as a
   regularizer on noisy LLM labels.

6. Failure mode: proxies struggle on tasks requiring multi-step reasoning or
   where the LLM itself is inaccurate. FEVER (fact verification, relative
   accuracy 0.917) and Emotion classification (0.901) are the weakest
   datasets. Mental Health (fine-grained nuance) is the hardest case.

7. Architecture split: BigQuery (OLAP) uses online proxy training -- the sample,
   LLM labeling, and LR training all happen within the query execution context,
   amortized over millions of rows. AlloyDB (HTAP) uses offline pre-trained
   proxies to hit sub-second latency requirements. The paper argues these two
   architectures are not interchangeable and should be chosen by workload type.

8. Training requirements: only 200 LLM-labeled examples + default sklearn
   LogisticRegression (class_weight='balanced') on 8 vCPU commodity hardware.
   No GPU required. Embedding: pre-computed or on-the-fly (on-the-fly still
   yields 5x speedup and 2.5x cost reduction even without embedding reuse).

9. The OLAP-specific challenge: imbalanced label distributions in real OLAP
   datasets (many semantic filter predicates are true for only a small fraction
   of rows; Table 3 shows imbalance ratios from 1.0 to 11.6x). The paper
   recommends weighted training (class_weight='balanced') as the default fix,
   falling back to SMOTE only when minority class examples are too scarce.

This paper was implemented and benchmarked in Google BigQuery (not in
Snowflake, Redshift, or Azure Synapse). The proxy model itself is platform-
agnostic; the integration points -- where sampling, labeling, training, and
inference run in the query plan -- differ by platform.


-----------------------------------------------------------------------
## SECTION 1: GOOGLE BIGQUERY
-----------------------------------------------------------------------

### 1a. Native AI semantic operators: AI.IF, AI.SCORE, AI.CLASSIFY (ESTABLISHED)

BigQuery has a suite of AI operators exposed as SQL functions via the BigQuery
AI extensions. As of 2025:

  SELECT review
  FROM amazon_polarity.reviews
  WHERE AI.IF("The review is positive: ", review);

  -- Batch scoring:
  SELECT product_id, AI.SCORE("Customer is satisfied", review) AS score
  FROM product_reviews;

These operators invoke LLMs (Gemini family, via Vertex AI) per-row.
BigQuery's distributed execution batches and parallelizes these invocations,
but the per-row LLM cost is still the fundamental cost ceiling at scale.

The SIGMOD '26 paper (arXiv:2603.15970) was implemented on BigQuery -- this
is the platform where the proxy approximation approach has been prototyped and
measured. The paper's BigQuery results are not a hypothetical extrapolation;
they are measured on the actual production BigQuery infrastructure.

Sources:
[P] Chung et al., arXiv:2603.15970 (SIGMOD '26) -- primary paper
[GBQ-REF] docs.cloud.google.com/bigquery/docs/reference/standard-sql/operators
  (includes AI.IF, AI.SCORE, AI.CLASSIFY, AI.GENERATE_TABLE etc.)


### 1b. Native vector search: VECTOR_SEARCH with IVF and TreeAH (ESTABLISHED)

BigQuery Vector Search reached GA on September 27, 2024. Key characteristics
confirmed by Google's official blog and independent practitioner reports:

  CREATE OR REPLACE VECTOR INDEX chunks_ivf
  ON analytics.docs.chunks_with_embeddings(embedding)
  STORING (document_id, content)
  OPTIONS(
    index_type = 'IVF',
    distance_type = 'COSINE',
    ivf_options = '{"num_lists": 5000}'
  );

  SELECT base.chunk_id, base.content, distance
  FROM VECTOR_SEARCH(
    TABLE analytics.docs.chunks_with_embeddings, 'embedding',
    (SELECT embedding FROM query_table),
    top_k => 10,
    distance_type => 'COSINE',
    options => '{"fraction_lists_to_search": 0.01}'
  )
  ORDER BY distance;

Two ANN index types available (not interchangeable):

  IVF (Inverted File Index): k-means partitioned, probes fraction_lists_to_search
  of clusters at query time. No row cap. Best for single-query interactive search.
  Recommended for typical RAG workloads.

  TreeAH (ScaNN-based): tree partition + asymmetric hashing (product quantization).
  HARD CAP: 200 million rows per indexed table. Requires ARRAY<FLOAT64>.
  Best for large batch queries (100+ query vectors per VECTOR_SEARCH call).
  10x faster/cheaper index build than IVF.
  Significantly outperforms IVF for batch scoring (e.g., similarity joins,
  bulk classification).

Cost model: three separate billing dimensions:
  - Embedding generation (ML.GENERATE_EMBEDDING): billed by Vertex AI token
    count. text-embedding-005 (~$0.02/M tokens), gemini-embedding-001 higher.
  - Storage: ARRAY<FLOAT64> at 768 dims = 6,144 bytes/row; at 3,072 dims
    (gemini-embedding-001) = 24,576 bytes/row. 100M rows at 3K dims = ~2.3 TB.
  - Query bytes billed: fraction_lists_to_search controls scan fraction.
    fraction=0.01 reads ~1% of index. use_brute_force=true reads everything.

VECTOR_SEARCH falls back to brute-force scan if the table has fewer than
~5,000 rows (no index built below this threshold). During index refresh after
large writes, it uses a hybrid: indexed rows + brute-force scan over new rows
until the next index build completes. This means recall stays at 100% but
query latency and cost temporarily increase during refresh windows.

Important architectural note: VECTOR_SEARCH + a BigQuery vector index is the
mechanism for ANN retrieval. It is separate from AI.IF / AI.RANK. Proxy
approximation (Chung et al.) applies to AI.IF / AI.RANK; the vector index is
the traditional embedding-similarity retrieval path. These two mechanisms are
complementary, not alternatives.

Sources:
[GBQ-VS] queryplane.com/blog/bigquery-vector-search-in-practice (practitioner;
  corroborated by Google's official blog)
[GBQ-STORY] cloud.google.com/blog/products/data-analytics/the-story-of-bigquery-vector-search
[GBQ-TREEAH] cloud.google.com/blog/products/data-analytics/introducing-scann-in-bigquery-vector-search-for-large-query-batches
[GBQ-OLAP] theaivibe.org/blog/vector-indexes-in-olap-engines-search-ate-analytics


### 1c. In-database embedding generation: ML.GENERATE_EMBEDDING (ESTABLISHED)

BigQuery supports calling Vertex AI embedding models from SQL:

  CREATE OR REPLACE MODEL analytics.embeddings.text_embedding_005
  REMOTE WITH CONNECTION analytics.us.vertex_conn
  OPTIONS (ENDPOINT = 'text-embedding-005');

  CREATE OR REPLACE TABLE analytics.docs.chunks_with_embeddings AS
  SELECT chunk_id, content,
         ml_generate_embedding_result AS embedding
  FROM ML.GENERATE_EMBEDDING(
    MODEL analytics.embeddings.text_embedding_005,
    (SELECT chunk_id, content FROM analytics.docs.chunks),
    STRUCT(TRUE AS flatten_json_output,
           'RETRIEVAL_DOCUMENT' AS task_type,
           768 AS output_dimensionality)
  );

Available embedding models (as of mid-2026 per the practitioner blog):
  - text-embedding-005 (GA): 768-dim, English-primary, low cost
  - text-multilingual-embedding-002: 768-dim, 100+ languages
  - gemini-embedding-001: 3,072-dim, higher recall on RAG benchmarks,
    proportionally higher storage cost

Important for this program's provider constraint: ML.GENERATE_EMBEDDING calls
Vertex AI exclusively. For experiments using LM Studio (local) or OpenRouter
(cloud) embeddings instead of Vertex AI, a two-step approach is required: (1)
generate embeddings outside BigQuery via LM Studio/OpenRouter, (2) load
ARRAY<FLOAT64> values into BigQuery via batch insert or LOAD DATA. This is
fully feasible but adds an external step to the pipeline.

Sources: [GBQ-VS] above; [GBQ-STORY] above


### 1d. Hybrid search: VECTOR_SEARCH + SEARCH() RRF fusion (ESTABLISHED)

BigQuery supports combining VECTOR_SEARCH (semantic) with SEARCH (full-text,
BM25-equivalent) via Reciprocal Rank Fusion (RRF) in SQL. The practitioner
blog [GBQ-VS] documents a full RRF implementation:

  WITH semantic AS (
    SELECT base.chunk_id,
           ROW_NUMBER() OVER (ORDER BY distance) AS semantic_rank
    FROM VECTOR_SEARCH(TABLE chunks, 'embedding', ..., top_k => 50)
  ),
  keyword AS (
    SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY term_hits DESC) AS keyword_rank
    FROM (...) QUALIFY keyword_rank <= 50
  )
  SELECT COALESCE(s.chunk_id, k.chunk_id) AS chunk_id,
         1.0/(60 + COALESCE(s.semantic_rank, 1000)) +
         1.0/(60 + COALESCE(k.keyword_rank, 1000)) AS rrf_score
  FROM semantic s FULL OUTER JOIN keyword k USING (chunk_id)
  ORDER BY rrf_score DESC LIMIT 10;

This is pure SQL; no external library or additional service needed.

Source: [GBQ-VS] above


### 1e. CRITICAL: The post-filter problem in BigQuery VECTOR_SEARCH

The VECTOR_SEARCH function applies WHERE predicates AFTER the top-K retrieval
by default (post-filtering). This means that if you request top_k=10 and then
filter by a column (e.g., tenant_id), you may get fewer than 10 results.

The correct approach is either:
  (a) Use STORING columns to include filter attributes in the index and push
      the predicate into the VECTOR_SEARCH call itself, or
  (b) Over-fetch substantially (e.g., top_k=200) and filter down afterward.

Source: [GBQ-VS] -- "Ask for 8 and filter by tenant and you may get zero."


### 1g. What BigQuery lacks for proxy approximation (gaps)

(i) The proxy approximation architecture described in Chung et al. is a
research prototype, not a GA product feature. There is no "CREATE PROXY MODEL"
DDL or built-in proxy training pipeline in BigQuery. The prototype was
implemented on BigQuery's infrastructure by Google researchers; reproducing
it outside Google Cloud requires building the sampling, LLM labeling, and
logistic regression training pipeline manually using BigQuery remote functions
and/or external orchestration.

(ii) There is no native BigQuery mechanism for calling embedding models from
providers other than Vertex AI (Google's own). OpenRouter or LM Studio
embeddings must be generated outside BigQuery and loaded in.

(iii) BigQuery's AI.IF et al. are currently tied to Gemini family models via
Vertex AI. There is no documented path to substituting a non-Google LLM
(Anthropic, OpenAI, etc.) as the underlying model for these operators without
using BigQuery's REMOTE MODEL with an external HTTP endpoint.

(iv) The imbalanced label challenge documented in Chung et al. is not
automatically handled by any BigQuery built-in feature. Users implementing
the proxy approach must handle class imbalance in their training pipeline.


-----------------------------------------------------------------------
## SECTION 2: SNOWFLAKE
-----------------------------------------------------------------------

### 2a. Native AI semantic operators: Cortex AI Functions (ESTABLISHED as of Nov 2025)

Snowflake announced "Cortex AISQL" in public preview on June 2, 2025, and
reached GA on November 4, 2025. The operators directly parallel BigQuery's
AI.IF / AI.RANK family:

  AI_FILTER  -- boolean filtering in WHERE / JOIN ON / SELECT
  AI_CLASSIFY -- classify text or image into user-defined categories (single/multi-label)
  AI_EMBED   -- generate embedding vectors (replaces EMBED_TEXT_768/1024)
  AI_SIMILARITY -- cosine/dot similarity between two inputs without explicit embeddings

  SELECT review FROM product_reviews
  WHERE AI_FILTER('The review describes a defect or quality issue');

  SELECT product_id, AI_CLASSIFY(review, ['positive', 'negative', 'neutral']) AS sentiment
  FROM product_reviews;

  -- Semantic JOIN using AI reasoning:
  SELECT * FROM resumes
  JOIN jobs ON AI_FILTER(PROMPT('Evaluate if resume {0} fits job {1}', resumes.contents, jobs.jd));

All are SQL functions callable within standard SQL; no UDF required. The
documentation [SF-AIFILTER] notes that AI_FILTER includes a "built-in
performance optimization on qualifying queries" providing "2 to 10 times
faster performance and up to 60% lower token usage with minimal impact on
quality" -- this language strongly suggests Snowflake has implemented
something conceptually similar to proxy approximation internally, though
the exact mechanism is not publicly documented (treating as vendor claim, not
peer-reviewed result).

This parallel is noteworthy: the SIGMOD '26 paper (arXiv:2603.15970) lists
Snowflake as one of the platforms implementing AI semantic operators, and
Snowflake's own AI_FILTER documentation explicitly mentions an internal
optimization that reduces token usage -- a hallmark of the proxy approach.

Sources:
[SF-AISQL-GA] docs.snowflake.com/en/release-notes/2025/other/2025-11-04-cortex-aisql-operators-ga
[SF-AISQL-BLOG] snowflake.com/en/blog/ai-sql-query-language/
[SF-AIFILTER] docs.snowflake.com/en/sql-reference/functions/ai_filter


### 2b. Native vector type and similarity functions (ESTABLISHED)

Snowflake's VECTOR data type has been GA for some time (Python connector 3.6+,
Snowpark 1.11+). The VECTOR type supports:
  - Up to N float32 dimensions (no documented hard cap in general; Cortex
    Search caps at 1024 dims for the indexed path)
  - Four similarity functions: VECTOR_INNER_PRODUCT, VECTOR_L1_DISTANCE,
    VECTOR_L2_DISTANCE, VECTOR_COSINE_SIMILARITY
  - AI_EMBED (replaces EMBED_TEXT_768/EMBED_TEXT_1024): generates embeddings
    from multiple models including snowflake-arctic-embed-l-v2.0, voyage-
    multilingual-2, nv-embed-qa-4, multilingual-e5-large

  ALTER TABLE issues ADD COLUMN issue_vec VECTOR(FLOAT, 768);
  UPDATE issues SET issue_vec = AI_EMBED('snowflake-arctic-embed-m', issue_text);

  SELECT issue, VECTOR_COSINE_SIMILARITY(
    issue_vec,
    AI_EMBED('snowflake-arctic-embed-m', 'User cannot install app')
  ) AS similarity
  FROM issues
  ORDER BY similarity DESC LIMIT 5;

Important gap: the VECTOR similarity functions (VECTOR_COSINE_SIMILARITY etc.)
perform brute-force full-table scans. There is no ANN index on VECTOR columns
in Snowflake's standard SQL engine. The ORDER BY + LIMIT is a sort-after-full-
scan, not an indexed ANN retrieval. This is the core vector indexing gap for
Snowflake's raw SQL surface.

Key constraints on VECTOR type (from Snowflake docs):
  - No ANN index on VECTOR columns (no HNSW, IVF, or equivalent)
  - VECTOR not usable as clustering key
  - VECTOR not supported in VARIANT columns
  - VECTOR not supported with Snowflake Scripting, Apache Iceberg tables,
    Search Optimization Service, or Snowpipe
  - VECTOR not allowed as primary/secondary index key in hybrid tables
  - Cannot load/unload VECTOR columns directly -- must cast from ARRAY

Sources:
[SF-VEC-DOCS] docs.snowflake.com/en/en/sql-reference/data-types-vector
[SF-EMBED-DOCS] docs.snowflake.com/en/en/sql-reference/functions/ai_embed
[SF-EMBED-GUIDE] docs.snowflake.com/en/user-guide/snowflake-cortex/vector-embeddings


### 2c. Cortex Search: hybrid search with internal ANN indexing (ESTABLISHED)

Snowflake Cortex Search is a managed hybrid search service that addresses the
ANN gap in the raw VECTOR type by handling indexing internally. It is a
distinct product from the VECTOR type:

  CREATE OR REPLACE CORTEX SEARCH SERVICE transcript_search_service
  ON transcript_text
  ATTRIBUTES region
  WAREHOUSE = cortex_search_wh
  TARGET_LAG = '1 day'
  EMBEDDING_MODEL = 'snowflake-arctic-embed-l-v2.0'
  AS (
    SELECT transcript_text, region, agent_id
    FROM support_transcripts
  );

Under the hood, Cortex Search runs:
  - Vector search (semantic similarity using configured embedding model)
  - Keyword search (lexical)
  - Semantic reranking (cross-attention reranker)
combined automatically. This is a managed "hybrid search + reranking" service
without user-facing ANN parameter tuning.

Key limitations (documented):
  - Base table max: 100 million rows (Cortex Search index limit; contact
    Snowflake for increases)
  - Embedding context window: only first 512 tokens per text entry are
    embedded for vector search (truncated if longer; full text used for
    keyword search)
  - TARGET_LAG: index refresh is async with a configured lag (minimum 1
    minute); not real-time
  - No user-configurable ANN parameters (num_lists, ef_search etc.) -- the
    index algorithm is fully managed and opaque
  - Cortex Search does NOT support VECTOR columns as a native SQL type that
    SQL operators can access directly; it is an API/service layer

Multi-index Cortex Search (preview as of Dec 2025): allows user-provided
vector embeddings (from any external model, including custom-trained models
or OpenRouter-compatible models) to be indexed alongside Cortex-managed
embeddings. This is the path for using LM Studio or OpenRouter embeddings
within Cortex Search.

Embedding model options for Cortex Search:
  - snowflake-arctic-embed-m-v1.5 (default): 768-dim, 512-token window, English-only
  - snowflake-arctic-embed-l-v2.0: 1024-dim, 512-token, multilingual
  - snowflake-arctic-embed-l-v2.0-8k: 1024-dim, 8192-token window, multilingual
  - voyage-multilingual-2: 1024-dim, 32,000-token window

Sources:
[SF-CS-OVERVIEW] docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/cortex-search-overview
[SF-CS-MULTI] docs.snowflake.com/en/release-notes/2025/other/2025-12-16-cortex-search-multi-index-preview
[SF-CS-LIMITS] flexera.com/blog/finops/snowflake-cortex-search/ (practitioner, corroborates docs)


### 2d. Proxy approximation in Snowflake: current state

Snowflake is explicitly named in arXiv:2603.15970 as a platform implementing
AI semantic operators; Snowflake Inc. 2025 is cited in the paper's related
works section [SF-AISQL-BLOG].

The paper does not implement the proxy approximation on Snowflake (it is
implemented on BigQuery and AlloyDB only). Snowflake's own AI_FILTER includes
a documented internal optimization that reduces token usage by up to 60% --
this is suggestive of a proxy-like mechanism, but Snowflake does not publish
the implementation. This is a vendor claim without an independent benchmark.

For this program to implement the proxy approximation pattern on Snowflake:

  Step 1: Use AI_FILTER or VECTOR_COSINE_SIMILARITY for labeling a small
    sample (or use an external LLM via OpenRouter for cheaper/faster labeling).
  Step 2: Generate embeddings for the full corpus -- via AI_EMBED (Snowflake
    Cortex) or external pipeline (LM Studio / OpenRouter, loaded as VECTOR
    columns).
  Step 3: Train a logistic regression classifier (externally in Python using
    sklearn; Snowflake does not have a native in-SQL logistic regression
    operator for this use case).
  Step 4: Apply the proxy classifier at query time via a Snowflake Python UDF
    or an external Python layer, scoring embeddings without calling the LLM.

This is feasible with a Python/SQL stack but requires external training
orchestration. There is no single-DDL equivalent to "CREATE PROXY MODEL" in
Snowflake.

Gap: Snowflake's VECTOR type has no ANN index, so the proxy approach for
semantic ranking would need to either: (a) use Cortex Search's managed index
for retrieval, or (b) implement a brute-force similarity scan for moderate
corpus sizes (millions of rows, not hundreds of millions).


-----------------------------------------------------------------------
## SECTION 3: AMAZON REDSHIFT (proxy approximation context)
-----------------------------------------------------------------------

The full Redshift semantic querying research is in:
  research-notes/t_7f188f7b-redshift-semantic-querying.md

Key proxy approximation summary:

Redshift has no native VECTOR type, no ANN index, and no AI.IF / AI_FILTER
equivalent SQL operator. Proxy approximation in Redshift requires:
  - Embedding generation via AWS Bedrock batch invocation (S3 -> Bedrock ->
    S3 -> Redshift COPY into a SUPER column)
  - LLM labeling of a small sample via Lambda UDF (Bedrock InvokeModel)
  - External training of a logistic regression (Python, outside Redshift)
  - Inference via Lambda UDF at query time (embedding + LR classifier)

The missing component relative to BigQuery / Snowflake: Redshift has no
equivalent of BigQuery's AI.IF or Snowflake's AI_FILTER. The semantic
filter operator must be built entirely from scratch using Lambda UDFs.
This makes Redshift the hardest platform for implementing proxy approximation
as a first-class semantic query capability.

The K-Means SQL approximation documented in the Redshift notes is an
approximation of ANN retrieval (reducing nearest-neighbor search cost), not
an approximation of LLM decision functions. These are different problems.

Recall from prior notes: Python UDFs in Redshift reached end of support on
June 30, 2026. Any proxy inference pipeline must use Lambda UDFs.

Sources: research-notes/t_7f188f7b-redshift-semantic-querying.md


-----------------------------------------------------------------------
## SECTION 4: AZURE SYNAPSE (proxy approximation context)
-----------------------------------------------------------------------

The full Azure Synapse semantic querying research is in:
  research-notes/t_66c2feb4-azure-synapse-semantic-querying-lms.md

Key proxy approximation summary:

Azure Synapse dedicated pool and serverless pool have no VECTOR type, no
VECTOR_SEARCH, and no AI_FILTER equivalent. All three of Microsoft's AI SQL
operator investments are in Azure SQL Database, SQL Server 2025, and
Microsoft Fabric Data Warehouse -- not in Synapse.

Microsoft Fabric DW (the Synapse successor) has:
  - VECTOR data type (GA)
  - VECTOR_DISTANCE (GA)
  - VECTOR_SEARCH with DiskANN index (preview / rolling GA)
  - AI_GENERATE_EMBEDDINGS() for in-SQL embedding generation (preview, coming
    to Azure SQL)

No Microsoft platform currently has a documented proxy approximation mechanism
equivalent to what Chung et al. describe. The internal optimizer for Fabric
VECTOR_SEARCH (DiskANN) is an ANN index approximation, not a proxy model
approximation of LLM semantic decisions.

Proxy approximation on Azure Synapse / Fabric would require fully external
implementation: Python orchestration layer, external embedding generation
(LM Studio / OpenRouter), external LR classifier, and a T-SQL join on returned
IDs. This is the most architecturally disjointed option of the four platforms
in this research task.


-----------------------------------------------------------------------
## SECTION 5: CROSS-PLATFORM COMPARISON TABLE
-----------------------------------------------------------------------

Capability                  BigQuery        Snowflake       Redshift        Azure Synapse
----------------------      -----------     -----------     -----------     ---------------
Semantic filter SQL op      AI.IF (GA)      AI_FILTER (GA)  None (Lambda)   None (Fabric only)
Semantic rank SQL op        AI.SCORE (GA)   AI_CLASSIFY(GA) None            None
Native VECTOR type          ARRAY<FLOAT64>  VECTOR(FLOAT,N) SUPER (JSON)    None (Fabric: VECTOR)
ANN index on table          IVF + TreeAH    None (CS only)  K-Means SQL     None (Fabric: DiskANN)
Hybrid search (built-in)    RRF in SQL      Cortex Search   No              No
In-DB embedding gen         ML.GENERATE_*   AI_EMBED        Lambda UDF      AI_GENERATE_EMBS(preview)
Proxy approx (built-in)     Research proto  Internal opt*   No              No
Proxy approx (DIY)          Feasible        Feasible        Hard            Hard (Synapse)
Embedding provider lock     Vertex AI       Cortex + user   Bedrock/Lambda  Azure OpenAI (Fabric)
Max indexed rows            Unlimited(IVF)  100M (CS)       ~1M (K-Means)   TBD (DiskANN)
NL-to-SQL (built-in)        None documented None documented Amazon Q(UI)    Azure AI Studio

  * Snowflake AI_FILTER has an undisclosed internal optimization claiming
    2-10x speedup + 60% token reduction. Mechanism not published.

COST OBSERVATIONS (illustrative, not head-to-head benchmark):
  - BigQuery on-demand: $6.25/TiB scanned for SQL queries; Vertex AI token
    pricing for ML.GENERATE_EMBEDDING and AI.IF calls. TreeAH index build
    is significantly cheaper than IVF.
  - Snowflake: credit-based ($2-4/credit-hour warehouse cost); Cortex AI
    functions billed by tokens processed; Cortex Search billed per token
    embedded at index time and per query.
  - The proxy approximation's economic value is clearest in BigQuery: the
    SIGMOD '26 paper measures 728x cost savings vs. pure LLM-based AI.IF on
    a 10M-row table. At Vertex AI Gemini pricing, this is the difference
    between a query that costs tens of dollars and one that costs cents.


-----------------------------------------------------------------------
## SECTION 6: WHAT WORKS AT SCALE (ESTABLISHED)
-----------------------------------------------------------------------

6a. BigQuery VECTOR_SEARCH with IVF/TreeAH is the most mature native ANN
implementation among the four platforms. It is fully serverless, automatically
maintained, and has been GA since September 2024. For TBs-scale OLAP workloads
where the embedding corpus is in BigQuery, this is the most operationally
simple semantic retrieval path.

6b. The proxy approximation approach (Chung et al.) is the best-validated
method for making LLM-based semantic filter/rank operators economically viable
at OLAP scale. The SIGMOD '26 paper provides the only peer-reviewed benchmark
at 10M-row scale; all other AI semantic operator benchmarks in the literature
operate at <1K rows due to API cost constraints. The proxy approach is platform-
agnostic in principle but has only been implemented on BigQuery in the reviewed
literature.

6c. Snowflake Cortex Search provides a production-ready managed hybrid search
service for corpora up to 100M rows without requiring the user to manage ANN
parameters. It is the practical path for semantic search on Snowflake for
teams without the infrastructure to build and maintain a custom vector index.

6d. For all four platforms, batch embedding pre-computation is the established
pattern for large corpora. Real-time single-query embedding generation (needed
for interactive semantic queries) adds per-query LLM/embedding API latency on
the critical path. Cached or pre-computed embeddings are always faster.


-----------------------------------------------------------------------
## SECTION 7: WHAT DOESN'T WORK / ARCHITECTURAL CONSTRAINTS
-----------------------------------------------------------------------

7a. Snowflake VECTOR type with ORDER BY similarity has no ANN index: full-
table scan every query. At tens of millions of rows, this is prohibitively
slow for interactive latency (<1s). Cortex Search is the workaround, but it
introduces managed service opacity and a 100M-row hard limit.

7b. Amazon Redshift has no native vector type and no AI semantic operator.
Every vector similarity or semantic filter is an external UDF call. At TBs
scale, the per-row Lambda UDF invocation for inference would itself become the
cost and latency wall. The K-Means SQL approximation reduces the similarity
search cost but does not address the missing semantic filter operator.

7c. Azure Synapse is a dead-end for native vector or semantic capabilities.
All Microsoft investment in this area went to Fabric Data Warehouse, which is
the migration target. Synapse dedicated pool has no viable path to native ANN
or semantic filter operators; the architectural advice is to migrate to Fabric
if these capabilities are needed.

7d. Provider lock-in: BigQuery's AI.IF uses Gemini exclusively; Snowflake's
AI_FILTER uses Cortex-managed LLMs. Neither platform allows using an arbitrary
OpenRouter or LM Studio model as the backend for their semantic SQL operators
without bypassing the native operator entirely (building via Lambda UDF /
Python UDF / external API call). This is a material constraint for this
program's provider policy (LM Studio / OpenRouter).

7e. The proxy approximation's training requirement -- a small sample labeled
by the LLM -- creates a circular dependency with provider lock-in: to train the
proxy you need LLM labels, which costs money and invokes the provider-locked
operator. The SIGMOD '26 paper uses 200 LLM-labeled examples; at Gemini
2.5-Flash pricing, 200 short-text classifications is cheap but non-zero. For
this program using OpenRouter models, the labeling step is feasible since
OpenRouter provides access to many models including Gemini variants.

7f. Imbalanced labels in OLAP workloads are the primary failure mode for proxy
models. In a typical OLAP filter (e.g., "find all records describing a product
defect" in a dataset where 5% of rows are defective), the minority class
underrepresentation makes it difficult to train an accurate proxy classifier
without targeted sampling. The paper recommends importance sampling to ensure
minority-class representation in the training set.


-----------------------------------------------------------------------
## SECTION 8: INDUSTRY CHALLENGES FOR PROXY APPROXIMATION IN OLAP
-----------------------------------------------------------------------

8a. Cold-start for new queries: the online proxy training approach
(BigQuery-style) requires a sample to be labeled by an LLM before the proxy
can be deployed. For a brand-new ad hoc query on a 1B-row table, the cold-
start cost is: draw sample (~1,000 rows) -> call LLM for labels -> train LR
-> then run proxy on all remaining rows. The paper shows this is still vastly
cheaper than running LLM on all rows, but the cold-start adds latency for the
first execution of a query.

8b. Proxy staleness: for offline pre-trained proxies, data distribution drift
invalidates the proxy model. The paper acknowledges this: "periodic retraining
on the latest data to avoid performance degradation." OLAP datasets are often
bulk-appended (new partitions); a proxy trained on Q1 data may not generalize
to Q4 if the data distribution shifts. No automated retraining trigger is
documented.

8c. Generalization across data slices: a proxy trained on a full-table sample
may perform poorly when applied to a WHERE-filtered slice (e.g., "among records
from Germany, classify by sentiment"). The SIGMOD '26 paper flags this as an
"important consideration" that needs careful monitoring and validation.

8d. The 60-70% accuracy floor for hard tasks: proxy models underperform on
tasks requiring multi-step reasoning, world knowledge, or nuanced judgment.
The FEVER fact-verification dataset (relative accuracy 0.917) and the Emotion
classification dataset (0.901) represent the harder end of the spectrum in the
paper's benchmarks. Any customer-facing semantic filter with complex or nuanced
predicates should be treated as a proxy-approximation risk case.

8e. Integration complexity in production: the full proxy approximation pipeline
involves: embedding generation (possibly on a large corpus), LLM-labeling of a
sample (external API call), model training (sklearn), model inference at query
time (external call or UDF), and adaptive fallback to LLM when proxy confidence
is low. None of the four OLAP platforms provide a fully integrated, managed
pipeline for this as a product feature (as of mid-2026).

8f. Cost accounting complexity: in a proxy-first architecture, the total cost
has three components: (1) embedding generation cost (amortized over many queries
if embeddings are cached), (2) LLM labeling cost for proxy training (~200 rows
per new query type), (3) proxy inference cost (essentially zero for LR on CPU).
The dominant cost for high-frequency queries is (1); for low-frequency or ad hoc
queries, (2) dominates. Understanding this cost structure requires measuring all
three, not just the per-query LLM cost.


-----------------------------------------------------------------------
## SECTION 9: HYPOTHESIS (NOT LITERATURE-BACKED -- FLAGGING EXPLICITLY)
-----------------------------------------------------------------------

9a. Snowflake's AI_FILTER "built-in performance optimization" is likely an
internal proxy approximation or model cascade. The documentation describes
"adaptive routing and context-aware rewriting" with "60% lower token usage."
This description matches the proxy approach: route simple cases to a lighter
model, fall back to the full LLM for harder cases. This is my inference from
the documentation language; Snowflake has not published the implementation.

9b. For this program's purposes, BigQuery is the most experimentally accessible
platform for implementing and benchmarking proxy approximation, because: (1)
the SIGMOD '26 paper was implemented there, providing a direct reference
implementation, (2) BigQuery's AI.IF provides a direct LLM baseline to compare
against, (3) BigQuery's serverless model means no cluster provisioning is needed
for the SQL execution layer.

9c. The performance advantage of proxy approximation over traditional ANN-only
retrieval for semantic classification tasks (not similarity search) is likely
to be preserved when using LM Studio or OpenRouter embeddings instead of Vertex
AI Gecko, provided the embedding model quality is comparable. The paper found
that embedding quality matters (Section 5.6), but the dominant proxy model
(LR on embeddings) is not highly sensitive to the exact embedding dimensionality
within the 256-1024 range tested. This is a testable hypothesis.


-----------------------------------------------------------------------
## SECTION 10: OPEN QUESTIONS
-----------------------------------------------------------------------

(a) How much does embedding quality (model tier) affect proxy accuracy?
The paper tested Gecko (text-embedding-005) as primary and studied other
models in Section 5.6. It found that model quality matters but simpler models
still produce usable proxies. Whether an LM Studio local embedding model
(e.g., nomic-embed-text at 768 dims) produces proxies with comparable relative
accuracy to Gecko is not established in public literature.

(b) What is the minimum corpus size below which the proxy approach's
online training overhead makes it worse than direct LLM invocation?
The paper amortizes training cost over millions of rows. For a 10K-row OLAP
table, the economics may reverse. This threshold is not quantified in the paper.

(c) For the semantic ranking case (AI.RANK), the paper reports that ranking
also reduces to a classification task using embedding vectors. However, the
cross-attention reranker (Vertex AI Rank API) is used for harder ranking
tasks. Whether an OpenRouter-accessible cross-attention reranker provides
comparable quality is untested.

(d) What is the practical throughput limit for Snowflake Cortex Search at
10M+ rows (below the 100M cap)? Independent benchmarks of Cortex Search
latency and QPS at scale were not found; only Snowflake's own claims.

(e) The SIGMOD '26 paper is the single peer-reviewed benchmark for proxy
approximation in production OLAP. All other papers in this area benchmark
on <1K rows. This is an empirical gap: no independent reproduction of the
329x / 728x results was found.


-----------------------------------------------------------------------
## SECTION 11: EXPERIMENT DIRECTIONS (testable with Python/SQL/cloud stack)
-----------------------------------------------------------------------

Program stack constraint: Python + SQL; LM Studio (local) or OpenRouter
(cloud) for embedding and LLM; Terraform/Docker for provisioning; Spark only
if volume demands it.

Direction A -- BigQuery proxy approximation replication (highest research value)

  Setup:
  - Use BigQuery's AI.IF as the LLM baseline for a semantic filter query
    (e.g., product review sentiment, text from a public BigQuery dataset).
  - Build the proxy pipeline manually in Python:
      (i) Embed corpus text via OpenRouter embedding model (or LM Studio
          local model), load ARRAY<FLOAT64> into BigQuery.
      (ii) Sample ~200-500 rows, label with AI.IF (BigQuery baseline) or
           equivalently with OpenRouter LLM.
      (iii) Train sklearn LogisticRegression(class_weight='balanced') on
            the labeled sample's embeddings.
      (iv) Apply classifier to full corpus via Python batch inference.
  - Measure: accuracy vs. AI.IF baseline, total cost vs. AI.IF-only.
  - Compare: on-the-fly embedding vs. pre-computed embedding cost.

  Feasibility: High. Requires BigQuery project (serverless, no cluster
  provisioning), OpenRouter API key, Python. All SQL + Python glue. The
  SIGMOD '26 paper provides the reference methodology.

  Key question answered: Does the proxy approach reproduce with a non-Vertex-AI
  embedding model (OpenRouter vs. Gecko)?

Direction B -- Snowflake AI_FILTER vs. external proxy pipeline cost comparison

  Setup:
  - Run the same semantic filter task on a Snowflake table using AI_FILTER
    (Cortex managed LLM). Measure cost and latency at 10K, 100K, 1M rows.
  - Build the same manual proxy pipeline as Direction A but on Snowflake:
    embeddings via AI_EMBED or external LM Studio, LR classifier in Python,
    apply via Python batch inference or Snowflake Python UDF.
  - Measure: cost at each scale tier, accuracy vs. AI_FILTER baseline.

  Feasibility: High. Snowflake trial account available; Python connector for
  Snowflake is standard. Snowflake Python UDF for proxy inference is
  straightforward.

  Key question answered: Does Snowflake's internal AI_FILTER optimization
  match the savings of an explicit proxy pipeline?

Direction C -- BigQuery TreeAH batch scoring for bulk classification

  Setup:
  - Benchmark VECTOR_SEARCH with TreeAH index for a bulk scoring workload:
    given a "query set" of semantic predicates (represented as embeddings),
    find the top-K matching rows in a corpus for each predicate.
  - Compare TreeAH vs. IVF vs. brute-force (ML.DISTANCE) at corpus sizes
    of 1M, 10M rows. Measure recall@K, p50/p95 query latency, cost per
    1K-query batch.

  Feasibility: High (serverless BigQuery, no provisioning). Exposes the
  ANN-only path's performance ceiling, setting context for how much the
  proxy approach adds on top.

Direction D -- Snowflake Cortex Search latency and recall benchmark

  Setup:
  - Build a Cortex Search service on a test corpus (50K-1M rows).
  - Measure: query latency (p50, p95), recall@K vs. brute-force
    VECTOR_COSINE_SIMILARITY baseline for the same embedding model,
    cost per 1K queries at different TARGET_LAG settings.

  Feasibility: Moderate. Requires Snowflake account with Cortex enabled.
  No external infrastructure needed. Stack-compatible.

  Flag: Snowflake charges for EMBED_TEXT tokens at index time (each document
  embedded once per update); query cost structure is separate. The total cost
  model for Cortex Search is more complex than BigQuery's.


-----------------------------------------------------------------------
## SECTION 12: LOCKED DECISIONS AND KEY TAKEAWAYS
-----------------------------------------------------------------------

Decision 1 -- BigQuery is the most experimentally well-grounded OLAP platform
for proxy approximation, with the SIGMOD '26 paper (arXiv:2603.15970)
providing the direct reference implementation and benchmark. Any experiment
designed to replicate or extend this result should target BigQuery first.

Decision 2 -- Snowflake has a parallel AI_FILTER semantic operator but no
published proxy approximation implementation. Snowflake's internal optimization
claim (2-10x speedup, 60% token reduction) is a vendor black-box; it should
be treated as unverified until independently benchmarked.

Decision 3 -- Redshift and Azure Synapse are not viable first-class targets for
proxy approximation experiments due to the absence of native semantic filter SQL
operators. Any work on those platforms requires building the full semantic
operator layer from scratch in external code, making them architecturally
unsuitable for meaningful comparison with BigQuery/Snowflake's built-in
AI.IF / AI_FILTER operators.

Decision 4 -- The proxy approximation approach's core pipeline is:
  embed corpus -> sample -> LLM-label sample -> train LR -> apply LR at scale
  -> fall back to LLM when LR confidence is low.
This pipeline is platform-agnostic and can be implemented with Python + SQL
on any of the four platforms, but the economic justification (amortization over
millions of rows, avoiding per-row LLM cost) is strongest where a native LLM
semantic SQL operator exists to measure against (BigQuery, Snowflake).

Decision 5 -- The provider constraint (LM Studio / OpenRouter, not Vertex AI)
means the embedded quality comparison between a local or OpenRouter embedding
model and Vertex AI Gecko is an empirical unknown for this program. This is
the program's specific research frontier relative to the SIGMOD '26 paper.


-----------------------------------------------------------------------
## REFERENCES
-----------------------------------------------------------------------

[P] Chung et al. (Google Cloud), "100x Cost & Latency Reduction: Performance
    Analysis of AI Query Approximation using Lightweight Proxy Models"
    arXiv:2603.15970v6, SIGMOD '26
    https://arxiv.org/abs/2603.15970

[GBQ-VS] queryplane.com, "BigQuery Vector Search in Practice" (practitioner,
    corroborated by Google docs)
    https://queryplane.com/blog/bigquery-vector-search-in-practice

[GBQ-STORY] Google Cloud Blog, "The story of BigQuery vector search"
    https://cloud.google.com/blog/products/data-analytics/the-story-of-bigquery-vector-search

[GBQ-TREEAH] Google Cloud Blog, "New BigQuery TreeAH index optimized for
    large query batches"
    https://cloud.google.com/blog/products/data-analytics/introducing-scann-in-bigquery-vector-search-for-large-query-batches

[GBQ-OLAP] theaivibe.org, "Vector Indexes in OLAP Engines: 2025 Is Where
    Search Ate Analytics"
    https://theaivibe.org/blog/vector-indexes-in-olap-engines-search-ate-analytics

[GBQ-REF] BigQuery operators reference (AI.IF, AI.SCORE, AI.CLASSIFY etc.)
    https://docs.cloud.google.com/bigquery/docs/reference/standard-sql/operators

[GBQ-ALLOYDB] AlloyDB AI functions overview (ai.if, ai.rank, ai.generate)
    https://docs.cloud.google.com/alloydb/docs/ai/ai-query-engine-landing

[SF-AISQL-GA] Snowflake, "Nov 04, 2025: Cortex AI Functions (GA)"
    https://docs.snowflake.com/en/release-notes/2025/other/2025-11-04-cortex-aisql-operators-ga

[SF-AISQL-BLOG] Snowflake Blog, "Cortex AISQL: Reimagining SQL into AI Query
    Language"
    https://www.snowflake.com/en/blog/ai-sql-query-language/

[SF-AIFILTER] Snowflake Docs, "AI_FILTER"
    https://docs.snowflake.com/en/sql-reference/functions/ai_filter

[SF-VEC-DOCS] Snowflake Docs, "Vector data types"
    https://docs.snowflake.com/en/en/sql-reference/data-types-vector

[SF-EMBED-DOCS] Snowflake Docs, "AI_EMBED"
    https://docs.snowflake.com/en/en/sql-reference/functions/ai_embed

[SF-EMBED-GUIDE] Snowflake Docs, "Vector Embeddings"
    https://docs.snowflake.com/en/user-guide/snowflake-cortex/vector-embeddings

[SF-CS-OVERVIEW] Snowflake Docs, "Cortex Search Overview"
    https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/cortex-search-overview

[SF-CS-MULTI] Snowflake Docs, "Cortex Search multi-indexing (Preview)"
    https://docs.snowflake.com/en/release-notes/2025/other/2025-12-16-cortex-search-multi-index-preview

[RS] research-notes/t_7f188f7b-redshift-semantic-querying.md (prior task)

[AZ] research-notes/t_66c2feb4-azure-synapse-semantic-querying-lms.md (prior task)

[LOTUS] Patel et al. 2024, "LOTUS: Enabling semantic queries with LLMs over
    tables of unstructured and structured data." arXiv:2407.11418
    https://arxiv.org/abs/2407.11418

[UQE] Dai et al. 2024, "Universal Query Engine (UQE)" -- cited in Chung et al.
    (embedding-based sample proxy model for semantic filtering)
