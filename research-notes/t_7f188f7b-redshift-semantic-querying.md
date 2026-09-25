# Semantic Querying in Amazon Redshift via LM-Produced Embeddings

Task: t_7f188f7b -- Research semantic querying capabilities using language models
within Amazon Redshift.

Scope: "semantic querying" means retrieving/ranking rows by meaning/intent using
LM-produced vector representations rather than exact keyword matching, and using
LMs inside the query path (NL-to-SQL, in-database LLM inference). Findings are
grouped established / active-research / hypothesis / open-question per the
program's workflow. LM/embedding provider policy for any experiment built from
this doc: LM Studio (local) or OpenRouter (cloud); if the experiment specifically
requires AWS-side embedding generation, Amazon Bedrock Titan Embeddings is a viable
alternative already in the AWS ecosystem.

-----------------------------------------------------------------------
## The core constraint: Redshift has no native vector type or ANN index
-----------------------------------------------------------------------

As of mid-2024 (confirmed by AWS re:Post community article dated 07/2024 [1]),
Amazon Redshift does not provide a first-party vector column type or approximate
nearest-neighbor (ANN) index (HNSW, IVFFlat, or equivalent). This is a
fundamental architectural difference from PostgreSQL + pgvector, ClickHouse
vector_similarity, or purpose-built vector databases.

This constraint means every semantic similarity path through Redshift requires
either:

  (a) A brute-force SQL workaround storing vectors as SUPER (JSON array) and
      computing similarity inline via SQL unnesting, or
  (b) Offloading the ANN retrieval entirely to a co-deployed specialist system
      (e.g., OpenSearch Service, pgvector on RDS/Aurora) and joining the IDs
      back to Redshift.

This is not a research gap -- it is a documented product gap. There is no
indication from AWS roadmap disclosures (public re:Invent 2023/2024 sessions
reviewed) that native vector indexing is coming to Redshift in the near term.

Source: [1] AWS re:Post, "Vector Search with Amazon Redshift" (07/2024)
  https://repost.aws/articles/ARPoweQIN2ROOXZiJAtSQvkQ/vector-search-with-amazon-redshift


-----------------------------------------------------------------------
## 1. Established technique: SQL-based brute-force similarity + K-Means clustering
-----------------------------------------------------------------------

The primary community-documented approach for in-Redshift vector search (as of
mid-2024) stores embeddings in a SUPER column (Redshift's semi-structured JSON
type) and computes cosine similarity by unnesting vectors element-wise via PartiQL.

### 1a. Embedding generation (batch)

AWS Bedrock's batch invocation API (CreateModelInvocationJob) is used to embed
large corpora because Bedrock's real-time API has per-invocation quotas. The
workflow is:

  1. Export text to S3 in JSONL format.
  2. Submit a Bedrock batch embedding job (e.g., amazon.titan-embed-text-v2:0,
     which supports 256/512/1024-dimension output).
  3. Load the resulting embedding JSON back into a Redshift SUPER column via
     COPY from S3.

Source: [1]

### 1b. Brute-force cosine similarity in SQL

Cosine similarity is computed by unnesting two SUPER arrays and re-aggregating:

  select
    sum(av::float * bv::float)
    / SQRT(sum(av::float * av::float) * sum(bv::float * bv::float)) as similarity
  from reviews_embeddings a,
       a."modelOutput".embedding as av at avi,
       reviews_embeddings b,
       b."modelOutput".embedding as bv at bvi
  where avi = bvi
    and a."recordId" = '<query_id>'
    and b."recordId" = '<target_id>'

This is a full cross-join: O(N) per query, where N is the number of stored vectors.
The AWS re:Post author notes that a Lambda UDF implementing cosine similarity via
numpy is more readable but the above SQL approach was measurably more performant
in their testing (no independent benchmark numbers provided -- treat as anecdotal).

Source: [1]

### 1c. K-Means pre-clustering to reduce effective search space

The same article documents a community pattern where K-Means clusters (using
Redshift ML's built-in K-Means algorithm, trained via SageMaker Autopilot) are
applied to the embedding corpus:

  - Training creates <table>_kmeans (centroids) and <table>_kmeans_clusters
    (membership mapping).
  - At query time: embed the search string -> find nearest centroid -> search
    only that cluster's members.
  - Example: ~1M vectors, 100 clusters of 1000 each. Query touches 100 centroids
    + 1000 cluster members = 1100 comparisons instead of 1M. The author claims
    this is ~100x fewer comparisons (O(sqrt(N)) in the balanced case).

This is NOT an ANN index in the classical sense -- it is K-Means IVF (inverted
file) partitioning reimplemented in SQL stored procedures. Key limitations:

  - K-Means must be periodically retrained as data grows; there is no incremental
    update path for the clusters.
  - If data is not uniformly distributed in embedding space, clusters will be
    unbalanced and recall degrades in dense regions.
  - The Redshift stored-procedure implementation adds latency overhead vs. a
    native index scan.
  - No independent recall/QPS benchmark exists for this approach; the article is
    an engineering walkthrough without controlled numbers.

Established takeaway: In-Redshift similarity search is feasible for moderate-scale
corpora (low millions of rows) using the SUPER+SQL pattern with K-Means pruning.
For query latency and recall quality, this approach should be benchmarked against
a purpose-built vector service; there is no independent head-to-head published.


-----------------------------------------------------------------------
## 2. Established technique: Redshift ML + Amazon Bedrock for LLM inference in SQL
-----------------------------------------------------------------------

Two distinct Redshift-ML integration paths exist for bringing LMs into the query
path. Both are generally available as of late 2024.

### 2a. Remote BYOM via SageMaker JumpStart (LLM inference)

Redshift ML supports "Bring Your Own Model" for remote inference against SageMaker
endpoints. SUPER data type support for both input and output was added, enabling
LLMs (Falcon, Llama 3, etc.) deployed via SageMaker JumpStart to be called from
SQL:

  CREATE MODEL falcon_7b_llm
  FUNCTION falcon_7b_llm(super)
  RETURNS super
  SAGEMAKER '<endpoint-name>'
  IAM_ROLE default
  SETTINGS (MAX_BATCH_SIZE 1);

Once created, the model is callable as a SQL function:

  SELECT review,
         falcon_7b_llm(udf_prompt_eng(review)) AS sentiment
  FROM sample_reviews;

Use cases demonstrated by AWS: sentiment analysis, text summarization, data
standardization/enrichment, language translation, named entity recognition.

Sources:
[2] AWS Big Data Blog, "Large Language Models for sentiment analysis with Amazon
    Redshift ML (Preview)" --
    https://aws.amazon.com/blogs/big-data/large-language-models-for-sentiment-analysis-with-amazon-redshift-ml-preview/
[3] AWS Big Data Blog, "Enrich, standardize, and translate streaming data in
    Amazon Redshift with generative AI" --
    https://aws.amazon.com/blogs/big-data/enrich-standardize-and-translate-streaming-data-in-amazon-redshift-with-generative-ai/

### 2b. Redshift ML + Amazon Bedrock (CREATE EXTERNAL MODEL, GA October 2024)

A newer, simpler path announced October 30, 2024: CREATE EXTERNAL MODEL points
directly at a Bedrock model ID without requiring SageMaker endpoint provisioning:

  CREATE EXTERNAL MODEL claude_model
  FUNCTION invoke_claude(varchar)
  RETURNS varchar
  MODEL_TYPE BEDROCK
  SETTINGS (
    MODEL_ID 'anthropic.claude-v2',
    REQUEST_TYPE 'UNIFIED'
  )
  IAM_ROLE default;

Supported models: Anthropic Claude (all Claude variants available in Bedrock),
Amazon Titan, Llama 2, Mistral AI.

Key operational note: Bedrock charges standard token-based pricing; there is no
extra Redshift charge for model invocation beyond that. Billing goes to the
Bedrock line item.

Source: [4] AWS What's New, "Amazon Redshift integration with Amazon Bedrock for
    generative AI" (October 30, 2024) --
    https://aws.amazon.com/about-aws/whats-new/2024/10/amazon-redshift-integration-bedrock-generative-ai

### 2c. Embedding generation via Bedrock for semantic retrieval

The Bedrock integration is documented for generative/NLP tasks (summarization,
translation, classification). There is no documented Redshift-native path for
calling a Bedrock *embedding* model (e.g., Titan Embeddings V2) directly from a
SQL SELECT to generate a query vector at runtime -- at least not via CREATE
EXTERNAL MODEL alone.

The current community pattern ([1]) uses a Lambda UDF to wrap a Bedrock embedding
call: when a search query arrives at runtime, the Lambda function calls Bedrock's
InvokeModel API for the query string and returns the embedding as JSON. That JSON
is then used in the SQL-based cosine similarity computation.

This is important for experiment design: on-the-fly query embedding at runtime is
feasible but adds Lambda invocation latency on the critical path of every user
query. Batch pre-embedding of the corpus is well-supported; real-time single-query
embedding is an external call.

-----------------------------------------------------------------------
## 3. Established technique: Amazon Q Generative SQL (NL-to-SQL path)
-----------------------------------------------------------------------

Amazon Q Generative SQL for Amazon Redshift reached general availability in
September 2024 (GA announced September 16, 2024 [5]). This is the NL-to-SQL
integration within the Redshift Query Editor v2 and SageMaker Unified Studio.

How it works (documented by AWS [6]):
  - User submits a natural language question in the Query Editor chat pane.
  - Amazon Q retrieves schema metadata the user has access to (respects RBAC
    -- tables/columns the user cannot access are excluded).
  - A search algorithm selects the most relevant schema context.
  - The user's question + schema context is sent to an LLM (via Amazon Bedrock)
    to generate SQL.
  - The generated SQL is returned for user review before execution.

Accuracy improvement levers:
  - Query history: Q can be granted access to user or account-level query history
    to inform generation.
  - Custom context: Admin-uploaded JSON file providing table descriptions, column
    descriptions, PK/FK definitions, topic exclusions, table inclusion/exclusion
    lists. This is the primary lever for improving accuracy on non-obvious
    schema naming (e.g., column "sls_r1_2024" described as "US sales data 2024").

Key limitations for experimentation:
  - Amazon Q Generative SQL is a UI-integrated product feature, not an API. There
    is no documented programmatic endpoint for calling it from Python code,
    making it difficult to benchmark systematically in a Python/SQL stack.
  - AWS states "your queries, data, and schemas are not used to train generative
    AI FMs" -- relevant for data privacy assessment.
  - No independent accuracy benchmark (e.g., BIRD, Spider) for Amazon Q
    Generative SQL was found in the literature search. AWS mentioned 85,000
    queries executed in preview, but published no precision/recall numbers.

Source:
[5] AWS What's New, "Amazon Q generative SQL for Amazon Redshift GA" (Sep 2024)
    https://aws.amazon.com/about-aws/whats-new/2024/09/amazon-q-generative-sql-amazon-redshift
[6] AWS Big Data Blog, "Write queries faster with Amazon Q generative SQL" --
    https://aws.amazon.com/blogs/big-data/write-queries-faster-with-amazon-q-generative-sql-for-amazon-redshift
[7] AWS Big Data Blog, "Secure generative SQL with Amazon Q" --
    https://aws.amazon.com/blogs/big-data/secure-generative-sql-with-amazon-q


-----------------------------------------------------------------------
## 4. Active research direction: Hybrid Redshift + OpenSearch architecture
-----------------------------------------------------------------------

AWS's own architecture guidance for RAG and semantic search against analytical
data consistently recommends a hybrid pattern: Redshift holds structured/analytical
data, OpenSearch Service (or OpenSearch Serverless) handles vector embedding
storage and ANN retrieval. Orchestration is done by a Python layer (LangChain,
custom boto3 code, or a SageMaker Notebook).

Pattern documented in [8]:
  1. Structured data (stock prices, financials) lives in Redshift Serverless.
  2. Unstructured data (filings, transcripts) is chunked, embedded via Amazon
     Titan, and indexed in OpenSearch (with HNSW or IVF/PQ indexes).
  3. A ReAct-style LLM agent (Claude on Bedrock) decides whether a user question
     is best answered by SQL (Redshift path) or by semantic search (OpenSearch).
     If SQL, it generates and validates the query. If semantic, it embeds the
     question and runs a vector search in OpenSearch.
  4. Results from both paths are combined into a Bedrock prompt for final response
     generation.

This is an established integration pattern (AWS blog, reproducible), not academic
peer-reviewed research. Its main advantage is that it uses purpose-built tools for
each workload -- Redshift for complex SQL analytics, OpenSearch for ANN-indexed
semantic retrieval -- rather than forcing Redshift to do both.

OpenSearch's vector capabilities for reference:
  - HNSW and IVF/PQ indexes (via k-NN plugin).
  - Neural Search plugin: automatic text-to-vector via a configured Bedrock or
    SageMaker model -- can transform text queries to embeddings inside a search
    pipeline without client-side embedding code.
  - Up to 16,000 dimensions (Lucene engine caps at 1,024).
  - Hybrid search (BM25 keyword + vector similarity, RRF fusion).
  - Scales to billions of vectors (AWS claims, no independent citation found).

Source:
[8] AWS Big Data Blog, "Build a decentralized semantic search engine on
    heterogeneous data stores using autonomous agents" (May 2024) --
    https://aws.amazon.com/blogs/big-data/build-a-decentralized-semantic-search-engine-on-heterogeneous-data-stores-using-autonomous-agents/


-----------------------------------------------------------------------
## 5. Critical operational note: Python UDF end of life
-----------------------------------------------------------------------

This directly affects any existing vector search implementations that used Python
UDFs for cosine similarity or embedding calls.

Timeline (confirmed, AWS documentation [9]):
  - October 30, 2025: New Python UDF creation blocked (already past as of Sep 2026).
  - June 30, 2026: Execution of existing Python UDFs suspended.

Any experiment or production pattern that uses Python UDFs for similarity
computation or on-the-fly embedding must be migrated to Lambda UDFs before
June 30, 2026. Lambda UDFs are functionally equivalent for this use case (they
run Python and support numpy/scipy) and have performance advantages: Lambda
compute runs independently of Redshift query resources, and Redshift batches
multiple rows into a single Lambda invocation to reduce overhead.

Practical implication: if you build a vector similarity pipeline in Redshift
today, use Lambda UDFs from the start, not Python UDFs.

Source:
[9] AWS Big Data Blog, "Amazon Redshift Python UDFs will reach end of support
    after June 30, 2026" (June 2025) --
    https://aws.amazon.com/blogs/big-data/amazon-redshift-python-user-defined-functions-will-reach-end-of-support-after-june-30-2026/
AWS Docs, Behavior changes: https://docs.aws.amazon.com/redshift/latest/mgmt/behavior-changes.html


-----------------------------------------------------------------------
## 6. Open questions / genuinely unsettled
-----------------------------------------------------------------------

(a) Recall/QPS of the SQL + K-Means approach at scale: The community article [1]
    reports ~100x fewer comparisons with K-Means pruning on 1M vectors, but
    provides no recall measurement. Whether this translates to acceptable recall
    (>90%) for typical embedding distributions is untested in public literature.
    This is the most important empirical unknown for the "keep it in Redshift"
    path.

(b) Query latency for runtime embedding via Lambda UDF: The round-trip cost is
    the Lambda cold start + Bedrock InvokeModel latency + Redshift similarity
    computation. No benchmark for this full pipeline in the literature. With
    provisioned concurrency and a warm Lambda container, Bedrock Titan Embeddings
    V2 online latency should be in the 50-200ms range (hypothesis, not measured).

(c) Whether Redshift will add a native vector type: No public roadmap confirmation
    found. The absence is notable given that RDS/Aurora (pgvector), DocumentDB,
    DynamoDB, and MemoryDB all now have native vector search. Hypothesis: Redshift
    may follow, but the data warehousing columnar architecture makes ANN index
    design non-trivial.

(d) Amazon Q Generative SQL accuracy on complex schemas: AWS published no external
    benchmark numbers. The NL2SQL research community (BIRD, Spider 2.0) has
    benchmarks showing frontier LLMs reach 60-80% on these evaluations for complex
    multi-table queries. Whether Amazon Q's RAG-over-schema approach closes this
    gap on real-world Redshift schemas is unknown without hands-on testing.


-----------------------------------------------------------------------
## Experiment directions (testable with Python/SQL/AWS stack)
-----------------------------------------------------------------------

The program stack is Python + SQL, with Terraform/Docker for provisioning and
boto3 for AWS service calls. All three directions below fit that constraint.

Direction A -- In-Redshift similarity with K-Means (recall/performance benchmark)

  Setup:
  - Redshift Serverless workgroup (or existing cluster).
  - Embed a medium-scale text corpus (e.g., 50K-500K rows) using Bedrock batch
    invocation (amazon.titan-embed-text-v2:0, 1024 dims), load into SUPER column.
  - Train K-Means clusters via Redshift ML (CREATE MODEL, K-Means algorithm).
  - Implement the sp_vector_search stored procedure from [1].

  Measure:
  - Recall@K (K=10, 50) vs. brute-force baseline for representative query sets.
  - Query latency (p50, p95) for brute-force vs. K-Means-pruned search.
  - Ingestion cost (S3 + Bedrock batch) per 100K rows.

  Feasibility: Moderate. Requires Redshift cluster with ML enabled, IAM role for
  Bedrock, S3 bucket. No additional infrastructure beyond a standard Redshift
  Serverless setup. Stack-compatible.

  Limitation flag: K-Means retraining when data grows is a manual step; no
  automated incremental index update path in Redshift.

Direction B -- Redshift ML + Bedrock NLP inference benchmark

  Setup:
  - CREATE EXTERNAL MODEL pointing at anthropic.claude-3-haiku (lowest cost)
    or amazon.titan-text-lite-v1.
  - Apply model function over a text column (e.g., product reviews) for:
      (i)  Semantic classification (topic tagging)
      (ii) Embedding generation (if a Bedrock embedding model is supported
           through this path -- needs verification; may require Lambda UDF instead)

  Measure:
  - Throughput (rows/second) for LLM inference via SQL function.
  - Cost per 1K inferences at different model sizes.
  - Latency distribution (is Redshift batching calls efficiently?).

  Feasibility: High. CREATE EXTERNAL MODEL with Bedrock is fully documented and
  GA since October 2024. Requires only IAM role update. Stack-compatible.

Direction C -- Hybrid Redshift + OpenSearch semantic query pipeline

  Setup:
  - Redshift holds structured metadata (product catalog, customer data).
  - OpenSearch Serverless collection holds text embeddings (via Neural Search plugin
    with a Bedrock Titan model configured in an ingest pipeline).
  - Python orchestration layer (boto3 + opensearch-py) runs the two-leg query:
      leg 1: ANN search in OpenSearch for candidate IDs
      leg 2: Redshift SQL query filtered on those IDs for structured enrichment.

  Measure:
  - End-to-end query latency (combined semantic + structured retrieval).
  - Recall quality vs. brute-force Redshift-only baseline.
  - Operational complexity (two data stores to maintain in sync).

  Feasibility: Moderate-high. Adds OpenSearch Serverless as a second service, but
  this is a fully managed, serverless option (no cluster sizing needed). Stack-
  compatible; Terraform can provision the OpenSearch collection.


-----------------------------------------------------------------------
## Summary of key takeaways for data engineer handoff
-----------------------------------------------------------------------

1. Redshift has no native vector index. Any similarity-at-scale path requires
   a workaround (K-Means SQL) or offloading to OpenSearch/pgvector.

2. The "keep it in Redshift" approach (SQL + K-Means) is documented but has no
   published recall benchmark. Recall is the key unknown to measure.

3. Redshift ML + Bedrock (CREATE EXTERNAL MODEL) is the production path for
   LLM-in-SQL inference as of October 2024. Use Lambda UDFs (not Python UDFs)
   for any custom vector compute code -- Python UDFs are being deprecated.

4. Amazon Q Generative SQL is the NL-to-SQL product. It is UI-only, not
   programmatic -- it cannot be benchmarked via Python scripts without
   scraping the Query Editor, which makes systematic accuracy measurement
   difficult.

5. For production-quality ANN semantic search over large Redshift datasets,
   AWS's own architectural guidance is to use a hybrid Redshift + OpenSearch
   pattern, not to force vector indexing into Redshift.

6. The recommended starting experiment for this program is Direction A
   (in-Redshift K-Means recall benchmark) to establish whether the single-
   service path is viable, followed by Direction C (hybrid) as the likely
   more performant alternative.


-----------------------------------------------------------------------
## References
-----------------------------------------------------------------------

[1] AWS re:Post, "Vector Search with Amazon Redshift" (07/2024)
    https://repost.aws/articles/ARPoweQIN2ROOXZiJAtSQvkQ/vector-search-with-amazon-redshift

[2] AWS Big Data Blog, "Large Language Models for sentiment analysis with Amazon
    Redshift ML"
    https://aws.amazon.com/blogs/big-data/large-language-models-for-sentiment-analysis-with-amazon-redshift-ml-preview/

[3] AWS Big Data Blog, "Enrich, standardize, and translate streaming data in
    Amazon Redshift with generative AI"
    https://aws.amazon.com/blogs/big-data/enrich-standardize-and-translate-streaming-data-in-amazon-redshift-with-generative-ai/

[4] AWS What's New, "Amazon Redshift integration with Amazon Bedrock" (Oct 2024)
    https://aws.amazon.com/about-aws/whats-new/2024/10/amazon-redshift-integration-bedrock-generative-ai

[5] AWS What's New, "Amazon Q generative SQL for Amazon Redshift GA" (Sep 2024)
    https://aws.amazon.com/about-aws/whats-new/2024/09/amazon-q-generative-sql-amazon-redshift

[6] AWS Big Data Blog, "Write queries faster with Amazon Q generative SQL"
    https://aws.amazon.com/blogs/big-data/write-queries-faster-with-amazon-q-generative-sql-for-amazon-redshift

[7] AWS Big Data Blog, "Secure generative SQL with Amazon Q"
    https://aws.amazon.com/blogs/big-data/secure-generative-sql-with-amazon-q

[8] AWS Big Data Blog, "Build a decentralized semantic search engine on
    heterogeneous data stores using autonomous agents" (May 2024)
    https://aws.amazon.com/blogs/big-data/build-a-decentralized-semantic-search-engine-on-heterogeneous-data-stores-using-autonomous-agents/

[9] AWS Big Data Blog, "Amazon Redshift Python UDFs end of support after June 30, 2026"
    https://aws.amazon.com/blogs/big-data/amazon-redshift-python-user-defined-functions-will-reach-end-of-support-after-june-30-2026/

[10] AWS Docs, CREATE EXTERNAL MODEL
    https://docs.aws.amazon.com/redshift/latest/dg/r_create_external_model.html

[11] AWS Docs, Amazon Redshift ML (machine learning overview)
    https://docs.aws.amazon.com/redshift/latest/dg/machine_learning.html

[12] AWS Docs, Scalar Lambda UDFs
    https://docs.aws.amazon.com/redshift/latest/dg/udf-creating-a-lambda-sql-udf.html

[13] arxiv, "A Survey of NL2SQL with Large Language Models" (2408.05109, 2024)
    https://arxiv.org/html/2408.05109v3
    (General NL2SQL state of art; not Redshift-specific but provides baseline
    accuracy context for NL-to-SQL systems)
