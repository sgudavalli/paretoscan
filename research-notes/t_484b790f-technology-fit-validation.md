# Technology Fit Validation: Which Database Systems Actually Need Proxy Approximation for Semantic Querying?

Task: t_484b790f — Validate technology fit: which database systems actually need
proxy approximation for semantic querying, and why.

Primary reference for proxy approximation technique: arxiv 2603.15970,
"100x Cost and Latency Reduction: Performance Analysis of AI Query Approximation
using Lightweight Proxy Models" (Google, 2025/2026). Full technique documentation
in t_f2ce8e1a-proxy-approximation-methodology.md.

Database research base: PostgreSQL (t_9fe0b568), MySQL/MariaDB (t_6f5097bc),
Amazon Redshift (t_7f188f7b), AWS Athena (t_4e7a5728), Azure Synapse
(t_66c2feb4), Microsoft Fabric (t_52851042), plus synthesis across all
categories (t_c7b3fb35-proxy-approximation-synthesis.md, on branch
proxyapproximation/t_c7b3fb35-synthesize-proxy-approximation-research).

All findings are marked:
  ESTABLISHED  -- grounded in research notes, cited sources, or the paper
  ACTIVE-RESEARCH -- directional but contested or limited coverage
  HYPOTHESIS   -- my reasoning, not a cited result


---

## 0. How Proxy Approximation Works (Summary for Context)

Before assessing fit, it is critical to understand precisely what proxy
approximation does and does not do:

WHAT IT IS (ESTABLISHED, from arxiv 2603.15970):
  Proxy approximation is a technique for replacing per-row LLM inference calls
  inside a SQL-integrated database with a cheap, pre-trained logistic regression
  classifier. It is triggered when a query uses an LLM-integrated operator (e.g.
  AI.IF, AI.RANK -- operators that call an LLM on every row of a table to
  classify or rank those rows). The pipeline:
  1. Sample a small subset of rows (200-1000).
  2. Call the LLM only on those rows to generate training labels.
  3. Train a logistic regression on (embedding vector, LLM label) pairs.
  4. If the proxy meets a quality threshold (within 10 F1 points of LLM), deploy
     it to classify ALL remaining rows without any further LLM calls.
  5. If it does not meet the threshold, fall back to LLM on all rows.

WHAT IT IS NOT:
  - Not a vector similarity search technique (it is not about storing or querying
    embeddings for nearest-neighbor retrieval)
  - Not a replacement for embeddings as a retrieval mechanism (it uses embeddings
    as feature vectors for classification, not for ANN search)
  - Not a technique for NL-to-SQL translation
  - Not relevant to databases that lack any form of LLM-in-SQL integration

THE KEY PREREQUISITE: proxy approximation requires that the database is capable
of, or intended to support, calling an LLM per-row inside a SQL query. Without
that prerequisite, proxy approximation has no cost to reduce and no role to play.

This prerequisite is the central lens for technology fit assessment.


---

## 1. The Central Question: Which Systems Have (or Need) LLM-in-SQL?

Proxy approximation's value proposition is: "LLM-per-row SQL queries are very
expensive; we can replace most LLM calls with a cheap proxy while preserving
near-LLM accuracy." That proposition only matters when:

  Condition A: The system supports or will support per-row LLM calls in SQL.
  Condition B: The table size is large enough that calling LLM on every row
               is unacceptably expensive (paper's break-even: ~10K rows for
               pre-computed embeddings; ~1M rows for on-the-fly embeddings).
  Condition C: The semantic operation is reducible to classification (AI.IF,
               AI.RANK over a dense relevant set). Generative output
               (summarization, extraction, translation) cannot be proxied.

If Condition A is false, proxy approximation is irrelevant to that system.
If Condition B is false, direct LLM calls are cheap enough that the
overhead of proxy training is not worth it.
If Condition C is false, the proxy cannot be trained.

The assessment below applies these three conditions to each database category.


---

## 2. Database Category Assessment

### 2.1 PostgreSQL (OLTP / general-purpose relational)

Fit verdict: STRONG fit for proxy approximation

ESTABLISHED basis:
  PostgreSQL's semantic querying story (t_9fe0b568) is well-characterized.
  The path to per-row LLM calls in PostgreSQL SQL exists via:
  - pgai (unmaintained as of Feb 2026, but the pattern it established -- a
    Postgres function that HTTP-calls an LLM endpoint per row -- is reproducible
    via the Crunchy Data HTTP extension pattern)
  - Direct UDF pattern: a PL/Python or PL/pgSQL function calling an external
    LLM API (LM Studio or OpenRouter) per row, invocable from SELECT statements

  Practitioner pain point (ESTABLISHED): The per-row LLM call pattern in
  PostgreSQL is well-known and the cost problem is well-documented. Engineering
  teams using LLMs in analytical queries over large Postgres tables face exactly
  the bottleneck proxy approximation addresses: each row costs an LLM inference,
  making full-table semantic classification prohibitive.

  Condition A check: YES. PostgreSQL can call LLMs per row via UDFs; this is an
  established pattern (Crunchy Data docs confirm it; pgai implemented it).
  Condition B check: YES for tables with > 10K text-rich rows (product catalogs,
  customer feedback, document stores). PostgreSQL is used heavily for such
  workloads.
  Condition C check: YES for classification tasks -- sentiment tagging, topic
  classification, content moderation labels. Generative tasks (summarization,
  open-ended extraction) do not qualify.

  Gap: PostgreSQL has pgvector for vector similarity search (well-established,
  benchmarked), which gives it native embedding storage. This means
  pre-computing and storing embeddings (the key optimization for proxy
  approximation cost savings) is natively feasible in PostgreSQL via VECTOR
  columns and standard SQL -- no additional infrastructure required.

  Opportunity: PostgreSQL's large practitioner base and frequent use as an
  OLTP store with analytical queries makes it a strong target. The gap between
  "LLM call per row in a WHERE clause" and "cheap proxy classification" is
  exactly what practitioners face when trying to build in-database semantic
  filters on large text tables.

Why not an external vector DB instead: For pure retrieval workloads
  (find the K most similar items to this query), pgvector HNSW already handles
  that. Proxy approximation fills a different use case: applying a SEMANTIC
  CONDITION to all rows in a table during a SQL query (e.g. SELECT * FROM
  reviews WHERE sentiment_positive = TRUE, where sentiment_positive is
  determined per-row by an LLM). These are different operations; proxy
  approximation does not compete with ANN search, it complements it.

Recommendation: DEEP DIVE target. PostgreSQL is the most accessible system
  for testing proxy approximation within the locked stack (Docker + Python +
  pgvector). It has the prerequisite LLM-in-SQL capability, large enough
  workloads to make cost reduction material, and native embedding storage.


### 2.2 MySQL Community 9.x / MariaDB 11.8 (OLTP)

Fit verdict: CONDITIONAL fit for proxy approximation

ESTABLISHED basis (from t_6f5097bc):
  MySQL 9.x Community has a VECTOR type but no distance functions or ANN index.
  MariaDB 11.8 has native HNSW, which is the self-hosted equivalent of pgvector.

  The same per-row LLM call pattern from PostgreSQL is implementable in
  MySQL/MariaDB via:
  - Stored functions or UDFs calling an external LLM API
  - Python application layer emitting per-row LLM calls before inserting
    results back into the database

  Condition A check: YES (via external Python glue), but more friction than
    PostgreSQL because MySQL's extension model is weaker (no PL/Python equivalent
    without plugins; UDF authoring requires C compilation).
  Condition B check: YES for MariaDB (has vector column storage); PARTIAL for
    MySQL Community (no ANN index -- embeddings must be Python-side, so
    pre-computing and storing embeddings has limited benefit without an
    in-database distance operator).
  Condition C check: Same as PostgreSQL -- classification tasks qualify.

  Key distinction from PostgreSQL: MariaDB 11.8 has native HNSW and VECTOR type,
  making it a near-equivalent to pgvector for the embedding storage optimization.
  MySQL Community 9.x does not -- the embedding must be used Python-side.

  Practitioner pain point: This is a LIGHTER pain point than PostgreSQL because
  MySQL/MariaDB is used heavily for OLTP workloads with smaller text columns, not
  the large text corpus workloads (product reviews, documents) where per-row
  LLM calls become expensive. However, MySQL HeatWave (the managed cloud version)
  already includes in-database ML/AI operators (ML_RAG, NL_SQL) -- which
  represents EXACTLY the kind of LLM-in-SQL use case where proxy approximation
  would apply.

  MySQL HeatWave specifically: HeatWave's ML_RAG function performs per-row
  semantic operations at query time. The paper's technique is directly applicable
  here -- if HeatWave supports a cost-reduction mechanism for high-frequency ML
  operator calls. However, HeatWave is a managed cloud service with its own
  proprietary optimization stack, and it is unclear whether a custom proxy
  training pipeline can be inserted into HeatWave's query execution path. This
  would require architectural investigation that goes beyond what the existing
  research notes cover.

Recommendation: LIGHTER SCAN for MySQL Community/MariaDB (similar technique
  to PostgreSQL but smaller practitioner base for the specific LLM-in-SQL
  use case, and more friction in the UDF path). MariaDB 11.8 with its native
  HNSW is a better target than MySQL Community for the embedding storage
  optimization. MySQL HeatWave is a HYPOTHESIS target -- it has the right
  use case but controlled infrastructure constraints.


### 2.3 Amazon Redshift (OLAP / Data Warehouse)

Fit verdict: POOR fit for proxy approximation (but for a specific reason)

ESTABLISHED basis (from t_7f188f7b):
  Redshift has no native vector type and no ANN index. Redshift ML + Bedrock
  (CREATE EXTERNAL MODEL, GA October 2024) allows calling an LLM from SQL
  via a SQL function backed by a SageMaker or Bedrock endpoint. This is
  Condition A being met.

  Condition A check: YES. Redshift ML + Bedrock allows per-row LLM calls via
    SQL functions (SELECT llm_fn(text_col) FROM table). This is documented
    and GA as of October 2024.
  Condition B check: YES. Redshift workloads routinely involve tables of
    millions to billions of rows. At that scale, per-row LLM calls would be
    astronomically expensive.
  Condition C check: YES for classification (same as above).

  Why it is a POOR fit despite meeting all conditions:

  (a) The critical optimization for proxy approximation is pre-computing and
      storing embeddings as a column in the database. This enables the proxy
      to skip embedding generation for all but the training sample, delivering
      728x+ cost savings. In Redshift, vectors are stored as SUPER columns
      (JSON arrays) with no native vector type, no distance function, and no
      ANN index. Using the stored embedding as input to a logistic regression
      classifier is feasible (read the array, pass to Python), but the absence
      of a native vector column type means the embedding pre-computation
      optimization is more operationally cumbersome to implement than in
      pgvector-equipped systems.

  (b) Python UDFs in Redshift are being deprecated (execution suspended after
      June 30, 2026 -- already past deadline for new creation as of Oct 2025).
      Lambda UDFs are the required replacement. This adds operational complexity
      to any Python-based proxy inference step.

  (c) Redshift's own recommended architecture for semantic search is the hybrid
      Redshift + OpenSearch pattern (per AWS prescriptive guidance, t_7f188f7b
      section 4) -- i.e., AWS itself says semantic retrieval should live in
      OpenSearch, not inside Redshift SQL. This is a signal that the in-Redshift
      LLM-per-row pattern is not the native practitioner path.

  (d) Amazon Q Generative SQL (the NL-to-SQL product for Redshift) is UI-only
      and not programmatically accessible -- so the NL-to-SQL semantic path is
      not experiment-friendly either.

  Opportunity gap: Redshift DOES have the per-row LLM call capability (Bedrock
  CREATE EXTERNAL MODEL). If practitioners are already using this (calling LLMs
  per row for classification on Redshift tables), proxy approximation would
  directly reduce that cost. The question is whether practitioners are using this
  path at the scale where cost matters, or whether they are following AWS guidance
  and moving semantic work outside Redshift.

HYPOTHESIS: The Redshift ML + Bedrock path for per-row LLM calls is used in
  practice (it is a documented, GA feature), but the embedding storage
  optimization (the key to 700x savings) is more operationally expensive to
  implement on Redshift than on pgvector. The net result is that proxy
  approximation on Redshift would likely deliver the 2-3x "on-the-fly embedding"
  regime savings (because each query must re-generate embeddings without a native
  vector type supporting efficient batch retrieval) rather than the 700x+
  "pre-computed embedding" regime savings.

Recommendation: DEPRIORITIZE as a primary target. The practical barriers
  (no native vector column, Python UDF deprecation, AWS architecture steering
  away from in-Redshift semantic work) make Redshift a poor first target. If
  there is evidence that practitioners are calling Bedrock per-row from Redshift
  at scale, it warrants revisiting -- but the existing research does not surface
  that evidence.


### 2.4 AWS Athena (SQL-on-Hadoop / S3-scan engine)

Fit verdict: DOES NOT APPLY -- proxy approximation is the wrong solution

ESTABLISHED basis (from t_4e7a5728):
  Athena has no vector column type, no distance functions, no ANN index, and
  no mechanism for storing or calling LLMs per-row inside SQL queries. It is
  a serverless S3 scan engine executing Presto/Trino SQL. The primary and
  AWS-endorsed semantic path for Athena is NL-to-SQL: translate a natural
  language question into SQL, execute it normally.

  Condition A check: NO. Athena cannot invoke LLMs per row inside a SQL query.
    There is no UDF mechanism for LLM calls, no external model integration
    (unlike Redshift ML), and the architecture (stateless, per-query S3 scan)
    makes persistent model inference impractical.

  Because Condition A is false, proxy approximation has no role here. The
  problem proxy approximation solves -- "expensive LLM calls per row in SQL" --
  does not exist in Athena.

  What practitioners actually need for Athena semantic querying:
  - NL-to-SQL pipelines with strong Glue catalog metadata enrichment (established
    need, per t_4e7a5728 section 2): practitioners need to ask business questions
    in natural language and get correct Athena SQL. The primary pain point is
    schema complexity, abbreviated column names, and lack of PK/FK metadata --
    not LLM inference cost.
  - External vector retrieval sidecar when unstructured documents live alongside
    structured data (e.g. pgvector in Docker for document retrieval, Athena for
    structured filtering, Python join layer).

  Is there any proxy-approximation-adjacent application for Athena? HYPOTHESIS:
  In an Athena NL-to-SQL pipeline, if the schema has many candidate tables and
  the "table routing" step (which table does this question refer to?) is done
  by calling an LLM for each table in the catalog, that is a classification task
  over a finite set (table names and descriptions). Proxy approximation could in
  principle accelerate that routing step. But this is a one-time decision per
  query, not a per-row operation over millions of rows -- the cost model is
  different and the savings would be minimal. This is a stretch, not a genuine
  fit.

Recommendation: DO NOT PRIORITIZE for proxy approximation research. Athena
  is a solid target for NL-to-SQL research (a separate and well-defined track),
  but it is not a target for proxy approximation at all. Research effort here
  should focus exclusively on NL-to-SQL.


### 2.5 Azure Synapse Analytics (SQL-on-Hadoop / OLAP)

Fit verdict: DOES NOT APPLY for dedicated/serverless pools; WEAK fit for Spark pool

ESTABLISHED basis (from t_66c2feb4):
  Azure Synapse dedicated SQL pool and serverless pool have no VECTOR type, no
  ANN index, and no native LLM-in-SQL capability. Microsoft's investment in
  vector features went to Fabric DW and Azure SQL, not Synapse.

  Condition A check for dedicated/serverless pool: NO. There is no mechanism
    to call an LLM per row inside a Synapse dedicated pool T-SQL query.

  Spark pool (Azure Synapse with Spark): The Spark pool uses SynapseML, which
  provides OpenAIEmbedding (batch embedding generation) and a KNN estimator
  (in-Spark brute-force retrieval). SynapseML does not provide an in-Spark
  LLM-per-row call pattern for classification at query time. However, a PySpark
  UDF could call an LLM API (LM Studio or OpenRouter) per row -- this would work
  but is the application-layer pattern, not in-database SQL.

  Condition A for Spark pool: PARTIAL. A PySpark UDF calling an LLM per row
  technically meets the condition (LLM is called for each row in a distributed
  Spark DataFrame), and proxy approximation's Python pipeline would integrate
  naturally with PySpark. However, this is a Spark workload pattern, not a
  SQL-in-database pattern, and the savings model is different (Spark distributes
  computation; the proxy saves LLM calls regardless of whether it runs in Spark
  or Postgres).

  Microsoft Fabric Data Warehouse: Fabric DW has the VECTOR type and DiskANN
  index (GA/preview rollout). More importantly, Azure SQL's AI_GENERATE_EMBEDDINGS
  and the emerging in-database AI functions (coming to Fabric DW) are the path
  toward per-row LLM calls in T-SQL. This makes Fabric DW a FUTURE candidate
  for proxy approximation -- but the in-database AI functions are still in preview
  and not independently benchmarked.

Recommendation: DEPRIORITIZE Synapse dedicated/serverless (no LLM-in-SQL path).
  Fabric DW is a WATCH target for proxy approximation once the in-database AI
  function surface (AI_GENERATE_EMBEDDINGS, and potentially AI.IF equivalents)
  reaches GA. Current experiments on Fabric should focus on vector search and
  NL-to-SQL rather than proxy approximation.


### 2.6 Microsoft Fabric Eventhouse / KQL (Real-Time Intelligence)

Fit verdict: WEAK / NOT A PRIMARY TARGET

ESTABLISHED basis (from t_52851042):
  Eventhouse's semantic path is: series_cosine_similarity() for parallelized
  brute-force vector similarity. It is a vector retrieval system, not an
  LLM-per-row classification system. The ai_embeddings KQL plugin generates
  embeddings per query (not per row), and slm_embeddings_fl() generates
  embeddings for a batch of rows in the KQL Python sandbox.

  Neither of these patterns constitutes "calling an LLM per row to classify or
  rank rows" -- they are embedding generation (a different operation). Embeddings
  are a feature vector, not a per-row LLM classification.

  Condition A check: NO in the proxy approximation sense. Eventhouse does not
  have a mechanism for calling an LLM per row to produce a classification label
  inside a KQL query. The slm_embeddings_fl() function generates embeddings, not
  classification labels.

  There is a conceptual path: generate embeddings in Eventhouse, then call an
  external LLM UDF on each row. But this is not a native or documented pattern
  in Eventhouse, and KQL does not have the same UDF extensibility as SQL.

Recommendation: NOT A TARGET for proxy approximation. Eventhouse is better
  characterized as a vector retrieval system (brute-force cosine similarity at
  scale) and should be studied in that context rather than as a proxy
  approximation target.


### 2.7 BigQuery and AlloyDB (the paper's actual deployment platforms)

Note: These are the two platforms on which proxy approximation is actually
demonstrated in arxiv 2603.15970. They are not in the current research program's
DB categories (which targeted SQL-on-Hadoop, OLAP, HTAP, OLTP, NoSQL), but
understanding why they are good fits explains what to look for in other systems.

ESTABLISHED (from the paper and t_f2ce8e1a):
  BigQuery (OLAP): Has AI.IF and AI.RANK operators that call an LLM per row in
  SQL. The table sizes in BigQuery analytical workloads (10M+ rows) make per-row
  LLM cost enormous. BigQuery's distributed MPP architecture means the logistic
  regression proxy can be deployed in parallel across distributed query workers.
  This is the prototype environment: ALL three conditions are met optimally.

  AlloyDB (HTAP): Has recurring semantic queries with stable prompts and columns,
  enabling OFFLINE proxy training. AlloyDB's HTAP architecture serves both
  transactional and analytical read patterns, so pre-trained proxies can be
  deployed for high-throughput read paths without training overhead on the
  query critical path.

These two systems define the ideal profile:
  - Large table sizes (10M+ rows) where LLM per-row cost is prohibitive
  - In-database LLM-call support via SQL-integrated AI operators
  - Stable recurring queries suitable for offline proxy training (AlloyDB)
  - OR ad-hoc analytical queries where online training amortizes well (BigQuery)


---

## 3. Use-Case Analysis: Where Do Practitioners Actually Need This?

ESTABLISHED (cross-referencing paper findings with practitioner evidence):

Use case 1 -- Semantic content moderation on large text tables (STRONG fit):
  A practitioner has a reviews table with 10M rows. They want to filter out
  toxic or off-topic content. Today they either: (a) call an LLM per row at
  enormous cost, (b) use a simple keyword filter (missing context-dependent
  toxicity), or (c) build a separate ML pipeline offline. Proxy approximation
  offers a third option: in-SQL semantic filter that calls the LLM on 200 rows
  to train, then classifies the rest with logistic regression. This is directly
  demonstrated in the paper on Toxic Conversations and Amazon Polarity datasets.
  Target systems: PostgreSQL, any system with LLM-in-SQL.

Use case 2 -- Topic classification for analytics pipelines (STRONG fit):
  A data analyst wants to run SQL like:
    SELECT count(*), topic FROM feedback WHERE AI.IF("topic is shipping delay",
    feedback_text) GROUP BY topic;
  Without proxy approximation, this calls the LLM once per row -- $$$. With
  proxy approximation, it calls the LLM on 200 rows (fixed cost) and classifies
  the rest cheaply. Target systems: BigQuery (paper), AlloyDB (paper),
  PostgreSQL (via UDF), Redshift ML (via Bedrock).

Use case 3 -- NL-to-SQL for structured analytical queries (DOES NOT APPLY):
  Users asking natural language questions against structured/tabular databases.
  This is the Athena / Redshift / Synapse NL-to-SQL use case. Proxy
  approximation does not address this -- the bottleneck here is query generation
  accuracy and schema metadata quality, not per-row LLM inference cost.
  Target systems: Athena (NL-to-SQL pipeline), Redshift Q (limited), Fabric
  Data Agent. These are different research tracks.

Use case 4 -- Semantic ranking in analytical search (PARTIAL fit, caveats):
  A product search pipeline needs to rank 500 candidate items by semantic
  relevance to a query. Currently an LLM scores each candidate. With proxy
  approximation, a logistic regression could approximate the LLM ranking.
  BUT: the paper shows this works only when the relevant set is dense (e.g.
  TREC-COVID, where ~493 documents per query are relevant). For standard IR
  (1-5 relevant per query from millions of candidates), the proxy fails to
  learn due to class imbalance, and a cross-attention re-ranker is both
  cheaper AND more accurate than proxy approximation. So this use case is
  narrow: it applies only to rubric-based or LLM-judgment scoring tasks, not
  standard relevance ranking.

Use case 5 -- In-database enrichment (entity tagging, deduplication, sentiment)
  at ETL time (STRONG fit for batch pipelines):
  Large-scale data pipelines (e.g. loading 10M product descriptions into a
  data warehouse and tagging each with category/sentiment) need to call an
  LLM per row during ingestion. Proxy approximation reduces the LLM call count
  from 10M to ~200 (training sample) for any given tag type. This applies to
  any system where Python batch processing runs against the database -- not
  limited to systems with native LLM-in-SQL, because the proxy can run in
  Python and write results back.

  This is a key insight: proxy approximation does NOT require native LLM-in-SQL
  support. The Python pipeline (t_f2ce8e1a, section 12) can run entirely outside
  the database -- generate embeddings, sample rows, call LLM on sample, train
  logistic regression, predict on remaining rows, write results back. This means
  proxy approximation is potentially applicable to ANY database where text columns
  need semantic classification labels attached, regardless of whether the database
  has SQL-integrated LLM operators.


---

## 4. The Hidden Opportunity: Proxy Approximation as a Database-Agnostic Python Pipeline

HYPOTHESIS (my reasoning from the paper's section 4 + the locked stack analysis
in t_f2ce8e1a section 12):

The paper implements proxy approximation as a native BigQuery/AlloyDB feature,
but the underlying pipeline (sample -> LLM label -> train logistic regression ->
predict) is entirely database-agnostic. The database's role is:
  1. Provide the text rows (any SQL SELECT works)
  2. Store the pre-computed embeddings (any column type that can store float arrays)
  3. Receive the predicted labels (any SQL INSERT/UPDATE works)

This means the most important use-case question for this program is NOT
"which database has LLM-in-SQL operators?" but rather:

  "Which database categories are used by practitioners who need to apply
   semantic classification labels to large text tables at low cost?"

Reframed this way, the target landscape changes:

  HIGH VALUE targets (large tables + text content + classification need):
  - PostgreSQL: OLTP stores for e-commerce, content platforms, customer support
    (reviews, feedback, tickets -- all classification workloads at 10M+ rows)
  - Amazon Redshift: data warehouse analytics on aggregated text content (product
    reviews rolled up from OLTP, support ticket summaries, log data with free-text)
  - BigQuery / AlloyDB (the paper's platforms): confirmed by the paper itself

  MEDIUM VALUE targets:
  - MySQL/MariaDB: similar OLTP use cases as PostgreSQL, slightly smaller typical
    table sizes for text workloads
  - Snowflake (not researched yet): similar OLAP role to BigQuery/Redshift but
    with its own LLM integration (Cortex AI functions including ML.CLASSIFY)

  LOW VALUE targets (architectural reasons, not scale):
  - AWS Athena: S3 scan engine; text content in S3 is better handled by the
    external-vector-DB + Athena-filter-join architecture; NL-to-SQL is the
    dominant semantic need
  - Azure Synapse dedicated/serverless: no LLM-in-SQL path, no vector storage,
    actively being migrated to Fabric by Microsoft
  - Fabric Eventhouse: vector retrieval, not classification; different use case


---

## 5. Alternative Solutions: What Are Practitioners Using Today?

ESTABLISHED (cross-referencing t_c7b3fb35 synthesis and individual notes):

For per-row semantic classification on large tables, practitioners today use:

Option A: External ML pipeline (batch, offline):
  Run LLM inference in a Python/Spark job outside the database. Write labels
  back as a new column. This is the most common production pattern for labeling
  large datasets (e.g. sentiment tagging a product review corpus). Cost: full
  LLM inference on all rows. Scalability: good (parallelizable in Spark). Latency:
  offline; labels available after the job runs.
  Proxy approximation vs. this: proxy approximation directly reduces the LLM
  inference cost of this pattern. It is a drop-in acceleration of the offline
  labeling step -- same result, 100-700x fewer LLM calls.

Option B: Traditional fine-tuned classifiers:
  Train a lightweight model (DistilBERT, RoBERTa) on a labeled dataset. No LLM
  at inference time. Cost: training cost (one-time) + labeling cost (human
  annotation or LLM annotation for training data). Scalability: excellent.
  Proxy approximation vs. this: proxy approximation's logistic regression IS a
  lightweight classifier, but it is trained on LLM labels (not human labels) and
  requires no separate fine-tuning infrastructure. The tradeoff: proxy
  approximation is task-specific (per query, per column) and fully automated,
  vs. a fine-tuned model that is broader but requires a labeled dataset and a
  model training step.

Option C: Row-skipping / cascaded inference (LOTUS, BlaQL):
  Use a cheap predictor to skip rows unlikely to match, call LLM only on
  plausible matches. Still incurs LLM cost proportional to the number of positive
  rows. Proxy approximation's LLM cost is fixed at s rows (the training sample)
  regardless of how many positive rows exist -- this is proxy's key advantage
  over row-skipping for dense positive classes.

Option D: Full vector DB with embedding-based retrieval:
  Store embeddings, use ANN search to find similar rows. This is the standard
  vector search pattern (pgvector, Pinecone, etc.). This does NOT replace proxy
  approximation because they solve different problems: vector search finds
  similar documents, proxy approximation applies a semantic classification label
  to all rows in a table. If the use case is "which of these 10M rows are about
  topic X?", a vector DB can retrieve the TOP-K most similar -- but it cannot
  exhaustively classify all rows (which is what SQL-integrated semantic filtering
  requires). Proxy approximation fills that gap.

None of these alternatives fully replaces proxy approximation for the specific
use case of "apply a semantic classification label to all rows in a large table
at SQL query time with near-LLM accuracy and minimal LLM cost." This is a real
gap that proxy approximation uniquely addresses.


---

## 6. Fit/Misfit Summary Table

Database / Category        | Proxy Approx. Fit | Primary Reason | Research Depth Rec
---------------------------|-------------------|----------------|-----------------------
PostgreSQL (OLTP)          | STRONG            | LLM-in-SQL via UDF; large text tables; pgvector for embedding storage | DEEP DIVE
MariaDB 11.8 (OLTP)        | MODERATE          | Same as PG but weaker UDF path; native HNSW helps embedding storage | LIGHTER SCAN
MySQL Community 9.x        | WEAK              | No ANN, no LLM-in-SQL natively; Python-side only; smaller typical table sizes | LIGHT TOUCH
MySQL HeatWave             | HYPOTHESIS        | ML_RAG operators are exact target use case but managed-cloud-only infra | WATCH / FLAG
Amazon Redshift (OLAP)     | POOR              | Condition A met (Bedrock), but no native vector col; Python UDF deprecated; AWS steers away from in-Redshift semantic | DEPRIORITIZE
AWS Athena (SQL-on-Hadoop) | DOES NOT APPLY    | No LLM-in-SQL path; no vector; NL-to-SQL is the semantic path here | SEPARATE TRACK
Azure Synapse (OLAP)       | DOES NOT APPLY    | No LLM-in-SQL, no vector, product in maintenance mode toward Fabric | DEPRIORITIZE
Fabric DW (OLAP/HTAP)      | FUTURE WATCH      | In-DB AI functions coming to GA; DiskANN available; preview only now | WATCH
Fabric Eventhouse (NoSQL)  | DOES NOT APPLY    | Vector retrieval system, not classification; different use case | SEPARATE TRACK
Fabric Cosmos DB (NoSQL)   | WEAK              | DiskANN + BM25 hybrid for retrieval, not per-row LLM classification | NOT A TARGET
BigQuery (OLAP)            | IDEAL (proven)    | Paper's own prototype; all conditions met optimally | (Already proven in literature)
AlloyDB (HTAP)             | IDEAL (proven)    | Paper's other prototype; offline proxy for recurring queries | (Already proven in literature)

Tier 1 (primary proxy approximation targets for this program):
  - PostgreSQL: highest fit, most accessible with locked stack, best-understood

Tier 2 (secondary / conditional targets):
  - MariaDB 11.8: similar to PostgreSQL but worth testing via Docker
  - Any system where batch Python offline labeling is the bottleneck (database-
    agnostic pipeline applies to Redshift, MySQL, and others)

Tier 3 (NL-to-SQL track -- separate from proxy approximation):
  - AWS Athena (NL-to-SQL is the right semantic path, not proxy approximation)
  - Redshift (Amazon Q NL-to-SQL, though limited to UI)
  - Fabric DW (Data Agent NL-to-SQL, Python SDK available)

Tier 4 (deprioritize or do not pursue for proxy approximation):
  - Azure Synapse dedicated/serverless (no path)
  - MySQL Community 9.x (no ANN, weak UDF, limited table sizes)
  - Fabric Eventhouse (different use case)


---

## 7. Is Proxy Approximation Solving a Real Problem?

ESTABLISHED (from paper's benchmarks + cross-referencing practitioner evidence):

Yes -- for the specific use case of applying semantic classification labels
to large text tables at SQL query time using LLM-defined conditions. The problem
is real because:

1. The per-row LLM call pattern is a documented practitioner pattern (pgai,
   Redshift ML + Bedrock, AlloyDB AI operators, BigQuery AI.IF). Practitioners
   ARE doing this; it is not theoretical.

2. The cost is prohibitive at scale. At $0.01-0.10 per 1K tokens for LLM
   inference and 10M rows with ~100 tokens each, a single semantic filter query
   costs $10,000-100,000 in LLM tokens -- which makes ad-hoc analytical queries
   with LLM conditions economically impossible without cost reduction.

3. The alternatives (offline ML pipelines, fine-tuned classifiers) require
   human-labeled training data, ML engineering expertise, and model deployment
   infrastructure that many analytics teams lack. Proxy approximation requires
   only LLM calls (to label 200 rows) and standard Python sklearn -- accessible
   to data scientists without ML engineering.

4. The accuracy is near-LLM (within 10 F1 points in most cases; proxy BEATS
   LLM in 4 of 11 benchmark datasets) -- so practitioners are not making a
   quality tradeoff, just a cost optimization.

HYPOTHESIS (my assessment of practitioner adoption barrier):
  The reason proxy approximation is not more widely adopted is that it requires
  the LLM-in-SQL paradigm to be established first -- practitioners need to be
  building SQL queries that call LLMs per row before they need to optimize those
  calls. The current state is that this paradigm is emerging (BigQuery AI.IF,
  AlloyDB AI operators, Redshift ML + Bedrock) but not yet mainstream. As these
  SQL-integrated LLM operators become more commonly used, the pain point proxy
  approximation addresses will become more acute, and adoption will follow.


---

## 8. Scope Adjustment Recommendations for the Research Pipeline

Based on the above assessment:

Recommendation 1 -- Do NOT equate "semantic querying" with "proxy approximation"
  for all database categories. The two key semantic paths are:
  (a) Vector similarity retrieval (pgvector/ANN) -- relevant to PostgreSQL,
      MariaDB, Fabric DW, Cosmos DB, Redshift (external)
  (b) NL-to-SQL translation -- relevant to Athena, Redshift Q, Fabric Data Agent
  Proxy approximation addresses a third, distinct use case:
  (c) LLM-per-row semantic classification in SQL -- relevant to PostgreSQL,
      BigQuery, AlloyDB, Redshift ML, and emerging platforms
  Conflating (a), (b), (c) leads to wasted experiment design. Each needs its
  own evaluation methodology and target system.

Recommendation 2 -- Prioritize PostgreSQL for proxy approximation experiments.
  It is the most accessible target (Docker + pgvector + Python), has all three
  prerequisite conditions, and the experiment design is directly achievable with
  the locked stack. A Crunchy Data HTTP extension or PL/Python UDF calling
  LM Studio per row is the "LLM baseline"; the proxy pipeline from t_f2ce8e1a
  section 12 is the proxy arm. Compare cost and accuracy on a 100K-1M row text
  corpus.

Recommendation 3 -- Scope Athena as a NL-to-SQL track only, not a proxy
  approximation track. The NL-to-SQL research (t_4e7a5728) is well-scoped.
  Do not invest experiment time attempting proxy approximation on Athena --
  the prerequisite (LLM-in-SQL) does not exist there.

Recommendation 4 -- Scope Synapse as a deprioritized target overall.
  Synapse dedicated/serverless pools have no vector capability and no LLM-in-SQL
  path. If the program has Azure footprint, Fabric DW is the correct target
  (both for vector search and potentially for future proxy approximation when
  AI functions GA). Synapse research should be lightweight or deferred.

Recommendation 5 -- Treat the "database-agnostic Python pipeline" version of
  proxy approximation as a first-class experiment target, separate from
  "native LLM-in-SQL with proxy optimization." The Python pipeline can apply
  to any database category and is directly feasible with the locked stack.
  This expands the applicable target set to include Redshift and MySQL without
  requiring native LLM-in-SQL support in those systems.

Recommendation 6 -- For deep-dive vs. lighter-scan prioritization:
  DEEP DIVE: PostgreSQL proxy approximation (all conditions met, most feasible)
  DEEP DIVE: NL-to-SQL for Athena (well-scoped, separate from proxy)
  LIGHTER SCAN: MariaDB 11.8 proxy approximation (similar to PG, less common)
  LIGHTER SCAN: Redshift database-agnostic Python pipeline
  LIGHT TOUCH: MySQL Community (limited feature surface for this use case)
  WATCH ONLY: Fabric DW (AI functions in preview, revisit at GA)
  DEPRIORITIZE: Azure Synapse (no path for either vector or proxy)
  DEPRIORITIZE: Fabric Eventhouse for proxy (wrong use case; keep for vector)


---

## 9. Settled vs. Contested vs. Open

SETTLED:
  - Proxy approximation requires LLM-in-SQL as a prerequisite -- without it,
    there is no cost to reduce and no role for the technique
  - Athena and Azure Synapse dedicated/serverless are NOT proxy approximation
    targets (no prerequisite condition is met)
  - PostgreSQL is the strongest target in the researched set (all conditions met,
    most accessible stack, pgvector for embedding storage)
  - The database-agnostic Python pipeline version of proxy approximation extends
    applicability beyond LLM-in-SQL systems to any system with text columns and
    a batch labeling need
  - NL-to-SQL and proxy approximation are separate research tracks with
    different target systems, different experiment designs, and different
    evaluation methodologies

CONTESTED / ACTIVE RESEARCH:
  - Whether Redshift ML + Bedrock (per-row LLM calls via SQL) is widely used in
    practice at a scale where proxy approximation's cost savings would matter
    (the product exists GA since Oct 2024 but practitioner adoption is unknown)
  - Whether MySQL HeatWave's ML_RAG operators are a genuine proxy approximation
    use case (the operators exist but the managed-cloud-only constraint limits
    experiment feasibility)
  - Fabric DW's in-database AI functions: currently preview, not independently
    benchmarked; could become a strong proxy approximation target at GA

OPEN:
  - Snowflake (not researched in this program): Cortex AI functions including
    ML.CLASSIFY represent a potential proxy approximation target similar to
    BigQuery AI.IF; Snowflake's scale and OLAP role make this a high-value
    unknown
  - HTAP systems not researched (TiDB, SingleStore, CockroachDB): the paper's
    AlloyDB deployment (HTAP) shows offline proxy is particularly valuable for
    recurring queries in HTAP systems; these systems may have similar LLM-in-SQL
    capabilities worth assessing
  - MongoDB and other NoSQL document stores: not assessed in terms of per-row
    LLM classification use cases; document stores often hold the unstructured text
    that is the target of semantic classification, but their LLM integration paths
    are not yet researched


---

## 10. Primary Sources

arxiv 2603.15970 — "100x Cost and Latency Reduction: Performance Analysis of AI
  Query Approximation using Lightweight Proxy Models" (Google, 2025/2026)
  URL: https://arxiv.org/abs/2603.15970
  Status: arXiv preprint; benchmarks on peer-reviewed datasets; not independently
  reproduced by third parties as of research date.

Prior research notes (this program, all in research-notes/ on main branch):
  t_f2ce8e1a — Proxy approximation methodology (primary technique reference)
  t_9fe0b568 — PostgreSQL/pgvector semantic querying
  t_6f5097bc — MySQL/MariaDB semantic querying
  t_7f188f7b — Amazon Redshift semantic querying
  t_4e7a5728 — AWS Athena semantic querying
  t_66c2feb4 — Azure Synapse semantic querying
  t_52851042 — Microsoft Fabric semantic querying
  t_c7b3fb35 — Cross-category synthesis (on branch proxyapproximation/t_c7b3fb35-...)
  t_10987cd2 — LLM inference patterns and embedding strategies (on branch
               proxyapproximation/t_10987cd2-...)
  t_fb8b119d — SQL-on-Hadoop proxy approximation (Athena/Presto/Trino)
               (on branch proxyapproximation/t_fb8b119d-...)
  t_8deb1ef0 — OLAP/Data Warehouse proxy approximation (BigQuery/Redshift/Snowflake)
               (on branch proxyapproximation/t_8deb1ef0-...)
