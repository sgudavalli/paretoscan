# Semantic Querying in AWS Athena via Language Models

Task: t_4e7a5728 — Research semantic querying capabilities using language models
within AWS Athena.

Scope note: "semantic querying" here means retrieving/ranking data by
meaning/intent using LM-produced representations, as opposed to exact SQL
syntax/keyword matching. The adjacent question of using LMs *inside* the query
path itself (NL-to-SQL, schema-grounded generation) is directly relevant here
because — as established below — it is the *primary* viable path for Athena,
not a secondary one. LM/embedding provider policy for any experiment built from
this doc: LM Studio (local) or OpenRouter (cloud) only — no Ollama, no raw
provider SDKs.

---

## Hard architectural constraint: Athena has no native vector support

This must be understood before any other finding.

AWS Athena is a serverless SQL query engine that runs Presto/Trino-style SQL
against data stored in Amazon S3, with schema managed by the AWS Glue Data
Catalog. It has no vector column type, no ANN index type, no cosine/L2/inner-
product operators, and no mechanism for storing or querying floating-point
embeddings natively.

This is not a gap that will be closed by a minor version bump or an extension
(unlike PostgreSQL, which gained pgvector as a loadable extension). Athena's
architecture is fundamentally an S3 scan engine with SQL: adding a vector index
would require a fundamentally different storage and indexing model.

Confirmed by:
- AWS repost.aws community answer enumerating AWS-native vector databases (RDS/
  Aurora/pgvector, OpenSearch, Neptune Analytics, DocumentDB, MemoryDB,
  DynamoDB) — Athena is conspicuously absent from this list [1]
- tecracer engineering blog (2024) explicitly: "Amazon Athena, being a
  serverless service, makes it suitable for our solution. It currently does not
  support querying vectors" [2]
- Athena Federated Query connector for OpenSearch (which does have k-NN)
  documents that it does NOT map `knn_vector` fields — a GitHub issue
  (awslabs/aws-athena-query-federation #3315) opened to request this is still
  unresolved; as a workaround, the issue suggests manually converting knn_vector
  to multi-valued float, which loses the vector semantics entirely [3]

Takeaway: any architecture for semantic querying *using* Athena must either (a)
do the semantic retrieval *outside* Athena and use Athena only as the downstream
structured query engine, or (b) use a workaround (see §3 below) that sacrifices
both accuracy and performance versus a real vector index.

Sources:
[1] AWS repost.aws, "Native Vector Database" — https://repost.aws/questions/QUXY1kopVgQWe5Cp6ngHCp5A/native-vector-database
[2] tecracer blog, "Building a low cost serverless RAG solution" (Franck Awounang Nekdem, 2024) — https://www.tecracer.com/blog/2024/08/building-a-low-cost-serverless-retrieval-augmented-generation-rag-solution.html
[3] GitHub awslabs/aws-athena-query-federation issue #3315, "[FEATURE] OpenSearch type support - knn_vector" — https://github.com/awslabs/aws-athena-query-federation/issues/3315


## 1. Established technique: NL-to-SQL as the primary semantic query path for Athena

The dominant, AWS-endorsed, and most practically viable way to enable
"querying by intent" against Athena data is natural language to SQL
(NL-to-SQL / text-to-SQL): an LLM translates a plain-language question into a
valid Athena SQL query, which is then executed normally.

This is established in the sense that AWS has published multiple reference
architectures, a public GitHub sample repo, and blog posts with working code
demonstrating this pattern. It is NOT established as having well-characterized
accuracy in the way pgvector benchmarks are — accuracy is highly schema- and
metadata-quality-dependent (see §2).

The canonical Athena NL-to-SQL pipeline has these components:

  (a) Schema/metadata context extraction: query Athena's `information_schema`
      (or the AWS Glue SDK) to retrieve table names, column names, types, and
      comments; construct a prompt-ready schema representation (CREATE TABLE
      DDL strings are the most widely recommended format because LLMs were
      trained on them heavily [4]).

  (b) Schema routing (for many-table data lakes): when the catalog has many
      tables, embedding the schema for all tables in every prompt is too
      expensive and degrades generation quality. Two approaches are used:
      - RAG over schema: embed DDL representations of each table/domain chunk
        and retrieve relevant tables by vector similarity against the user
        question (demonstrated in AWS blog Feb 2024 [5]).
      - Dynamic schema discovery via `information_schema`: query Athena
        directly for schema at generation time, filtered by LLM-determined
        domain/table; this is simpler and never stale, recommended when table
        count is manageable (AWS blog Dec 2024 [6]).

  (c) SQL generation: the LLM receives the schema context + user question and
      generates a SQL string targeting Athena's Presto/Trino dialect.

  (d) Self-correction loop: the generated SQL is submitted to Athena; if Athena
      returns a syntax or execution error, that error message is fed back to the
      LLM as additional context and the LLM generates a corrected query. AWS
      describes this error-feedback loop as having "negligible cost compared to
      the value delivered" [5]. This loop typically runs 1–2 iterations; more
      suggests deeper schema/prompt problems rather than LLM deficiency.

AWS also published (August 2025) an MCP server for Athena via the awslabs/mcp
repo (PR #722), exposing eight read-only Athena tools as MCP tools: execute_query,
get_query_results, list_databases, list_tables, get_table_metadata, list_work_groups,
get_work_group, list_data_catalogs. This is an emerging integration surface that
lets an LLM agent interact with Athena directly via the Model Context Protocol,
with built-in SQL parsing validation to enforce read-only operations [7].

Sources:
[4] Dave Thibault (AWS Sr. Solutions Architect), "Best practices for text-to-SQL
    use cases with LLMs" — https://builder.aws.com/content/2oRFLQEJj1RWA8OumcGD9lNv7JY/best-practices-for-text-to-sql-use-cases-with-llms
    (one team reported 100% on 30+ test cases after DDL-based schema representation;
    this is anecdotal/internal, not an independently verified benchmark result)
[5] AWS blog, "Build a robust text-to-SQL solution generating complex queries,
    self-correcting, and querying diverse data sources" (Feb 2024) —
    https://aws.amazon.com/blogs/machine-learning/build-a-robust-text-to-sql-solution-generating-complex-queries-self-correcting-and-querying-diverse-data-sources/
[6] AWS blog, "Dynamic text-to-SQL for enterprise workloads with Amazon Bedrock
    Agents" (Dec 2024) —
    https://aws.amazon.com/blogs/machine-learning/dynamic-text-to-sql-for-enterprise-workloads-with-amazon-bedrock-agents
[7] awslabs/mcp GitHub, RFC #720 and PR #722, "Athena MCP server" (merged Aug 19, 2025) —
    https://github.com/awslabs/mcp/issues/720


## 2. Established technique: metadata enrichment as the primary accuracy lever for NL-to-SQL on Athena

This is consistently the most cited finding across multiple AWS blog posts and
is the single biggest practical lever for text-to-SQL accuracy on Athena — more
important than model choice in many cases.

AWS Glue Data Catalog is the metadata store Athena uses. By default it stores
table names, column names, and column types — which is insufficient for accurate
SQL generation in most business data lakes where column names are abbreviated,
partition columns are non-obvious, and value enumerations matter.

Enrichments that demonstrably improve generation accuracy (established via
worked examples in AWS blog [8]):

  - Column descriptions (COMMENT fields in DDL or Glue table params): explain
    what a column means in business terms, especially for abbreviations and
    domain-specific codes. The blog demonstrates direct failure cases (wrong
    filter values, wrong table joins) that correct after adding descriptions.

  - Enumerated column values: for categorical columns (e.g. status codes,
    department codes) providing the list of valid values and their meanings
    prevents the LLM from hallucinating literal values in WHERE clauses.

  - Partition column descriptions with value ranges: Athena queries without
    partition filters scan the full table and cost proportionally. Telling the
    LLM that `dt` is a daily partition in format `YYYY-MM-DD` and the range is
    `2023-01-01` to `2025-09-24` enables it to write partition-pruning WHERE
    clauses. The prompt should also include an explicit instruction like "for
    tables with partitions, always filter on the relevant partition column."

  - Primary/foreign key relationships: Glue does not natively store PK/FK
    constraints. AWS blog [8] recommends encoding them as custom Glue table-
    level parameters, then extracting them via Glue SDK when building the prompt.

  - Query examples: including 1–3 worked question→SQL pairs for each domain in
    the prompt (few-shot) is a widely recommended practice that improves join
    correctness and aggregation patterns.

Sources:
[8] AWS Big Data Blog, "Enriching metadata for accurate text-to-SQL generation
    for Amazon Athena" —
    https://aws.amazon.com/blogs/big-data/enriching-metadata-for-accurate-text-to-sql-generation-for-amazon-athena/
    (working examples demonstrating accuracy changes with/without enriched metadata;
    AWS blog — reproducible by construction, though no independent benchmark was found)


## 3. Workaround (active experimentation, not recommended for production): LSH-based approximate vector search inside Athena SQL

A tecracer blog post (2024) [2] demonstrates a workaround that approximates
nearest-neighbor vector search entirely within Athena SQL, without any external
vector database:

  1. Pre-compute embeddings for each document/row outside Athena (Python).
  2. Apply a binarization step: for each embedding dimension, threshold at zero;
     values >= 0 become 1, values < 0 become 0. Store the resulting bit string
     as a string or array column in S3/Athena.
  3. At query time, binarize the query embedding the same way, then compute
     Hamming distance between the query bit string and all stored bit strings
     using string similarity functions available in Athena SQL.
  4. Return rows with Hamming similarity above a threshold as approximate
     nearest neighbors.

The blog notes this is Locality-Sensitive Hashing (LSH) — a valid approximate
nearest-neighbor technique with theoretical grounding (Indyk & Motwani, 1998;
Datar et al. 2004 for cosine-space LSH; the specific bit-sampling construction
used here dates to the simhash family). The core claim — that Hamming similarity
of binarized embeddings approximates cosine similarity — is an established
theoretical result, not a speculation.

Limitations explicitly acknowledged by the author:
  - Every query is a full table scan (no index possible in Athena). This means
    latency and cost grow linearly with corpus size. At small scale this is fine;
    at large scale it becomes expensive quickly.
  - Very low concurrency ceiling (Athena has query concurrency limits).
  - The author concluded the better alternative is SQLite with sqlite-vss in a
    Lambda function for the actual vector similarity step, using Athena only for
    structured data access [9].

This approach is characterized here as "active experimentation / workaround"
rather than "established" because: (a) no independent benchmark comparing LSH-
in-Athena accuracy against a real vector index on the same corpus was found;
(b) the binarization step is lossy and its recall behavior is embedding-model-
and corpus-dependent; (c) the author of the primary reference ultimately
abandoned it in favor of SQLite. It is useful to understand for cost/simplicity
tradeoffs at small scale but should not be the default architecture choice.

Sources:
[2] tecracer blog, "Building a low cost serverless RAG solution" (2024) — (same as above)
[9] tecracer blog, "Embedded Embeddings Database: Building a low cost serverless
    RAG solution" (Oct 2024) —
    https://www.tecracer.com/blog/2024/10/embedded-embeddings-database-building-a-low-cost-serverless-rag-solution.html


## 4. Established architecture: external vector DB + Athena as the structured query layer

The clean production-grade architecture for semantic querying *involving* Athena
uses two separate systems:

  - An external vector database handles embedding storage, ANN index, and
    similarity queries (e.g. Amazon OpenSearch with k-NN, pgvector on Aurora
    Postgres, Amazon MemoryDB, Qdrant, etc.).
  - Athena handles structured SQL queries over the S3 data lake.
  - An application layer joins semantic results (document IDs, entity IDs) with
    structured Athena data by issuing a second Athena query filtered by those
    IDs.

This is NOT a federated SQL join — Athena's OpenSearch connector does not
support knn_vector type (§0 constraint), so there is no single SQL statement
that spans both vector similarity and Athena structured data. The join happens
at the Python application layer.

AWS prescriptive guidance [10] documents this pattern explicitly: Athena sits in
the "structured data" leg of an agentic AI architecture alongside OpenSearch
Serverless (for semantic vector search via the Neptune/GraphRAG toolkit). The
agentic layer routes queries to the appropriate system. This is an AWS-official
architectural recommendation, though it requires significantly more infrastructure
than a minimal setup.

For the program's locked stack (SQL + Python + Docker for infra), the viable
form of this pattern is:

  - Run pgvector in a Docker Postgres container for semantic retrieval (as
    researched in task t_9fe0b568).
  - Use Athena (via boto3 + Python) for structured S3-backed queries.
  - Python application code does the join: run vector similarity in Postgres,
    collect matching IDs, generate a `WHERE id IN (...)` Athena query.

This is fully feasible with the locked stack. It doesn't require any new
infrastructure beyond what's in the prior Postgres research.

Sources:
[10] AWS Prescriptive Guidance, "Data Layer" for semantic layer agentic AI —
    https://docs.aws.amazon.com/prescriptive-guidance/latest/semantic-layer-agentic-ai-ontology-reasoning-virtual-knowledge-graph/data-layer.html


## 5. Active research direction: NL-to-SQL accuracy — the unsettled benchmark picture

NL-to-SQL accuracy for Athena (or any SQL engine) is not a solved problem.
Academic benchmarks provide useful context but don't directly measure Athena-
specific performance:

- Spider (a widely-used benchmark) sees higher accuracy (87% execution accuracy
  for SuperSQL, a 2024 arXiv system [18 in prior task t_9fe0b568 research]) than
  BIRD (62.66% for the same system), which is itself a harder, more "realistic"
  benchmark. Even 87% on Spider is misleading for production data lake use cases
  because Spider schemas are clean, normalized, and well-documented — unlike
  typical enterprise Glue catalogs.

- Spider 2.0 (a 2024–2025 benchmark explicitly targeting enterprise warehouse
  SQL including Athena/BigQuery/Snowflake dialects) is significantly harder.
  Frontier models reportedly underperform on it relative to simpler math
  benchmarks. No specific published results for Athena dialect specifically were
  found in this research pass; this is a gap worth tracking.

- AWS internal benchmarks: one AWS Sr. Solutions Architect blog post [4] reports
  100% accuracy across 30+ customer test cases using DDL-based schema
  representation with Claude 3 Haiku. This is a practitioner anecdote on a
  specific customer dataset, not a reproducible published benchmark. It should be
  read as directionally encouraging, not a field-level accuracy claim.

Athena-specific failure modes to anticipate in any NL-to-SQL experiment:

  - Presto/Trino SQL dialect quirks: date_diff, date_trunc, timestamp casting,
    and ARRAY handling differ from ANSI SQL and from other dialects LLMs were
    heavily trained on (PostgreSQL, MySQL, SQLite). LLMs often generate SQL that
    is syntactically plausible but runs differently or fails in Athena.
  - Partition pruning absence: without explicit metadata enrichment, LLMs often
    omit partition filters, causing expensive full table scans.
  - Schema ambiguity: abbreviated column names without descriptions cause wrong
    table/column selection.
  - Missing PK/FK: without relationship encoding, multi-table queries often
    produce cartesian products or wrong join conditions.

The self-correction loop (§1d) catches dialect and syntax errors via Athena's
error messages, but cannot fix wrong-semantic queries (where the SQL is valid but
answers a different question). Self-correction is a partial mitigation, not a
correctness guarantee.

Sources: See §1 sources; no new primary sources specific to this sub-section
beyond what is cited above.


## 6. Active research direction: Athena MCP as an LLM agent integration surface

The awslabs/mcp Athena MCP server (merged August 2025) [7] is the most recent
and potentially lowest-friction integration pattern: rather than building a
bespoke NL-to-SQL pipeline with custom prompt engineering, the MCP server
exposes Athena's capabilities as typed tool calls that any MCP-compatible LLM
agent can call natively.

The agent can:
  - Call `list_tables` / `get_table_metadata` to discover schema dynamically
  - Call `execute_query` with an LLM-generated SQL string
  - Handle errors and retry with corrected SQL

This is architecturally equivalent to the self-correction loop in §1 but
implemented at the MCP protocol layer rather than in custom Python glue code.
The benefit is standardization and reusability; the cost is a dependency on
MCP-capable model serving infrastructure.

This is "active research direction" because: (a) the server was merged in August
2025 — very recent; (b) no independent benchmark of agent accuracy using the MCP
server vs. bespoke pipelines was found; (c) the LM Studio and OpenRouter
endpoints the program uses may or may not support MCP natively (this needs
checking before betting on this integration path).

Sources:
[7] awslabs/mcp, issue #720 and PR #722 — (same as above)


## 7. My own hypothesis (not literature-backed — flagging explicitly)

For this program's locked stack (LM Studio local / OpenRouter cloud, Python +
SQL glue), I expect the highest-value experiment is NOT attempting vector
similarity inside Athena (§3 workaround) but rather:

  (a) A direct NL-to-SQL pipeline where the "semantic" step is schema matching
      (finding the right tables and columns from a natural-language question) and
      the SQL step executes on Athena normally. The primary variable to test is
      metadata enrichment quality — comparing bare Glue catalog metadata vs.
      enriched metadata (column descriptions, sample values, partition hints).

  (b) A hybrid architecture where a locally-running pgvector (Docker) handles
      semantic retrieval over document corpus, and Athena handles structured
      queries over tabular S3 data, joined at the Python layer.

Both are within the locked stack's reach. The LSH-in-Athena workaround (§3) is
interesting as a baseline but not worth the engineering effort as a primary path.
This is my inference, not a cited result.


## 8. Concrete, testable experiment candidates for the program's roles

All scoped to the locked stack: Python + SQL + LM Studio local / OpenRouter
cloud, Docker for Postgres/pgvector, boto3 for Athena. No Ollama, no raw
provider SDKs.

### 8.1 NL-to-SQL pipeline for Athena: metadata quality ablation

- What: build a minimal NL-to-SQL pipeline (Glue SDK → schema extraction →
  LM Studio or OpenRouter LLM → SQL → Athena execution → error loop). Run the
  same question set against (a) bare Glue catalog metadata and (b) manually
  enriched metadata (column descriptions, sample categorical values, partition
  hints added to Glue table comments).
- Measure: execution accuracy (correct answer rate) on a hand-labeled 20–30
  question set against a test Athena database (can be a small public dataset
  crawled into Glue/S3). SQL dialect error rate as a secondary metric.
- Compare against: a simple keyword-match baseline (existing Athena full-text
  approaches don't exist natively, so keyword search over column names/values
  in Glue catalog descriptions is the baseline, or just random selection).
- Infra ask: boto3, an Athena workgroup, a small Glue database (S3 bucket +
  Glue crawler over a public dataset like IMDB or TPC-H subset), Python. Low
  infra overhead. AWS credits needed for Athena scans.

### 8.2 Self-correction loop: how many iterations, and what error types it fixes

- What: within the §8.1 setup, log how many correction iterations each query
  requires, which error types trigger correction (dialect errors vs. schema
  errors vs. ambiguity errors), and whether the correction succeeds.
- Measure: correction iteration count, error type distribution, final accuracy
  vs. first-attempt accuracy. This directly tests the claim in §1 that the loop
  is cheap and effective.
- Why it matters: without this data, it's impossible to set a correct iteration
  cap (running 5 iterations on a semantically-wrong query wastes tokens/time
  with no benefit).

### 8.3 Hybrid: pgvector semantic retrieval + Athena structured query at Python join layer

- What: build a small two-system pipeline where (a) a document corpus is indexed
  in pgvector (Docker Postgres, LM Studio local embedding model), (b) structured
  tabular data is in Athena (S3/Glue), and (c) Python code runs a vector
  similarity query → collects matched document IDs → passes to Athena as a
  `WHERE id IN (...)` filter query → returns joined results.
- Measure: end-to-end latency, recall@k on the semantic step (vs. exact keyword
  match baseline), and whether the Athena filtering step introduces meaningful
  additional latency.
- This is the primary production-grade architecture (§4) and worth validating
  to understand the latency profile of the join step specifically.
- Infra ask: Docker Postgres (pgvector), boto3 + Athena workgroup (existing).
  Manageable with the locked stack.

### 8.4 (lower priority, flag infra cost): LSH-in-Athena baseline for accuracy comparison

- What: implement the tecracer LSH approach (§3) on the same corpus as §8.3's
  pgvector index. Compare recall@k for both approaches at the same k.
- Why: to quantify how much accuracy is lost by the LSH workaround vs. a real
  vector index, not just accept the theoretical argument. This gives the Data
  Scientist a concrete number to cite when deciding whether LSH-in-Athena is
  good enough for a cost-sensitive use case.
- Infra ask: same as §8.3 (Athena + S3 already set up). Primary cost is
  Athena data scan cost per query, which scales with corpus size — keep corpus
  small (< 100K documents) to bound costs.
- This is lower priority because the prior research (tecracer) already provides
  strong directional evidence that recall will be materially worse; the main
  question is whether the magnitude of degradation is acceptable for the
  program's specific use case.


## Summary table

| # | Topic | Status | Feeds experiment |
|---|-------|--------|-----------------|
| 0 | Athena has no native vector support | established hard constraint | all |
| 1 | NL-to-SQL as primary semantic path | established (tooling); accuracy unsettled | 8.1, 8.2 |
| 2 | Glue metadata enrichment as accuracy lever | established (AWS reference implementations) | 8.1 |
| 3 | LSH workaround for approximate NN inside Athena SQL | active experimentation; limited viability | 8.4 |
| 4 | External vector DB + Athena structured query join | established architecture (AWS prescriptive guidance) | 8.3 |
| 5 | NL-to-SQL accuracy benchmarks (Spider/BIRD/Spider 2.0) | active research, unsettled, no Athena-specific numbers | context for 8.1/8.2 |
| 6 | Athena MCP server as agent integration surface | active (very recent, Aug 2025) | optional variant of 8.1/8.2 |
| 7 | Hypothesis: metadata quality dominates over model size for Athena NL-to-SQL | my own hypothesis | motivates 8.1 design |


## Relationship to prior research notes

t_9fe0b568 (Postgres/pgvector) covers: HNSW vs. IVFFlat, halfvec quantization,
hybrid search via RRF, pgvectorscale, in-database LLM calls, NL-to-SQL broadly.
None of those findings transfer directly to Athena, but the pgvector work is the
natural complement to §8.3's hybrid architecture — Postgres handles the semantic
retrieval leg, Athena the structured leg.

t_81cb6a1e and t_0e1791f6 cover Postgres extension research more broadly. Not
directly applicable to Athena but relevant if the hybrid architecture in §8.3
is pursued.

The NL-to-SQL findings in this doc (§1, §2, §5) are more Athena-specific and
more practically actionable than the brief NL-to-SQL treatment in prior notes
(which flagged it as a separate track from the pgvector focus). Here, NL-to-SQL
is the primary track for Athena.
