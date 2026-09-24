# Semantic Querying in MySQL via LM-Produced Embeddings

Task: t_6f5097bc — Research semantic querying capabilities using language
models within MySQL.

Scope note: "semantic querying" here means retrieving and ranking rows by
meaning and intent using LM-produced vector representations, as opposed to
exact keyword matching, plus the adjacent question of using LMs inside the
query path itself (NL-to-SQL, in-database embedding generation). MySQL's
situation as of mid-2026 is materially different from PostgreSQL's: the
ecosystem is fragmented across four distinct deployment contexts (MySQL
Community, MySQL Commercial/AI option, MySQL HeatWave cloud service,
MariaDB), each with a different feature surface. Findings below are grouped
established / active-research-direction / hypothesis per the program's
workflow. LM/embedding provider policy for any experiment built from this
doc: LM Studio (local) or OpenRouter (cloud) only.


## 1. Established: MySQL 9.x ships a native VECTOR type but no ANN index
   in Community/Commercial editions

MySQL 9.0 (GA July 1, 2024) introduced the VECTOR(N) data type for InnoDB
tables. The type stores up to 16,383 dimensions as 4-byte single-precision
floats (default 2,048 if N is omitted) [1][2]. Utility functions added:

  STRING_TO_VECTOR() / TO_VECTOR()  -- JSON array string to binary vector
  VECTOR_TO_STRING() / FROM_VECTOR() -- binary vector back to readable string
  VECTOR_DIM()                       -- dimension count of a stored vector

The critical limitation, confirmed by multiple independent sources and by
the MySQL Community FOSDEM 2025 presentation by PingCAP's Mattias Jonsson
[3]: standard MySQL 9.x (Community and Commercial) ships no distance
function and no vector index type. You can store and retrieve vectors;
you cannot rank by cosine or L2 similarity inside the database without
application-side post-processing. Vectors cannot be primary keys, foreign
keys, unique keys, or partitioning keys [1]. The VECTOR INDEX DDL syntax
and the DISTANCE() / VECTOR_DISTANCE() functions documented in some blog
posts are HeatWave-only features and do not install on Community or
Commercial MySQL [4].

Practical consequence for the program: if the target deployment is a
standard MySQL instance (Docker/self-hosted), semantic similarity ranking
must happen in application Python code after fetching a candidate set
selected by structured SQL filters. This is a more constrained starting
point than PostgreSQL + pgvector, which bundles both types and operators
in a single extension.

Sources:
[1] MySQL 9.0 release notes / cloudspress.com summary of 9.0 features --
    https://cloudspress.com/mysql-9-0-released-whats-new-changed-and-removed
[2] unanswered.io MySQL VECTOR guide 2026 --
    https://unanswered.io/guide/mysql-vector-support-embeddings
[3] Mattias Jonsson (PingCAP), "MySQL Vector and AI", FOSDEM 2025 slides --
    https://archive.fosdem.org/2025/events/attachments/fosdem-2025-6100-mysql-vector-and-ai/slides/238390/MySQL_Vec_K5djKFt.pdf
[4] techearl.com, "How to Add Semantic Search to a MySQL App" (independent
    developer article making the Community vs HeatWave distinction explicit) --
    https://techearl.com/how-to-add-semantic-search-to-a-mysql-app


## 2. Established: MySQL HeatWave has a full vector+GenAI stack, but it is
   a managed cloud service, not self-hostable

MySQL HeatWave (Oracle's fully managed cloud offering on OCI, AWS, Azure)
has built substantially further than Community MySQL:

  - Native VECTOR data type with in-database DISTANCE() / VECTOR_DISTANCE()
    functions supporting cosine, L2, and dot-product metrics.
  - VECTOR INDEX (HNSW-backed) for ANN search; as of HeatWave 9.5.0
    (October 2025), vector indexes can be created automatically in the
    background based on query patterns, with adaptive fallback to exact full
    scan when the index cannot meet a configured recall target [5][6].
  - HeatWave Vector Store: ingests unstructured documents (PDF, PPT, TXT,
    HTML, DOC) from object storage, auto-parses, segments, creates embeddings
    using in-database embedding models (e.g. multilingual-e5-small), and
    stores them as VECTOR columns -- so the embedding generation step is
    entirely in-database [5].
  - Hybrid Search (BM25 + vector) via sys.ML_RAG, available from HeatWave
    9.5.0 [7]. The BM25 keyword search runs against a segment_metadata JSON
    column populated during vector store load; semantic search runs against the
    segment_embedding vector column. Both modes can be independently enabled
    or disabled via ML_RAG options.
  - NL-to-SQL (sys.NL_SQL stored procedure), available from HeatWave 9.4.1
    [8]. Translates natural language to SQL using an LLM (default
    meta.llama-3.3-70b-instruct), with schema metadata auto-collection,
    self-reflection validation, and optional execution. Supports restricting
    metadata collection to specified schemas/tables (best practice when schema
    is large). As of HeatWave 9.7.0, Gemini and OpenAI models are also
    available via OCI Generative AI Service [8].

The HeatWave stack is the most feature-complete MySQL-family vector+semantic
solution. It is established as a shipping product (not preview), documented,
and generally available across OCI/AWS/Azure. The hard constraint: it is a
managed cloud service. Self-hosted, Docker-based, or on-premises deployment
is not an option for the HeatWave-specific features; MySQL AI (on-premises
licensed product) reportedly carries some NL2SQL capabilities on-premises
[9], but that is a separate commercial product, not the open Community
server.

Practical consequence for the program: if the program is using or willing
to use MySQL HeatWave as the deployment target, the full stack (HNSW ANN
index, hybrid BM25+vector, NL2SQL) is available via standard SQL calls.
If the program runs Community or Commercial MySQL locally (Docker), the
HeatWave features are not available.

Sources:
[5] MySQL HeatWave User Guide, "About MySQL HeatWave Vector Store" --
    https://dev.mysql.com/doc/heatwave/en/mys-hw-genai-vector-store-overview.html
[6] MySQL HeatWave release notes 9.5.0, "Automatic Vector Index Creation" --
    https://dev.mysql.com/doc/relnotes/heatwave/en/news-9-5-0.html
[7] MySQL HeatWave blog, "Hybrid Search in MySQL HeatWave" --
    https://blogs.oracle.com/mysql/hybrid-semantic-keyword-search-in-mysql-heatwave
[8] MySQL HeatWave NL_SQL docs --
    https://docs.oracle.com/cd/E17952_01/heatwave-en/mys-hwgenai-nl-sql.html
[9] MySQL blog, "Natural Language to SQL available with MySQL" --
    https://blogs.oracle.com/mysql/natural-language-to-sql-available-with-mysql


## 3. Active research direction: third-party plugins fill the ANN gap on
   Community MySQL

Because MySQL lacks PostgreSQL's extension interfaces for adding new data
types and index access methods [10], third-party projects have pursued
plugin- and UDF-based workarounds:

MyVector plugin (Altinity / Shankar Iyer, presented at FOSDEM 2025 and
The Vector Search Conference 2025) [10][11]:
  - Adds HNSW and KNN in-memory vector indexes via MySQL's server component
    plugin + UDF architecture, without touching MySQL/InnoDB source code.
  - On MySQL 9.x uses the native VECTOR type for storage; on 8.x uses
    VARBINARY.
  - Adds MYVECTOR_DISTANCE(), MYVECTOR_SEARCH(), MYVECTOR_SEARCH_ADMIN()
    stored procedures for index lifecycle (build/rebuild/load/save/delete).
  - Index is in-memory; must be saved to disk and reloaded after MySQL
    restart.
  - Build process requires compiling against MySQL source, which is a
    materially higher infra setup cost than installing a Postgres extension.

VillageSql / VSQL vector extension [12]:
  - Community project adding SVECTOR() type and HNSW index via MySQL's
    USING EXTENDED syntax for custom index types.
  - Less documentation and community uptake than MyVector at time of research;
    should be treated as early/experimental.

Classification: "active research direction" rather than established, because:
  (a) neither plugin has the track record or community adoption of pgvector
      or MariaDB's built-in HNSW;
  (b) both require custom build steps against MySQL source, which is a
      materially higher operational dependency than the program's current
      Docker/Python stack assumes;
  (c) the in-memory index design of MyVector means an index rebuild or
      reload is required after any MySQL restart, adding operational fragility
      that needs explicit design attention.

Sources:
[10] Alkin Tezuysal / Shankar Iyer (Altinity), "Boosting MySQL with Vector
     Search: Introducing the MyVector Plugin", FOSDEM 2025 --
     https://archive.fosdem.org/2025/events/attachments/fosdem-2025-4230-boosting-mysql-with-vector-search-introducing-the-myvector-plugin/slides/238429/Boosting_jg7ziDX.pdf
[11] Shankar Iyer, "Introducing MyVector Plugin", Medium --
     https://medium.com/@shiyer22/introducing-myvector-plugin-vector-storage-similarity-search-in-mysql-a32a6f84755e
[12] VillageSQL blog, "Vector search in MySQL: an early look at HNSW" --
     https://villagesql.com/blog/vector-search-hnsw/


## 4. Active research direction: Cloud SQL for MySQL (Google) adds ANN
   via ScaNN, not HNSW

Google Cloud SQL for MySQL (Enterprise Plus tier) added vector embedding
search (announced March 2024, entering preview) [13]:
  - Stores vectors using MySQL's VECTOR type.
  - ANN indexes backed by Google's open-source ScaNN library, with three
    index types: Tree-SQ (default; reduced memory, persists across restarts),
    Tree-AH (faster, higher memory, slight operational overhead), and
    Brute-Force (exact KNN, no index).
  - Distance measures: cosine, L2, dot_product.
  - Enabled via a Cloud SQL instance flag (cloudsql_vector), not an
    in-server feature -- this is a Cloud SQL managed platform addition, not
    available on self-hosted MySQL.

Classification: active research direction. ScaNN is a well-regarded ANN
library (Google FAISS competitor), but the Cloud SQL vector index as of
the March 2024 blog post was in preview status. No independent benchmark
comparing Cloud SQL MySQL ScaNN indexes to pgvector HNSW or MariaDB HNSW
was found during this research pass; the performance profile (Tree-SQ vs
Tree-AH tradeoffs) follows ScaNN's own characteristics rather than HNSW,
so it differs architecturally from the program's other evaluated systems.

Sources:
[13] Google Cloud blog, "Build generative AI applications with similarity
     search in Cloud SQL for MySQL" (March 2024) --
     https://cloud.google.com/blog/products/databases/cloud-sql-for-mysql-supports-vector-embeddings-search


## 5. Established (adjacent): MariaDB 11.8 LTS ships native HNSW vector
   index, no extension required

MariaDB (MySQL fork, not MySQL proper) is worth flagging explicitly because
it is often discussed in the same sentence as MySQL and its situation is
materially better for self-hosted semantic search:

  - VECTOR(N) data type (up to 16,383 dims, 32-bit float), VECTOR INDEX
    (modified HNSW), native distance functions VEC_DISTANCE_EUCLIDEAN() and
    VEC_DISTANCE_COSINE(), and VEC_DISTANCE() generic function [14][15].
  - HNSW index supports euclidean and cosine distance, is transactionally
    consistent (ACID, all isolation levels, concurrent reads/writes), and
    uses SIMD acceleration (AVX2/AVX512, ARM Neon, IBM Power10 VSX) [14].
  - Generally available since MariaDB 11.8 LTS (2025); also backported to
    Enterprise Server 11.4.5-3; available on Amazon RDS for MariaDB [14].
  - MariaDB docs describe hybrid search via Reciprocal Rank Fusion (RRF)
    combining VECTOR INDEX and FULLTEXT index in a single query [15].
  - MariaDB's own benchmarks claim better performance than pgvector,
    pgvectorscale, Qdrant, Milvus, and Weaviate on search speed and index
    build time [14] -- this is a vendor-published claim, not independently
    reproduced; treat as directionally informative, not settled.

Optimizer constraint: the vector index is used only when the ORDER BY is a
literal VEC_DISTANCE_*(column, vector) call (with no wrapping expression)
plus a LIMIT. A bare WHERE VEC_DISTANCE(...) < threshold with no ORDER BY
LIMIT falls back to a full table scan [14].

If the program is willing to use MariaDB 11.8 in place of MySQL Community,
it gets HNSW-based ANN search with no additional plugins, in a self-hostable
Docker image, which materially closes the gap with pgvector. This is the
most practical self-hosted option in the MySQL family for vector ANN search.

Sources:
[14] MariaDB Vector overview and project page --
     https://mariadb.org/projects/mariadb-vector/
     https://mariadb.com/docs/server/reference/sql-structure/vectors/vector-overview
[15] MariaDB VECTOR type reference --
     https://mariadb.com/docs/server/reference/sql-structure/vectors/


## 6. Established: MySQL's built-in FULLTEXT / MATCH AGAINST is not BM25

MySQL's FULLTEXT index with MATCH() ... AGAINST() provides tf-idf based
scoring (not BM25), GIN-equivalent inverted indexes over InnoDB FULLTEXT
columns [16]. The scoring is weaker than Lucene/Elasticsearch-style BM25
for the keyword side of hybrid search (same limitation as noted in the
Postgres findings for tsvector/ts_rank). MySQL's FULLTEXT also has
significant constraints: minimum word length (default 3 characters), stop
word filtering, InnoDB-only, requires a full rebuild to change tokenization.
No MySQL-equivalent of ParadeDB pg_search (a BM25 extension) was found for
the MySQL Community ecosystem during this research pass -- this is a gap
relative to the Postgres ecosystem.

In practice, for a hybrid search pipeline on Community MySQL:
  - The keyword leg can use FULLTEXT MATCH/AGAINST (tf-idf, not BM25),
    which is available but weaker than BM25.
  - RRF fusion between FULLTEXT rank and application-side cosine rank is
    implementable in SQL + Python (same pattern as the Postgres RRF, but
    cosine scoring is done in the application layer before fusion, not
    in-database with a vector index).

Sources:
[16] MySQL 8.4 Reference Manual, "Natural Language Full-Text Searches" --
     https://dev.mysql.com/doc/en/fulltext-natural-language.html


## 7. Active research direction: NL-to-SQL in the MySQL context

NL-to-SQL (translating natural language questions to SQL rather than to
embedding queries) is relevant to MySQL as a semantic querying mode. The
benchmark landscape is the same as for Postgres since benchmarks are SQL-
dialect-agnostic at the accuracy measurement level:

  - Spider benchmark: easier, high accuracy possible (87% execution
    accuracy reported for SuperSQL, arXiv 2406.01265 [17]).
  - BIRD benchmark: harder, more realistic enterprise schemas; same
    SuperSQL system reports 62.66% on BIRD test [17].
  - Spider 2.0: harder still; frontier models perform well below their
    math/reasoning benchmark levels (secondary source only [18]).

MySQL-specific NL-to-SQL considerations:
  - MySQL HeatWave ships sys.NL_SQL as a production feature (v9.4.1+),
    using schema metadata auto-collection and self-reflection validation
    to improve accuracy beyond a bare LLM prompt [8]. The NL_SQL stored
    procedure generates MySQL-dialect SQL and validates syntax before
    executing. Best-practice guidance from Oracle: restrict schema/table
    scope, use semantically meaningful column and table names, provide
    exact values for literal filters in the natural language query.
  - On Community MySQL with no in-database LLM support, NL-to-SQL requires
    an external LLM call (LM Studio locally, or OpenRouter) that receives
    the schema and query, generates SQL, then executes it -- implementable
    with Python glue and no special MySQL plugin.
  - Known failure modes that are MySQL-specific: GROUP BY semantics differ
    between MySQL (historically permissive/lazy, allows non-aggregated
    columns in GROUP BY) vs strict-mode MySQL and SQLite (used in most
    NL-to-SQL benchmarks), which can cause benchmark-derived models to
    produce subtly incorrect MySQL queries [19]. This is a genuine accuracy
    gap worth testing empirically.

Sources:
[17] "The Dawn of Natural Language to SQL: Are We Fully Ready?" (SuperSQL
     paper), arXiv 2406.01265 --
     https://arxiv.org/html/2406.01265v1
[18] LinkedIn commentary on Spider 2.0 difficulty (secondary/opinion source,
     not primary benchmark data) --
     https://www.linkedin.com/posts/tomasztunguz_gpt-5-achieves-946-accuracy-on-aime-2025-activity-7361540127786979328-hF_s
[19] "Evaluating Cross-Domain Text-to-SQL Models and Benchmarks" (arXiv
     2310.18538), noting MySQL's permissive GROUP BY semantics as a
     benchmark divergence source --
     https://arxiv.org/pdf/2310.18538


## 8. My own hypothesis (not literature-backed -- flagging explicitly)

Given the above, I expect the most important architectural decision for the
program is not "which vector index parameters to tune" but "which MySQL
deployment target to use" -- because the feature surface varies so widely
across the four contexts that the experiment design is fundamentally
different:

  - Community/Commercial MySQL: no in-database ANN, cosine math in Python;
    experiments measure application-side throughput and filtering efficiency.
  - MariaDB 11.8: native HNSW, analogous experiment design to pgvector;
    most directly comparable to the Postgres findings.
  - MySQL HeatWave: full in-database stack; experiment design is about
    ML_RAG and NL_SQL call patterns, not index tuning.
  - Cloud SQL MySQL: ScaNN-based ANN, not HNSW; architecture differs.

The program should decide which context is the actual target before
designing experiments, because otherwise the design will be underspecified.
This is my inference from the feature surface analysis, not a cited result.


## 9. Concrete, testable experiment candidates

Each is scoped to be runnable with the program's locked stack (SQL + Python
+ Docker, LM Studio local embeddings or OpenRouter cloud embeddings). The
feasibility varies significantly by deployment context, noted per experiment.

### 9.1 Baseline: application-side cosine ranking on Community MySQL 9.x
Deployment context: Community MySQL 9.x in Docker (most minimal starting
point).

What: store embeddings (from LM Studio local model) in a VECTOR(N) column.
Fetch a candidate set using structured SQL filters (category, date range,
any indexed relational column), then rank by cosine similarity in Python
(numpy dot product on the returned vectors).

Measure: end-to-end query latency vs candidate set size; what structured
pre-filtering fraction is achievable for the program's data before the
Python cosine scan; precision@k and recall@k vs exact brute-force.

Compare against: a pure Python / in-memory vector scan with no MySQL
involvement, to quantify the value of MySQL relational pre-filtering.

Infra: Docker MySQL 9.x, Python (mysql-connector-python or PyMySQL), numpy.
No custom plugin needed. This is the lowest-risk starting experiment for a
MySQL-specific track and establishes what the baseline looks like without
any ANN index.

### 9.2 MariaDB 11.8 native HNSW vs Community MySQL application-side cosine
Deployment context: Docker MariaDB 11.8 (self-hosted, no extension install).

What: run the same embedding corpus and query set as 9.1 against MariaDB
11.8's VECTOR INDEX (HNSW) for the ANN leg, then compare:
  (a) MariaDB HNSW ANN latency and recall@k
  (b) MySQL 9.x application-side cosine from 9.1
  (c) brute-force exact scan as ground truth

Measure: p50/p99 query latency, recall@k at a few LIMIT/mhnsw_ef_search
settings, index build time, memory footprint (MariaDB HNSW is in-process,
not a separate index server).

Why: MariaDB 11.8 is the most practically accessible self-hosted HNSW
option in the MySQL family, and this experiment directly answers whether it
is worth switching from Community MySQL to MariaDB 11.8 for the vector
workload.

Infra: Docker MariaDB 11.8 (available on Docker Hub), Python with
mariadb connector or PyMySQL.

### 9.3 Hybrid search (FULLTEXT tf-idf + application cosine) via RRF on
   Community MySQL
Deployment context: Community MySQL 9.x.

What: replicate the RRF hybrid search pattern from the Postgres findings
(§3 of t_9fe0b568 notes), but adapted for MySQL:
  - Keyword leg: FULLTEXT MATCH/AGAINST (tf-idf, not BM25).
  - Vector leg: application-side cosine on fetched candidates.
  - Fusion: Python-side RRF (not SQL-side, since cosine scores are Python-
    computed), then merge with FULLTEXT rank scores.

Measure: recall/MRR per query type (exact-term queries vs paraphrase
queries) vs vector-only and full-text-only baselines.

This directly tests whether the weaker FULLTEXT tf-idf scoring is still
useful for exact-term queries even when the vector side is also weaker
(application-side vs in-database ANN). It will likely underperform the
pgvector+pgvector RRF experiment on paraphrase queries (no in-database ANN)
but should still recover exact-term queries the vector side alone misses.

### 9.4 NL-to-SQL on Community MySQL via external LLM call (LM Studio /
   OpenRouter)
Deployment context: Community MySQL 9.x + LM Studio or OpenRouter.

What: build a minimal Python wrapper that (a) reads a schema description,
(b) sends it with a natural language question to an LM Studio local model
or an OpenRouter model, (c) receives generated SQL, (d) validates syntax,
(e) executes against MySQL 9.x and returns results.

Measure: execution accuracy on a small hand-labeled query set covering
MySQL-specific constructs (GROUP BY, LIMIT, JOINs) -- not Spider/BIRD
directly since those are SQLite-based; construct a MySQL-dialect evaluation
set. Flag MySQL's GROUP BY permissiveness as a known test-design concern
(per §7).

Infra: Docker MySQL 9.x, Python, LM Studio or OpenRouter HTTP endpoint.
No MySQL plugin needed. This pattern is directly implementable with the
program's locked stack.

### 9.5 (higher infra cost, lower priority) MySQL HeatWave NL_SQL and
   ML_RAG evaluation
Deployment context: MySQL HeatWave on OCI/AWS/Azure (managed, not Docker).

What: evaluate sys.NL_SQL and sys.ML_RAG (hybrid search) against the same
query sets used in 9.4 and 9.3 respectively, to quantify the accuracy and
latency gap between the managed HeatWave stack and the Community MySQL +
Python glue approach.

This experiment is flagged as higher infra cost per SOUL.md working
principle #7 -- it requires a HeatWave account and managed instance, which
is outside the minimal Docker/Python stack the program currently uses. Worth
scoping with DevOps before committing Data Scientist time to it.


## Summary table

| # | Topic | Status | Community MySQL feasible? | Feeds experiment |
|---|-------|--------|--------------------------|-----------------|
| 1 | VECTOR type (no ANN index) in MySQL 9.x Community | established | yes | 9.1 |
| 2 | HeatWave full stack (HNSW, hybrid, NL2SQL) | established (managed cloud) | HeatWave only, not Docker | 9.5 |
| 3 | Third-party plugins (MyVector, vsql) for Community MySQL ANN | active research | possible but high build cost | not yet recommended |
| 4 | Cloud SQL MySQL ScaNN ANN index | active research (preview 2024) | Cloud SQL only | separate track |
| 5 | MariaDB 11.8 native HNSW | established (MariaDB, not MySQL proper) | yes via Docker | 9.2 |
| 6 | MySQL FULLTEXT tf-idf (not BM25) for keyword leg | established | yes | 9.3 |
| 7 | NL-to-SQL (external LLM) | active research direction, unsettled accuracy | yes via Python glue | 9.4 |
| 8 | Deployment context choice shapes entire experiment design | hypothesis | n/a | pre-requisite decision for all experiments |


## Key difference from Postgres findings

The Postgres track (t_9fe0b568) identified pgvector's HNSW and IVFFlat as
the baseline vector layer, directly installable as an extension, with a rich
ecosystem of quantization and hybrid-search options all accessible via SQL.
The MySQL track does not have an equivalent out-of-the-box option:
  - Community MySQL 9.x: storage type only, no ANN index, cosine in Python.
  - MariaDB 11.8: the closest self-hosted equivalent to pgvector -- native
    HNSW, no extension, Docker-friendly -- but it is MariaDB not MySQL.
  - HeatWave: full-featured but managed cloud only.
The program should treat "MySQL" and "MariaDB" as distinct experiment targets
rather than interchangeable, since their vector feature surfaces differ enough
to make the experiment designs incompatible.
