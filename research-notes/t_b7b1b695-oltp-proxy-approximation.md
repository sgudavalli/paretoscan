# Proxy Approximation for Semantic Querying in OLTP Systems

Task: t_b7b1b695 -- Research proxy approximation capabilities for semantic
querying in OLTP systems (PostgreSQL + extensions, MySQL/MariaDB, Oracle
Database, SQL Server).

Scope note: "Proxy approximation" here means using embeddings and LM-produced
vector representations as a proxy for semantic meaning, so that rows can be
retrieved and ranked by intent/meaning rather than exact syntax. This is
distinct from keyword search and from NL-to-SQL. For each OLTP target, the
research covers: what native support exists, what extension/plugin patterns
are proven, what the transaction-safety and concurrency constraints are, what
fails or is architecturally constrained, and what the biggest industry
challenges are for production adoption.

Findings are grouped established / active-research-direction / hypothesis per
the program's workflow. LM/embedding provider policy: LM Studio (local) or
OpenRouter (cloud) only.

Cross-reference to prior task t_9fe0b568 (PostgreSQL semantic querying) and
t_6f5097bc (MySQL semantic querying) -- those documents have deeper coverage
of the Postgres and MySQL vector ecosystem; this document focuses on proxy
approximation patterns, OLTP-specific constraints, and cross-OLTP comparison,
and should be read alongside those prior findings.

---

## 1. Established: PostgreSQL + pgvector -- the most mature OLTP proxy
   approximation stack, but with documented OLTP friction points

PostgreSQL with pgvector (0.5+ for HNSW, 0.7+ for quantization types) is the
most production-tested path for proxy approximation inside a relational
OLTP engine. The prior task t_9fe0b568 covers the indexing details; this
document focuses on where OLTP characteristics create friction.

### 1.1 What works

HNSW and IVFFlat indexes are directly usable as proxy layers: a VECTOR column
stores an LM-produced embedding for a text field; a cosine-distance ORDER BY
on that column proxies semantic intent. The hybrid RRF pattern (full-text GIN
index + HNSW vector index, fused via Reciprocal Rank Fusion) handles both
exact-term and paraphrase queries. The halfvec quantization type (pgvector 0.7+)
halves storage at near-zero recall cost for many embedding distributions [4][5]
(see t_9fe0b568 section 2 for benchmark details).

These patterns are established, reproducible, documented in peer-reviewed
and practitioner sources, and implementable with Docker Postgres + the
program's locked stack.

### 1.2 OLTP-specific friction: write amplification and vacuum debt

In OLTP contexts with meaningful write rates (updates, deletes, re-embeddings),
the HNSW graph structure creates compounding maintenance costs that
relational-only workloads do not face:

  - DELETE operations mark index entries dead but the HNSW graph retains
    neighbor references to deleted nodes. At 500K updates/day, dead nodes
    accumulate faster than autovacuum reclaims them, reducing effective
    ef_search from the configured value (e.g. 40 to ~32 live nodes), which
    depresses recall@10 from ~0.95 to ~0.85 for typical high-dimensional
    distributions [A]. This is documented behavior, not a speculation.
  - HNSW bulk-delete (vacuum) requires three full passes over all index pages
    plus the RepairGraph step (re-linking neighbors around removed nodes),
    making it significantly heavier than B-tree vacuuming [B]. On a 24/7 OLTP
    system running VACUUM FULL or REINDEX is a table-locking operation with
    downtime implications; pg_repack/pg_squeeze reduce locking but add their
    own I/O overhead.
  - TOAST and write amplification: large vector columns (1536-dim float32 = 6KB
    per row) often go through Postgres's TOAST mechanism. Updates to a vector
    create massive dead TOAST tuples. On tables with frequent re-embedding
    (e.g., content that is updated and re-embedded on every edit), autovacuum
    can fall behind, causing index bloat [A]. An index designed for 10GB grows
    to 50GB largely due to dead space, forcing more I/O per query.

The practical guidance from production practitioners (perun.au, turion.ai) is:
materialize embeddings asynchronously (don't block user-facing writes on
embedding generation), use partial indexes over hot-path predicates to reduce
index size and vacuum scope, tune autovacuum more aggressively than defaults
(lower autovacuum_vacuum_scale_factor), and treat monthly REINDEX CONCURRENTLY
as a maintenance event on write-heavy tables [A][C].

Sources:
[A] Perun Engineering, "pgvector in production: five failure patterns" --
    https://perun.au/insights/pgvector-production
[B] Zhao Song's Blog, "Exploring the Internals of pgvector" (hnswbulkdelete
    complexity, three-pass vacuum design) --
    https://kernelmaker.github.io/pgvector
[C] Turion.ai, "pgvector at Scale: When Postgres Is Enough" (production
    maintenance guidance, scale latency table) --
    https://turion.ai/blog/pgvector-at-scale-when-postgres-is-enough/

### 1.3 OLTP-specific friction: high-concurrency scan lock contention

A documented operational issue with HNSW under high connection counts: the
scan-side locking design (HNSW_SCAN_LOCK, taken in shared mode per query
across the graph traversal) accumulates overhead at 32+ concurrent connections.
A practitioner-reported GitHub issue (harikennedy, pgvector #766) shows
LWLock:LockManager wait events dominating load at 100+ sessions on a 64-vCPU,
256GB machine, with QPS saturating at ~32 sessions and not scaling further.
The pgvector maintainer closed the issue as likely CPU saturation in the
general case, but the reporter provided evidence it was lock overhead with
CPU at 30-50% [D]. A separate internal analysis (kernelmaker.github.io) notes
that pgvector's lock design is elegant but lacks the SIMD-level optimizations
MariaDB's vector index has introduced [B].

This is an active area with no clear upstream resolution as of the research
period. The practical workaround is connection pooling to cap concurrent
sessions under 32 where possible (pgBouncer in transaction pooling mode is
the standard recommendation) [C].

Sources:
[D] pgvector GitHub issue #766, "High LWLock Contention During Concurrent
    HNSW Index Scans" (practitioner-documented, unresolved) --
    https://github.com/pgvector/pgvector/issues/766

### 1.4 OLTP-specific friction: mixed-workload CPU and buffer pool contention

A recent practitioner analysis (virtual-dba.com, "The Vector Search Trojan
Horse") argues specifically that collocating HNSW vector search with OLTP
workloads on the same database engine creates resource contention that is
structural, not a tuning problem [E]. The specific claims:

  - HNSW graph traversal is random-access I/O intensive. On a table-resident
    HNSW index that exceeds buffer pool, traversal evicts hot OLTP page cache.
    This is described as "buffer thrashing" with Page Life Expectancy (PLE)
    dropping to double-digit seconds when RAG workloads run, versus thousands
    of seconds in a healthy OLTP system.
  - Vector distance calculations (1536 multiplications + additions per pair,
    SIMD-assisted but not free) compete with OLTP scheduling on the same CPU.
    A single concurrent vector search can saturate multiple cores.
  - Wait statistics: LWLock:buffer_mapping (Postgres shared buffer contention)
    and CXPACKET (SQL Server parallelism) spikes are described as the
    observable signal in production.

This document is explicitly counter-narrative and should be read critically:
it does not present a peer-reviewed or neutral benchmark, and it comes from a
DBA consulting context with an interest in recommending separation of workloads.
However, the structural arguments about B-tree vs. HNSW I/O access patterns
and CPU scheduling are technically sound and align with the pgvector lock
contention and vacuum findings above. The practical recommendation from the
program's standpoint is: for high-OLTP-concurrency environments, the vector
search workload should be routed to read replicas, and embedding updates
should be async, not on the write path. This is not an argument to avoid
pgvector -- it is an argument to design the deployment to isolate workloads.

Sources:
[E] Virtual-DBA, "The Vector Search Trojan Horse: How AI Workloads Could
    Silently Kill Your Mission-Critical RDBMS Performance" --
    https://virtual-dba.com/wp-content/uploads/xtivia-vdba-download-how-ai-workloads-could-silently-kill-mission-critical-rdbms-performance.pdf

---

## 2. Established (with caveats): Oracle Database 23ai -- full native vector
   support, but HNSW DML restriction was a critical gap through release 23.5

Oracle Database 23ai (GA May 2024) introduced AI Vector Search as a first-class
feature: VECTOR data type, HNSW and IVF vector indexes, VECTOR_DISTANCE SQL
function, and similarity search syntax in standard SQL [F]. The Oracle offering
is notable for its convergence: VECTOR columns live in the same row as relational
and JSON data, the SQL optimizer handles hybrid queries (structured predicates +
vector distance ORDER BY) natively, and Oracle's security infrastructure
(VPD, TDE, Audit Vault) applies uniformly to vector search results [F].

### 2.1 The critical DML limitation: releases 23.4 and 23.5 (now resolved in 26ai)

From release 23.4 through 23.5, Oracle's HNSW vector index did not support DML:
any INSERT, UPDATE, or DELETE on a table after creating an HNSW index raised
ORA-65171 ("Vector index does not support DML operations") [G][H]. This meant
that in production systems using OLTP-characteristic write patterns:
  - HNSW was unusable unless the table was a static/rarely-updated corpus.
  - The only alternatives were: (a) use the IVF index type (50-70% slower
    queries per the practitioner estimate in [G]), (b) drop the index, modify,
    and rebuild with downtime, or (c) avoid vector indexes entirely.

This was a fundamental architectural constraint for any OLTP proxy
approximation use case -- the whole premise of OLTP is that data changes
continuously.

Oracle 26ai (release update 23.6.0) removed this restriction entirely: HNSW
now supports INSERT, UPDATE, DELETE with full ACID transaction support and
automatic index maintenance, using a private in-memory journal per transaction
and a shared on-disk journal with SCN tracking [G][H]. A practitioner DBA
tested this explicitly with 50K products and 128-dim vectors and confirmed DML
operations that failed in 23.5 work cleanly in 26ai [G].

Classification note: as of September 2026 (this research's period), Oracle 26ai
is the current release. The DML restriction is resolved. However, for teams on
23.4 or 23.5, the restriction still applies -- version currency is a real
operational concern on on-premises Oracle deployments where upgrade cycles are
slow.

### 2.2 What works in 26ai

  - HNSW index (in-memory neighbor graph, ORGANIZATION INMEMORY NEIGHBOR GRAPH):
    supports full DML, automatic maintenance, concurrent read/write, ACID
    compliance.
  - IVF index (ORGANIZATION NEIGHBOR PARTITIONS): always supported DML; the
    fallback option in 23.4-23.5, still relevant for memory-constrained
    deployments.
  - Target accuracy specification: instead of tuning algorithmic parameters
    (m, ef_search), Oracle exposes WITH TARGET ACCURACY 95 -- the optimizer
    picks parameters to meet the stated accuracy goal. This is notable as a
    usability improvement over pgvector's manual parameter tuning.
  - Hybrid vector indexes: index and query documents combining full-text search
    and semantic vector search within a single index construct (as of 26ai) [F].
  - ONNX model import: embedding models compatible with ONNX can be imported
    directly into Oracle, enabling in-database embedding generation without
    external calls [F][I].
  - Custom vector distance functions: domain-specific metrics via PL/SQL UDFs [F].
  - Sparse vector support with HNSW indexing [F].

### 2.3 Oracle-specific OLTP constraints

  - Vector Memory Pool must be explicitly configured before production load.
    HNSW indexes reside in the SGA Vector Memory Pool. The default value is 0
    (opportunistic allocation from SGA), which is unstable under concurrency --
    produces increased query latency and memory pressure. The operational
    guidance is to set vector_memory_size explicitly before load testing (e.g.
    ALTER SYSTEM SET vector_memory_size = 8G SCOPE=BOTH), and the pool size
    cannot be increased dynamically once set (ORA-51950: requires SPFILE + restart)
    [J][H]. This is a DBA operational burden that pgvector does not have.
  - CPU resource contention: Oracle Resource Manager (DBRM) is the tool to
    cap vector search CPU usage relative to OLTP queries. However, configuration
    is complex: too aggressive and AI query latency is unacceptable, too lenient
    and OLTP queries suffer jitter. DBRM controls CPU scheduling, not
    memory-bandwidth saturation from vector scans [E].
  - Hardware dependency for scale: Oracle's headline performance numbers for AI
    Vector Search at scale (55% faster IVF searches, 43% faster in-memory HNSW,
    32x binary vector query acceleration) are from Exadata X11M deployments with
    AI Smart Scan offloading to storage CPUs [K]. Standard on-premises Oracle
    Database instances do not have Exadata's storage-side compute. The
    performance profile of Oracle AI Vector Search on standard hardware is
    materially different from Exadata's, and practitioners report standard-hardware
    Oracle vector search experiencing the same CPU contention patterns described
    in section 1.4 [E].

Sources:
[F] Oracle blogs, "Oracle Announces General Availability of AI Vector Search
    in Oracle Database 23ai" (May 2024) --
    https://blogs.oracle.com/database/oracle-announces-general-availability-of-ai-vector-search-in-oracle-database-23ai
[G] LinkedIn/Siddemsetti, "Oracle 26ai: Full DML Support for Vector Indexes --
    A Production DBA's Test" --
    https://linkedin.com/pulse/oracle-26ai-full-dml-support-vector-indexes-dbas-test-siddemsetti-jgyzf
[H] sillidata.com, "Oracle 26ai Vector Search Internals" --
    https://sillidata.com/2026/04/09/oracle-26ai-vector-search-internals
[I] Oracle docs, "Getting Started with Oracle AI Database AI Vector Search" --
    https://blogs.oracle.com/database/getting-started-with-oracle-database-23ai-ai-vector-search
[J] dbadataverse.com, "Building an AI-Ready Oracle Database: A Production
    DBA Checklist" --
    https://dbadataverse.com/tech/letstalkoracle/2026/03/building-an-ai-ready-oracle-database-a-production-dba-checklist
[K] bigdba.com, "Exadata X11M and Oracle 23ai: Hardware Acceleration,
    Exascale Architecture, and AI Vector Performance" (vendor-adjacent, treat
    as directional not independently verified) --
    https://bigdba.com/oracle/2334/exadata-x11m-and-oracle-23ai-hardware-acceleration-exascale-architecture-and-ai-vector-performance

---

## 3. Active research direction: SQL Server 2025 -- DiskANN vector index,
   but preview status on box product with DML limitations

SQL Server 2025 (GA in 2025) ships a native VECTOR data type and DiskANN-backed
vector index across all editions including Express, covering:
  - VECTOR(N) data type (single-precision 4-byte or half-precision 2-byte per
    element) [L]
  - CREATE VECTOR INDEX ... TYPE = 'diskann' with cosine, L2, and dot product
    metrics [L]
  - VECTOR_SEARCH function for ANN similarity queries [M]
  - AI_GENERATE_EMBEDDINGS built-in function for in-database embedding via
    external model endpoints [L]
  - Hybrid vector + full-text search (all editions, GA) [L]
  - External REST endpoint invocation (for calling out to LM Studio / OpenRouter
    equivalents from T-SQL) [L]

### 3.1 The critical DML limitation on box-product SQL Server 2025

This mirrors Oracle 23ai's pattern: the vector index on box-product SQL Server
2025 does not immediately incorporate DML (INSERT/UPDATE/DELETE). Changes are
queued and processed by a background maintenance task -- not synchronously
applied to the DiskANN graph [N]. The documentation (sys.dm_db_vector_indexes)
exposes real-time index health for monitoring this maintenance lag.

The full-DML, iterative-filtering (predicates applied during ANN traversal
rather than post-retrieval), and advanced quantization features are in the
"latest vector index version" -- but this version is currently only available
on Azure SQL Database and SQL database in Microsoft Fabric, not on
box-product SQL Server 2025 [M][O]. On box-product SQL Server 2025:
  - VECTOR_SEARCH and CREATE VECTOR INDEX require enabling PREVIEW_FEATURES
    database scoped configuration [M].
  - The vector index is effectively read-mostly: post-filtering only (predicates
    applied after retrieval, not during traversal), and DML behavior is
    background-queued, not fully synchronous [O].
  - A practitioner review (sqlservercentral.com) recommends: use exact
    VECTOR_DISTANCE over a well-filtered set for many workloads; the index
    is worth adopting once corpus justifies it; do not depend on VECTOR_SEARCH
    or CREATE VECTOR INDEX for production traffic on box-product SQL Server 2025
    until GA (watch the preview boundary) [O].

### 3.2 What works reliably on box-product SQL Server 2025

  - VECTOR data type storage alongside relational data (GA).
  - Exact KNN search (VECTOR_DISTANCE without index) -- safe, no preview flag,
    fast enough for filtered sets below ~50K rows [P].
  - Hybrid filter + vector ranking: the pattern of applying relational predicates
    first (structured WHERE), then ranking the filtered set by vector distance,
    works reliably even without the ANN index [O].
  - Embedding generation via AI_GENERATE_EMBEDDINGS connecting to external
    REST endpoints (Azure AI, but also configurable for other endpoints) [L].

### 3.3 Driver requirements

For binary transport of vectors in SQL Server 2025 the driver requirements are:
Microsoft.Data.SqlClient 6.1.0+, Microsoft JDBC Driver 13.1.0+, or
mssql-python driver [O]. Using a list (not typed binary) incurs
binary/text/binary conversion overhead that can manifest as apparent
contention on the server side.

Sources:
[L] Microsoft SQL Server 2025 Editions datasheet --
    https://cdn-dynmedia-1.microsoft.com/is/content/microsoftcorp/microsoft/bade/documents/products-and-services/en-us/owned-and-operated/SQL-Server-2025-Editions.pdf
[M] Microsoft Learn, "VECTOR_SEARCH (Transact-SQL)" --
    https://learn.microsoft.com/en-us/sql/t-sql/functions/vector-search-transact-sql?view=sql-server-ver17
[N] Microsoft Learn, "sys.dm_db_vector_indexes (Transact-SQL)" --
    https://learn.microsoft.com/en-us/sql/relational-databases/system-dynamic-management-objects/sys-dm-db-vector-indexes-transact-sql?view=sql-server-ver17
[O] SQLServerCentral, "Vector Search in SQL Server 2025: Storing Embeddings,
    Querying Them, and What to Watch Out For" --
    https://www.sqlservercentral.com/articles/vector-search-in-sql-server-2025-storing-embeddings-querying-them-and-what-to-watch-out-for
[P] Azure SQL Dev Corner, "SQL Server 2025 CTP 2.1 DiskANN Improvements" --
    https://devblogs.microsoft.com/azure-sql/sql-server-2025-ctp-2-1-diskann-improvements

---

## 4. Established (adjacent): MySQL and MariaDB (cross-reference)

The prior task t_6f5097bc covers MySQL/MariaDB in detail. Key summary for
proxy approximation specifically:

  - MySQL 9.x Community: VECTOR type (storage only), no ANN index, no in-database
    distance function. Proxy approximation requires application-side cosine math
    on fetched candidate sets. Fundamentally limited for in-database proxy patterns.
  - MariaDB 11.8 LTS: native HNSW (modified), transactionally consistent with
    InnoDB MVCC (ACID, all isolation levels, concurrent reads), SIMD-accelerated
    (AVX2/AVX512). The closest self-hosted MySQL-family equivalent to pgvector.
    Write-write concurrency is NOT supported (unlike pgvector's write-write
    concurrency design -- MariaDB uses InnoDB MVCC for read-write but not
    write-write) [B].
  - MySQL HeatWave: full HNSW+hybrid+NL_SQL stack, but managed cloud only.

The write-write concurrency limitation in MariaDB (InnoDB MVCC handles
read-write concurrency but not simultaneous writers to the vector index) is
an important OLTP constraint: in high-concurrent-write workloads, MariaDB's
HNSW will serialize writes to the index, potentially becoming a bottleneck.
pgvector's HNSW_UPDATE_LOCK design permits concurrent inserts (shared lock
mode for most inserts, exclusive only for entrypoint changes) [B], giving
pgvector an advantage on write-concurrent OLTP loads.

---

## 5. Cross-OLTP comparison: what works and what doesn't

### What works across OLTP systems for proxy approximation

1. VECTOR column type for embedding storage: all four OLTP targets (PostgreSQL,
   Oracle 23ai+, SQL Server 2025, MariaDB 11.8) support native VECTOR column
   types. This is now universal for any tier above MySQL 9.x Community.

2. ANN index for query-time approximation: pgvector (HNSW/IVFFlat),
   Oracle 26ai (HNSW/IVF with full DML), MariaDB 11.8 (HNSW), and
   SQL Server 2025 (DiskANN, with cloud-only full DML as of this research).
   PostgreSQL with pgvector is the most tested and documented; Oracle 26ai is
   now broadly capable; MariaDB is capable but write-write serialized; SQL
   Server 2025 is preview on box product.

3. Hybrid search (structured relational filter + vector similarity): this pattern
   works in all four systems but via different mechanisms:
   - Postgres: RRF fusion via CTE + GIN full-text + HNSW, all in SQL.
   - Oracle 26ai: single SQL query with WHERE clause on structured columns +
     ORDER BY VECTOR_DISTANCE, handled by the optimizer natively.
   - SQL Server 2025: relational filter first, then VECTOR_SEARCH on filtered
     set (post-filtering on box product; iterative filtering on Azure SQL DB).
   - MariaDB 11.8: VECTOR INDEX + FULLTEXT index in a single RRF query, per docs.

4. Semantic classification and ranking: all systems can proxy semantic
   classification by storing LM-produced class-prototype embeddings as
   reference vectors and ranking rows against them by cosine distance. This
   is a read-heavy pattern and all four handle it well once the index is built.

### What doesn't work / architectural constraints

1. Real-time index consistency under high write rates: this is the fundamental
   OLTP/vector tension.
   - pgvector HNSW: supports concurrent writes (write-write concurrency) but
     accumulates dead nodes until vacuum; high vacuum debt hurts recall.
   - Oracle HNSW: fully DML-capable in 26ai with ACID guarantees; on 23.5 and
     earlier, blocked entirely (ORA-65171). Currently the most capable on DML
     correctness.
   - SQL Server 2025 (box): DML is background-queued, not synchronous; index
     may lag writes; iterative filtering not available.
   - MariaDB 11.8: HNSW write-write serialized; not suitable for very high
     concurrent write workloads on the vector table.

2. Mixed-workload resource contention: adding vector search to a shared OLTP
   instance creates CPU and buffer pool competition that B-tree workloads do
   not face. This is a general OLTP constraint, not specific to one system.
   It is manageable via read-replica routing of vector queries, async embedding
   pipelines, and workload isolation (DBRM for Oracle, Resource Governor for
   SQL Server, connection limits for Postgres). But it is not eliminable without
   hardware separation.

3. Filter interaction with ANN indexes: HNSW and DiskANN are built for
   unfiltered ANN search. When a WHERE predicate is highly selective (1% match),
   the ANN traversal retrieves many candidates that are then discarded, degrading
   effective recall. The workaround is partitioning the vector table by the
   filter column so each partition has its own ANN index -- adding schema
   complexity. Oracle's TARGET ACCURACY specification lets the optimizer handle
   this transparently; pgvector and MariaDB require manual awareness.

4. Embedding drift on model upgrade: when the embedding model is updated,
   stored vectors are no longer in the same semantic space as new query vectors.
   This requires a full re-embedding batch. In OLTP systems where embeddings
   live alongside live relational data, coordinating a re-embedding migration
   without downtime requires careful engineering (dual-write during migration,
   shadow index, cutover). This is not an OLTP-specific problem, but it is
   harder in OLTP because the table is a live transactional surface, not a
   batch-loaded data warehouse.

5. MySQL Community: fundamentally not viable for in-database proxy
   approximation. Requires application-side cosine math with no ANN index;
   query latency scales linearly with candidate set size.

---

## 6. Biggest industry challenges for proxy approximation in OLTP

These are synthesized from the sources above. Each is flagged with the
evidence basis.

### Challenge 1: OLTP write patterns vs. vector index maintenance
   (established, documented in pgvector, Oracle, SQL Server)

Vector indexes (HNSW, DiskANN) are graph structures optimized for read-time
traversal. In OLTP workloads with high update/delete rates, maintaining these
graphs either blocks writes (Oracle 23.5) or accumulates maintenance debt
(pgvector vacuum) or lags in background (SQL Server 2025 box). The industry
does not yet have a vector index design that is simultaneously high-recall,
fast at query time, and zero-overhead for high-rate OLTP DML. MariaDB's IVF
(write-friendly, fast rebuild) and pgvector's IVFFlat are the current compromise
for write-heavy workloads, at the cost of recall relative to HNSW.

### Challenge 2: Mixed-workload resource competition
   (practitioner-documented, architecturally grounded)

HNSW traversal access patterns (random-access graph hops, high float arithmetic)
compete directly with B-tree workloads (sequential access, integer logic) for
CPU, buffer pool, and I/O. Standard OLTP performance tooling (PLE, LWLock
waits, CPU wait events) degrades when vector search runs on the same instance.
The industry response is architectural (read replicas, async pipelines) rather
than algorithmic -- the CPU and memory access patterns of these two workload
types are fundamentally different.

### Challenge 3: Recall degradation under selective filters in OLTP schemas
   (established via pgvector docs and practitioner experience)

OLTP schemas commonly have multi-tenant isolation, user-scoped access, or
status filters (is_active, tenant_id, status='published') that reduce the
candidate set dramatically before the vector query runs. ANN indexes are built
on the global distribution; queries scoped to 1% of that distribution often
fall back to sequential scans or get degraded recall because the graph
traversal doesn't reflect the filtered distribution. Oracle's TARGET ACCURACY
and SQL Server's iterative filtering (cloud-only) address this partly;
pgvector requires partition-based workarounds.

### Challenge 4: Embedding model version management in production OLTP
   (hypothesis grounded in documented behavior [O][A])

Vector columns in OLTP tables are tightly coupled to a specific embedding model
version. In a data warehouse, re-embedding is a batch job. In an OLTP table,
the same rows are simultaneously being read by application queries and need to
stay consistent. Model upgrades require: (a) a dual-vector migration window
where both old and new embeddings coexist, (b) query routing logic that knows
which model version to use for query encoding, and (c) a cutover mechanism.
No OLTP vendor documents this as a solved, built-in workflow. It is each team's
implementation concern.

### Challenge 5: Operational complexity of in-database LLM calls for
   embedding generation (active research direction, partially resolved)

All four OLTP targets offer some mechanism to generate embeddings from within
the database (Oracle ONNX import; SQL Server AI_GENERATE_EMBEDDINGS; pgai for
Postgres, though now unmaintained per t_9fe0b568 section 6; MariaDB HeatWave
cloud only). In practice, calling out to an LLM endpoint at row-insert time
adds external latency and failure modes to a transaction that OLTP transactions
cannot easily tolerate. The cleaner architectural pattern (async embedding
pipeline, not in-transaction embedding) trades implementation simplicity for
operational complexity. There is no settled industry consensus on which pattern
is preferable for OLTP.

---

## 7. Emerging research: semantic operators as first-class citizens in
   query engines (relevant but not yet OLTP-production-ready)

Sema (arXiv 2603.11622, March 2026, Wuhan University / Beijing Institute of
Technology) introduces SemaSQL, a declarative SQL dialect that treats
LLM-powered semantic operators (classification, summarization, extraction) as
first-class SQL clauses, optimized via Adaptive Query Execution and prompt
batching [Q]. Built on DuckDB (an OLAP engine, not OLTP). The key technical
insight is that LLM calls can be reordered, batched, and fused by an optimizer
that models their cost/accuracy tradeoffs -- 2-10x speedup against baseline
systems on classification, summarization, and extraction tasks.

This is classified as active research direction, not OLTP-applicable now,
because:
  - It runs on DuckDB (analytical, not transactional).
  - It targets batch/analytical semantic processing, not row-level transactional
    semantic classification.
  - The non-deterministic and high-cost nature of LLM invocations is orthogonal
    to OLTP transaction guarantees.
  - No OLTP vendor has a comparable optimizer-integrated semantic operator
    framework.

However, the conceptual framing (semantic operators as declarative SQL-level
constructs) is relevant for the program's long-term direction -- it suggests
a potential future where OLTP systems could expose "classify by meaning" or
"rank by semantic similarity to this prototype" as optimizer-managed operations,
not manually orchestrated application code.

Sources:
[Q] Sema paper (arXiv 2603.11622), "Sema: A High-performance System for
    LLM-based Semantic Query Processing" --
    https://arxiv.org/html/2603.11622v1

---

## 8. My own hypothesis (not literature-backed -- flagging explicitly)

Given the OLTP constraints documented above, I expect the primary practical
design decision for this program is not "which ANN index to use" but "where
to place the vector workload relative to the OLTP write path":

  Option A: In-database, in-transaction (embedding on write, index on insert):
    Maximum data freshness; maximum OLTP impact; requires careful resource
    isolation; only clearly safe in Oracle 26ai and (with caveats) pgvector
    with async vacuum tuning.

  Option B: In-database, async pipeline (embedding async, vector column updated
    in background; reads use the vector index): lower OLTP write impact; slight
    staleness during the embedding lag; achievable in all four systems.

  Option C: Separate semantic index (vector store external to OLTP engine,
    synchronized via CDC or event stream): zero OLTP engine impact for vector
    queries; highest operational complexity; not the minimal stack.

For the program's locked stack (Docker + SQL + Python, LM Studio / OpenRouter),
Option B (async pipeline, in-database vector column + index) is the most
practical starting point for all four OLTP targets. This is my inference from
the constraint landscape above, not a cited result.

---

## 9. Testable experiment candidates for the program's roles

Scoped to the program's locked stack (Docker, SQL, Python, LM Studio local
or OpenRouter cloud). All four OLTP targets assessed separately.

### 9.1 PostgreSQL (pgvector) -- baseline: write-rate impact on HNSW recall

What: measure HNSW recall@10 as a function of write load against a live
pgvector table (delete + re-insert embeddings at configurable rates from
a Python worker). Compare: recall at 0 writes/min (static), 500 writes/min,
5K writes/min. Observe vacuum lag via pg_stat_user_tables and correlate to
recall degradation.

Measure: recall@10 vs. brute-force exact scan (ground truth), table bloat
(dead_tup ratio), autovacuum trigger frequency.

Why: directly tests the vacuum debt / dead-node recall degradation pattern
(section 1.2) using the program's own embedding model and corpus. The
perun.au analysis suggests recall degrades measurably at 500K/day (5.8/sec);
we can probe whether this threshold is lower or higher for the program's
specific dimensionality and embedding distribution.

Infra: Docker Postgres + pgvector, Python (psycopg), numpy for recall.
Straightforwardly runnable on the program's locked stack.

### 9.2 PostgreSQL (pgvector) -- concurrency: session count vs. QPS wall

What: ramp concurrent Python workers hitting the same HNSW index from 4 to
16 to 32 to 64 sessions (via asyncio + psycopg3 async). Measure sustained QPS
and LWLock:LockManager wait events via pg_stat_activity / pg_stat_bgwriter.

Measure: QPS at each concurrency level, point where throughput saturates.

Why: directly tests the documented pgvector #766 contention pattern (section
1.3) on the program's specific hardware and index configuration. Establishes
whether the ~32-session saturation is reproducible in the program's environment.

Infra: Docker Postgres + pgvector, Python asyncio + psycopg3. Runnable on
locked stack.

### 9.3 Oracle (if available) -- DML consistency: verify 26ai HNSW DML

What: create an HNSW vector index on a test table, run interleaved INSERT /
UPDATE / DELETE while continuously querying the index. Verify no ORA-65171
errors and measure query recall before/after DML against a brute-force baseline.

Measure: error rate, recall@10 before and after DML events, query latency under
concurrent DML.

Why: directly tests the advertised 26ai DML capability (section 2.1) with the
program's actual embedding dimensions and model. Confirms whether the
"automatic index maintenance and no performance degradation" claim [G] holds
for the program's specific workload shape.

Infra: Requires an Oracle 26ai instance (not available in free Docker). This
experiment is flagged as higher infra cost per SOUL.md working principle #7.
Oracle Database Free (23ai) is available as a container image but may not
include 26ai release updates -- scope this with DevOps before committing time.

### 9.4 SQL Server 2025 (box product) -- baseline: exact KNN on filtered sets

What: use VECTOR_DISTANCE (exact search, no index) on a test table with
representative OLTP-style filters (tenant_id, status). Measure query latency
vs. filtered candidate set size.

Measure: latency at 100, 1K, 10K, 100K filtered rows. Establish where exact
KNN becomes too slow and ANN index is justified.

Why: the sqlservercentral.com practitioner analysis (section 3.2) suggests
exact KNN is sufficient for many filtered-set sizes. This tests that claim for
the program's embedding dimensions and hardware, giving a data-backed threshold
for when to adopt the preview DiskANN index.

Infra: SQL Server 2025 Developer edition (free for dev/test), Docker or
Windows installation, Python (pyodbc or mssql-python driver 6.1.0+). Preview
features require ALTER DATABASE SCOPED CONFIGURATION SET PREVIEW_FEATURES = ON.

### 9.5 MariaDB 11.8 -- write-write concurrency: measure throughput under
   concurrent inserts

What: run concurrent Python workers inserting into a MariaDB 11.8 VECTOR
INDEX table (HNSW). Observe whether concurrent inserts serialize and by
how much.

Measure: INSERT throughput (rows/sec) at 1, 4, 16 concurrent workers.
Compare to the same table without the VECTOR INDEX (plain FLOAT column).

Why: validates the documented write-write serialization concern (section 4)
for MariaDB's HNSW in the program's environment. If the throughput drop is
small, MariaDB is viable for the program's OLTP write rate; if large, it
constrains the experiment design.

Infra: Docker MariaDB 11.8 (available on Docker Hub as mariadb:11.8),
Python mariadb connector. Runnable on locked stack.

---

## Summary table

| # | Topic | System | Status | Key OLTP constraint | Feeds experiment |
|---|-------|--------|--------|--------------------|--------------------|
| 1 | pgvector HNSW vacuum debt and dead-node recall | Postgres | established | high write rate degrades recall | 9.1 |
| 2 | pgvector HNSW scan-lock contention at 32+ sessions | Postgres | established (documented issue, no upstream fix) | high connection count saturates QPS | 9.2 |
| 3 | mixed-workload CPU/buffer pool contention | all OLTP | practitioner-documented (not peer-reviewed benchmark) | vector + OLTP share resources | design input |
| 4 | Oracle 26ai full DML HNSW (ACID, auto-maintenance) | Oracle | established in 26ai; blocked in 23.4-23.5 | version currency on on-premises | 9.3 |
| 5 | Oracle Vector Memory Pool static sizing | Oracle | established | requires restart to resize | operational risk |
| 6 | SQL Server 2025 DiskANN (box product: background DML, preview) | SQL Server | active research direction (preview) | no synchronous DML, no iterative filter on box | 9.4 |
| 7 | SQL Server 2025 DiskANN (Azure SQL DB: full DML, iterative filter) | SQL Server (cloud) | established on Azure SQL | cloud-only for full features | compare track |
| 8 | MariaDB 11.8 native HNSW, write-write serialized | MariaDB | established | write-write concurrency not supported | 9.5 |
| 9 | Selective-filter recall degradation (all ANN) | all OLTP | established | high-selectivity WHERE hurts ANN recall | partitioning design |
| 10 | Embedding model version management | all OLTP | open problem, no vendor solution | re-embedding requires migration coordination | design input |
| 11 | SemaSQL / semantic operators in query optimizer | OLAP/research | active research direction (DuckDB, not OLTP) | not OLTP-applicable now | future direction |

---

## Key differences from prior findings (cross-reference)

  - t_9fe0b568 (PostgreSQL): focused on index tuning, quantization, and RRF hybrid
    search patterns. This document extends with OLTP-specific concerns: vacuum
    debt, lock contention at concurrency, and mixed-workload resource conflict.

  - t_6f5097bc (MySQL): covered the MySQL feature surface (no ANN in Community,
    MariaDB's HNSW). This document adds the comparative OLTP constraint analysis
    (MariaDB write-write serialization vs. pgvector's write-write concurrency).

  - Oracle and SQL Server were not covered in prior tasks. Key additions: Oracle
    26ai's resolved DML restriction and its Vector Memory Pool static-sizing
    constraint; SQL Server 2025's preview status on box product and cloud-first
    full-feature rollout.

  - The "noisy neighbor" / mixed-workload resource contention theme (section 1.4,
    section 5) is new to this document and cross-cuts all four OLTP systems.
    It is the most important structural constraint for any team running vector
    search alongside high-throughput OLTP on shared infrastructure.
