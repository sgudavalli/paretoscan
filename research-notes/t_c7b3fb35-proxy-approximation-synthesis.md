# Proxy Approximation Research Synthesis: Comparison Matrix and Industry Assessment

Task: t_c7b3fb35 — Synthesize proxy approximation research findings across all
researched database categories into a unified comparison matrix and industry
assessment.

Research base: six completed research notes covering PostgreSQL (t_9fe0b568),
MySQL/MariaDB (t_6f5097bc), Amazon Redshift (t_7f188f7b), AWS Athena
(t_4e7a5728), Azure Synapse (t_66c2feb4), and Microsoft Fabric (t_52851042).

Coverage gaps this document explicitly acknowledges: HTAP systems (TiDB,
SingleStore, CockroachDB), standalone NoSQL databases (MongoDB, Cassandra,
DynamoDB, Elasticsearch as a standalone), and LLM inference pattern research
as a first-class topic. These categories appear in the original task scope but
are not covered by the six completed research notes available at synthesis time.
Any synthesis claims about those categories are flagged as gap/inference rather
than evidence-backed findings.

Stack constraint reminder throughout: Python + SQL glue; LM Studio (local) or
OpenRouter (cloud) for LM/embedding providers; Docker/Terraform for infra;
Spark only if data volume demands it. No Ollama, no raw vendor SDKs.

---


## 1. The central finding: two fundamentally different semantic query regimes

Before any comparison matrix, the most important synthesis finding is that the
six researched systems fall into two fundamentally different regimes for
"semantic querying" — and conflating them leads to wasted experiment design
effort.

Regime A — Vector similarity is the primary semantic mechanism:
  The system stores embedding vectors and retrieves rows by distance/similarity.
  The user's question is first turned into an embedding; retrieval finds nearby
  embeddings. This requires: a vector column type, a distance operator, and
  ideally an ANN index (HNSW, IVFFlat, DiskANN) for sub-linear query time.
  PostgreSQL + pgvector is the flagship example. This regime works well when the
  corpus is rich in unstructured or semi-structured text where meaning matters
  more than exact terms.

Regime B — NL-to-SQL is the primary semantic mechanism:
  The system's data is structured/tabular. The semantic step translates a
  natural-language question into SQL; the SQL then runs normally. No embeddings
  of the corpus are required — only an embedding (or LLM call) for the query
  itself to guide SQL generation. AWS Athena is the flagship example: it has no
  vector support but NL-to-SQL is the primary and AWS-endorsed semantic path.
  This regime works well when the corpus is relational and the user wants
  answers to business questions ("show me Q3 sales by region"), not semantic
  nearest-neighbor retrieval.

Most of the six researched systems support one regime well and the other
poorly or not at all. Understanding which regime a use case calls for is the
prerequisite decision — it determines which system and which experiment design
is appropriate. The synthesis below maps each system to its regime(s).


---


## 2. Native vector/ANN capability matrix

This matrix summarizes what each system actually provides for vector storage
and nearest-neighbor retrieval, grounded in the source research notes.

System              | Vector col type | Distance fn | ANN index type    | Hybrid (vec+BM25) | Notes/constraints
--------------------|-----------------|-------------|-------------------|-------------------|-----------------
PostgreSQL+pgvector | vector, halfvec | cosine,L2,IP| HNSW, IVFFlat     | RRF (tsvector)    | Established; best-benchmarked
MariaDB 11.8        | VECTOR(N)       | cosine, L2  | HNSW (built-in)   | RRF (FULLTEXT)    | Self-hostable; ACID; SIMD
MySQL Community 9.x | VECTOR(N)       | NONE        | NONE              | tf-idf only       | Storage type only; ANN must be application-side
MySQL HeatWave      | VECTOR(N)       | cosine,L2   | HNSW (auto)       | BM25 (ML_RAG)     | Managed cloud (OCI/AWS/Azure) only
Amazon Redshift     | SUPER (JSON)    | via SQL UDF | K-Means (manual)  | none native        | No native vector type; Python UDFs deprecated Jun 2026
AWS Athena          | NONE            | NONE        | NONE              | NONE              | S3 scan engine; vector not architecturally feasible
Azure Synapse Ded.  | NONE            | NONE        | NONE              | NONE              | No vector features; Microsoft investment is in Fabric DW
Azure Synapse Svrl. | NONE            | NONE        | NONE              | NONE              | Stateless query layer; no persistent storage for indexes
Fabric Eventhouse   | dynamic (BF16)  | cosine (KQL)| NONE (brute-force)| none native        | Distributed exhaustive scan; not ANN; no HNSW
Fabric DW (T-SQL)   | VECTOR(N)       | VECTOR_DISTANCE| DiskANN (GA/preview)| (via Fabric AI) | GA/preview rollout; not independently benchmarked yet
Fabric Cosmos DB    | vector field    | cosine,L2   | diskANN (1000+ vec)| BM25+RRF native  | NoSQL document store; not a relational SQL engine

Status classification per the research notes:
  Established + independently benchmarked: PostgreSQL + pgvector
  Established but managed-cloud-only: MySQL HeatWave, Redshift ML+Bedrock
  Established but brute-force only (not ANN): Fabric Eventhouse
  Active research / GA rollout (not yet independently benchmarked): Fabric DW DiskANN
  Confirmed absence (not a gap that will be filled by minor versions): Redshift, Athena, Synapse dedicated/serverless


---


## 3. NL-to-SQL capability matrix

System              | NL-to-SQL path           | API/programmatic? | Key accuracy lever       | Status
--------------------|--------------------------|-------------------|--------------------------|--------
AWS Athena          | External LLM + Glue metadata | Yes (Python+boto3)| Metadata enrichment      | Established; reference implementations
Amazon Redshift     | Amazon Q Generative SQL  | No (UI only)      | Custom context JSON       | Established; hard to benchmark programmatically
Azure Synapse       | Not directly supported   | N/A               | N/A                      | Gap; Fabric Data Agent covers Fabric DW, not Synapse
Microsoft Fabric DW | Data Agent (GA + preview)| Yes (Python SDK)  | Schema descriptions; example queries | GA (NL2SQL); Preview (Advanced)
MySQL HeatWave      | sys.NL_SQL stored proc   | Yes (SQL call)    | Schema metadata, scope restriction | Established; managed cloud only
MySQL Community     | External LLM call        | Yes (Python+LLM)  | Same levers as Athena    | Active research; no built-in
PostgreSQL          | External LLM call (pgai unmaintained) | Yes (Python+LLM) | Schema context, few-shot | Active research; pgai discontinued

Cross-cutting finding on NL-to-SQL accuracy:
  The metadata quality finding from the Athena research (t_4e7a5728, section 2)
  is the most important accuracy lever across ALL systems, not just Athena. This
  is an established result from multiple AWS reference implementations: column
  descriptions, enumerated values for categorical columns, PK/FK relationship
  encoding, and partition hints are each documented to materially improve
  SQL generation accuracy for data lake/warehouse schemas. The Spider benchmark
  (87% execution accuracy for SuperSQL) vs BIRD (62.66% for the same system)
  illustrates how clean academic schemas diverge from real enterprise schemas.
  No system's NL-to-SQL accuracy can be taken at face value on a benchmark
  without knowing how well the test schema's metadata is documented.


---


## 4. Stack compatibility matrix

How feasible is each system with the locked stack (Python + SQL + Docker/Terraform,
LM Studio local or OpenRouter cloud, no Ollama, no raw vendor SDKs)?

System              | Vector search feasibility | NL-to-SQL feasibility | Key friction point
--------------------|---------------------------|----------------------|--------------------
PostgreSQL+pgvector | HIGH - Docker native       | HIGH - Python glue   | None; reference case
MariaDB 11.8        | HIGH - Docker native       | HIGH - Python glue   | MySQL/MariaDB connector choice
MySQL Community 9.x | MODERATE - no ANN, Python cosine | HIGH - Python glue | ANN must be application-side
AWS Athena          | LOW - architectural limit  | HIGH - boto3 native  | Need AWS account + Glue catalog
Amazon Redshift     | MODERATE - Lambda UDF path | LOW - Q is UI-only   | AWS account; Lambda infra; Python UDFs deprecated
Azure Synapse       | LOW - no vector features   | N/A                  | Fabric DW is the right target instead
Fabric Eventhouse   | MODERATE - need Fabric cap | N/A                  | Fabric capacity required; ai_embeddings needs Azure OpenAI; workaround: Python-generate + insert
Fabric DW           | MODERATE-HIGH - T-SQL DiskANN | MODERATE - SDK + Fabric cap | Fabric capacity required; still rolling out
Fabric Cosmos DB    | MODERATE - NoSQL SDK       | N/A                  | Fabric capacity; Cosmos DB SDK; schema migration from Delta Lake
MySQL HeatWave      | LOW - managed cloud only   | LOW - managed cloud  | OCI/AWS HeatWave instance required

HIGH = fully achievable within locked stack today without major additional infra
MODERATE = achievable but requires non-trivial additional infra or workarounds
LOW = feasible in theory but blocked by managed-cloud-only or architectural constraints


---


## 5. Capability gaps by category

This section documents confirmed gaps — capabilities the research found absent
that are not expected to be filled in the near term.

Redshift gap (permanent for current architecture):
  No native vector column type, no ANN index. The community workaround (SUPER+SQL
  cosine with K-Means IVF partitioning) has no published recall benchmark. The
  architectural reason is that Redshift is a columnar MPP data warehouse; adding
  an ANN index to a distributed columnar storage model is a materially harder
  engineering problem than adding it to a row-store database. AWS has not
  confirmed a vector index roadmap for Redshift, even as RDS/Aurora (pgvector),
  DocumentDB, DynamoDB, and MemoryDB all gained native vector search. This is a
  legitimate gap, not a future-version hint.

Athena gap (architectural):
  Athena cannot support vector indexing because it is a serverless S3 scan engine.
  Adding a vector index would require a fundamentally different storage model. The
  Athena OpenSearch connector does not map knn_vector fields (GitHub issue #3315,
  still unresolved). The only viable path forward is external vector DB + Athena
  as structured query layer, joined at the Python application layer.

Azure Synapse gap (product direction):
  Microsoft has explicitly stated that native vector features (VECTOR type,
  DiskANN) are being built for Fabric DW and Azure SQL, not for Synapse dedicated
  or serverless pools. The Fabric blog (2025) confirms Synapse is in maintenance
  mode. For any new work needing native vector on Microsoft infrastructure, Fabric
  DW is the correct target — not Synapse.

MySQL Community gap (by design, not oversight):
  MySQL 9.x ships the VECTOR type but deliberately omits distance functions and
  ANN indexes in the Community edition. The full stack (HNSW, BM25 hybrid,
  NL2SQL) lives exclusively in MySQL HeatWave (managed cloud) or MySQL AI
  (on-premises commercial product). Third-party plugins (MyVector) exist but
  require compiling against MySQL source and have an in-memory index design with
  no incremental update path.

Fabric Eventhouse ANN gap (design choice, not bug):
  Eventhouse's vector search model is parallelized exhaustive scan distributed
  across cluster shards. It is explicitly not an HNSW or IVF approximate index.
  At moderate scale (tens to low millions of vectors) this is fast per Microsoft
  documentation, but there is no independent benchmark at scale comparing it to
  an ANN index. For sub-50ms latency at 10M+ vectors, this design has not been
  validated publicly.

Hybrid search gap across most non-PostgreSQL systems:
  Genuine BM25 + vector hybrid search with reciprocal rank fusion (RRF) — the
  pattern that independently improves over both pure-vector and pure-keyword —
  is available natively in very few of the researched systems:
    - PostgreSQL (tsvector RRF with pgvector) — established
    - MariaDB 11.8 (FULLTEXT + VECTOR INDEX RRF) — established, self-hostable
    - Microsoft Fabric Cosmos DB (BM25 + diskANN RRF) — established but NoSQL
    - MySQL HeatWave (ML_RAG BM25+vector) — established but managed cloud only
  All other researched systems require application-layer fusion (Python RRF with
  separately fetched scores), which adds latency and code complexity.


---


## 6. Use-case decision matrix

Which system (or architecture) best fits which use case, given the evidence?

Use case: Self-hosted semantic similarity search (ANN over text corpus)
  Winner: PostgreSQL + pgvector (HNSW)
  Why: Most comprehensively benchmarked ANN system; Docker-native; HNSW and
  IVFFlat with established tuning guidance (m=16, ef_construction=64 as starting
  defaults per AWS benchmark); halfvec reduces storage ~50% with near-zero recall
  loss on tested embedding distributions.
  Runner-up: MariaDB 11.8 (if already in the MySQL ecosystem; HNSW, no extension
  install, ACID, Docker-native). Self-hostable alternative without the extension
  install step that pgvector requires.
  Avoid: MySQL Community 9.x (no ANN), Redshift, Athena, Synapse (all confirmed gaps).

Use case: Hybrid search (semantic + exact-term/keyword)
  Winner: PostgreSQL + pgvector + tsvector RRF (established mechanism, testable
  pattern per t_9fe0b568 section 3). ParadeDB pg_search as a follow-on if true
  BM25 quality on the keyword leg matters.
  Close alternative: MariaDB 11.8 native RRF (VECTOR INDEX + FULLTEXT in one
  query, no application-layer fusion needed). This is architecturally cleaner than
  the Postgres RRF SQL pattern. Vendor benchmarks claim performance advantages, not
  independently verified.
  Managed-cloud alternative: MySQL HeatWave (sys.ML_RAG) or Fabric Cosmos DB
  (RANK RRF with VECTORDISTANCE + FULLTEXTSCORE) — both have genuine native hybrid
  search but are not self-hostable.
  Avoid: MySQL Community (tf-idf only, no in-DB ANN for vector leg), Redshift,
  Athena, Synapse, Fabric Eventhouse (cosine scan only, no BM25).

Use case: Natural language querying over structured tabular/analytical data (NL-to-SQL)
  AWS ecosystem: AWS Athena + external LLM + Glue metadata enrichment. This is
  the established, reference-implemented path on AWS. Primary accuracy lever is
  metadata quality (column descriptions, value enumerations, PK/FK encoding,
  partition hints). Self-correction loop (feed Athena error back to LLM) catches
  dialect/syntax errors. Presto/Trino SQL dialect quirks are known failure modes.
  Microsoft ecosystem: Microsoft Fabric Data Agent (GA NL2SQL or Advanced NL2SQL
  preview). Evaluation SDK enables programmatic accuracy measurement. Uses Microsoft's
  internal LLM — not substitutable with LM Studio/OpenRouter. Requires Fabric
  capacity (F2+ minimum).
  Programmatic / stack-compatible (no managed LLM dependency): Python-glue NL-to-SQL
  with LM Studio or OpenRouter. Works against any database with a Python SQL
  connector. Primary variables: schema prompt quality and self-correction loop
  design. This is the path most compatible with the locked stack; build it once,
  reuse against different backends.
  Avoid for NL-to-SQL: Amazon Q Generative SQL in Redshift (UI-only, not
  programmatically benchmarkable); Synapse (no integrated solution).

Use case: Large-scale analytics (data warehouse) with semantic enrichment
  AWS: Hybrid Redshift + OpenSearch. This is AWS's own architectural recommendation,
  documented in their prescriptive guidance. Redshift handles structured SQL
  analytics; OpenSearch handles ANN-indexed semantic retrieval. Python orchestration
  joins results. Higher operational complexity (two data stores to sync).
  Microsoft: Fabric Eventhouse (KQL cosine scan) for moderate-scale real-time
  vector search alongside Fabric DW for structured queries. At very large scale
  (10M+ vectors), the distributed scan approach in Eventhouse is not independently
  benchmarked and the Fabric DW DiskANN index is a better fit once it reaches
  broader GA availability.
  Minimal/self-hosted: PostgreSQL + pgvector (HNSW) handles surprisingly large
  corpora before requiring sharding — the halfvec + binary quantization pattern
  (two-pass candidate filter then rerank) extends to 100M-vector scale on the
  right hardware per AWS's VectorDBBench results.

Use case: Serverless/cost-minimal semantic queries over a data lake
  The only viable architecture here is NL-to-SQL (Regime B), not vector
  similarity (Regime A). AWS Athena provides this. Vector similarity requires
  persistent index storage that serverless query engines (Athena, Synapse
  serverless pool) structurally cannot provide. If semantic similarity IS
  required at low cost, SQLite with sqlite-vss in a Lambda function (as
  documented by the tecracer Athena research [t_4e7a5728, section 3]) provides
  a lightweight in-process vector index for small corpora.

Use case: Document/unstructured content retrieval with structured metadata filtering
  Best fit: PostgreSQL + pgvector + RRF hybrid, or Azure AI Search + OneLake
  (files only, not Delta tables) for Microsoft ecosystem. The "fan-out then
  filter" pattern (ANN search returns candidate IDs, SQL filters on structured
  metadata for those IDs) works cleanly with pgvector. For Microsoft, Azure AI
  Search with the OneLake files indexer (HNSW + BM25 + RRF + neural reranker)
  is the most capable option for document retrieval, at the cost of an additional
  Azure service dependency.


---


## 7. Industry assessment: biggest blockers to proxy approximation adoption

"Proxy approximation" in the context of semantic querying — using an LM to
approximate a query's meaning and retrieve by that approximation rather than by
exact syntax — faces a specific set of adoption blockers that are distinct from
the general "vector database adoption" narrative. This section assesses them
based on what the six research notes reveal across systems.

Blocker 1 (biggest): No native semantic query layer in analytical/data warehouse systems
  This is the most consistent finding across Redshift, Athena, and Azure Synapse.
  The platforms that hold most enterprise analytical data have NO native vector or
  semantic retrieval. The consequence is that proxy approximation requires:
    (a) adding a second system (external vector DB, OpenSearch, pgvector on a
        separate Postgres instance) as a semantic retrieval layer, then
    (b) joining the semantic results back to the analytical system at the
        application layer.
  This architectural separation is documented, production-grade, and recommended
  by cloud vendors themselves — but it is operationally heavier than a single-
  system solution. The adoption blocker is not a capability gap in any single
  system; it is the operational cost of running and synchronizing two systems.
  Until Redshift adds a native vector index (no roadmap confirmation found) or
  until Fabric DW's DiskANN reaches broad GA with independent benchmarks, this
  bifurcation is the primary adoption obstacle for analytical workloads.

Blocker 2: Metadata quality determines NL-to-SQL accuracy more than model choice
  For Regime B (NL-to-SQL), the largest empirical factor documented across all
  researched systems is not which LLM is used, but how well the schema metadata
  is documented. This is established by AWS reference implementations for Athena
  (t_4e7a5728, section 2) with concrete before/after examples: wrong table
  joins, wrong filter values, and missing partition pruning all trace back to
  inadequate Glue catalog metadata, not to LLM capability. This is a high-value
  finding because it implies that the ROI on investing in schema metadata quality
  (column descriptions, sample values, PK/FK relationships, partition hints)
  exceeds the ROI on upgrading the LLM for most real-world enterprise schemas.
  The adoption blocker is organizational: maintaining high-quality metadata on
  evolving schemas is a data engineering practice problem, not a technology gap.

Blocker 3: Hybrid search is better than either pure vector or pure keyword, but
  most systems require application-layer fusion to achieve it
  The research across all six notes consistently points toward hybrid search
  (vector + BM25 or tf-idf) as superior to either mode alone, especially for
  corpora where some queries have exact-term answers and others require semantic
  understanding. However, only four of the studied systems offer native hybrid
  search with RRF (PostgreSQL, MariaDB 11.8, MySQL HeatWave, Fabric Cosmos DB).
  All others require the application layer to:
    (i)  run the vector similarity query
    (ii) run the keyword/full-text query
    (iii) fuse the ranked results using RRF in Python code
  Application-layer RRF is documented and working, but it adds code complexity,
  two round-trips to the database, and latency. The adoption blocker is: most
  teams default to "just vector search" and miss the recall gains from hybrid
  fusion, or implement an ad-hoc fusion that is not as principled as RRF.

Blocker 4: The "managed cloud only" wall for full-featured semantic stacks
  The most fully-integrated semantic query stacks — MySQL HeatWave (HNSW +
  BM25 + NL2SQL all in-database) and Microsoft Fabric's Data Agent (NL2SQL with
  embedding-based example retrieval) — are managed cloud products that cannot
  be self-hosted or substituted with LM Studio/OpenRouter as the LLM backend.
  For teams constrained to self-hosted or cost-sensitive deployments:
    - HeatWave features are unavailable on Community MySQL.
    - Fabric Data Agent uses Microsoft's own LLM, not configurable.
    - Fabric Eventhouse's ai_embeddings plugin requires Azure OpenAI.
  The result is a two-tier ecosystem: organizations on major cloud platforms get
  turnkey semantic stacks; self-hosted or multi-cloud teams assemble the same
  capabilities from components (pgvector + Python glue + LM Studio). The
  component path works and is compatible with the locked stack, but it requires
  more integration work.

Blocker 5: Absence of independent recall benchmarks for most systems
  PostgreSQL + pgvector is the one system with published, reproducible,
  third-party benchmarks of ANN recall and latency (AWS, Google Cloud, Neon,
  VectorDBBench). Every other researched system has at minimum one of the
  following problems:
    - No public independent recall benchmark at all (Redshift K-Means IVF,
      Fabric Eventhouse distributed scan at scale)
    - Vendor-only benchmarks without independent reproduction (MariaDB 11.8
      claims it beats pgvector, Pinecone, Qdrant, and Milvus; not reproduced)
    - Preview/GA rollout status with no peer-reviewed evaluation yet
      (Fabric DW DiskANN, Advanced NL2SQL)
  This makes it genuinely difficult to choose between systems based on performance.
  The practical consequence: any team adopting a non-pgvector system as their
  semantic retrieval layer should budget for running their own recall and latency
  benchmarks rather than relying on vendor claims.

Blocker 6: LLM inference cost and latency on the critical query path
  For Regime A (vector similarity), the LLM call happens once at query time to
  embed the user's question. This is fast (<100ms for most embedding models). For
  Regime B (NL-to-SQL), the critical path includes an LLM call that may take
  500ms–5s depending on model size and whether a self-correction loop fires. This
  is a latency blocker for interactive applications. The research notes document
  this but do not include independent measurements for the program's specific
  models (LM Studio local vs. OpenRouter cloud). Benchmarking the actual LLM
  latency for the models the program uses — and deciding whether to optimize
  for local (LM Studio, lower latency, lower token cost, GPU-dependent) vs.
  cloud (OpenRouter, predictable latency, per-token pricing) — is an unsolved
  empirical question for the program. This is a hypothesis: I expect local
  LM Studio embedding latency to be 30–200ms for a sub-2B embedding model on
  a reasonably capable GPU, and OpenRouter cloud to be in the 100–500ms range
  depending on provider load. These are not measured numbers.


---


## 8. Implementation priorities: what to build first

These are ordered by expected return on investment given the locked stack,
not by novelty or technical complexity.

Priority 1 (immediately feasible, highest evidence backing):
  PostgreSQL + pgvector HNSW baseline — the reference Regime A experiment.
  Build this first because: (a) it is the most comprehensively benchmarked system,
  (b) Docker deployment is trivial, (c) it gives the program a concrete
  recall/latency baseline against which all other systems can be compared.
  Measurement: HNSW vs IVFFlat recall@K and p50/p99 latency using the program's
  own LM Studio embedding model (not borrowed benchmarks from OpenAI/Cohere
  embeddings, which may differ in distribution).
  Companion experiment: halfvec quantization (same corpus, compare storage,
  recall, latency). Decision output: whether halfvec is a safe default going
  forward.

Priority 2 (immediately feasible, fills the biggest gap for analytical systems):
  NL-to-SQL metadata quality ablation on AWS Athena or a simpler SQL backend.
  Build this second because: (a) it tests Regime B, complementing Priority 1's
  Regime A focus; (b) metadata quality is documented as the dominant accuracy
  lever, and validating this on the program's own schema gives an actionable
  metric for subsequent NL-to-SQL work; (c) it requires no additional infra
  beyond what is already in the AWS stack (Glue, Athena, boto3, Python).
  Measurement: execution accuracy on a 20–30 question set, comparing bare vs.
  enriched Glue metadata. Self-correction loop: log iteration count and error
  types per query.

Priority 3 (moderate infra, high value for hybrid search):
  Hybrid search RRF (PostgreSQL tsvector + pgvector) — tests whether hybrid
  consistently beats pure-vector on a query set with both exact-term and paraphrase
  queries. This validates the claim in section 7 (Blocker 3) that the recall gain
  from hybrid fusion is real for the program's specific data and query patterns.
  Do not rely on the single anecdotal percentage from one team's blog post; measure
  on the program's own data.

Priority 4 (moderate infra, important for decision-making):
  MariaDB 11.8 HNSW vs PostgreSQL + pgvector head-to-head on the same corpus and
  query set. MariaDB 11.8 is the only self-hosted system that bundles both ANN
  and BM25 hybrid search natively without any extension install step. Vendor
  benchmarks claim performance advantages; the program can test whether those
  claims hold on its own embedding model and query distribution. Docker deployment
  is equally simple for both.

Priority 5 (higher infra, AWS ecosystem):
  Redshift K-Means IVF recall benchmark. This is the critical unknown for the
  "keep it in Redshift" path: no published recall number exists for the K-Means
  SQL approach. Before dismissing Redshift for semantic retrieval, run this
  experiment to get a concrete recall@10 number at a realistic corpus size
  (50K–500K rows). If recall is <80%, the external vector store path (Direction C
  in t_7f188f7b) is confirmed necessary.

Priority 6 (Fabric capacity required, flag before scheduling):
  Microsoft Fabric Eventhouse and Fabric DW DiskANN experiments. These require
  a Fabric capacity license (F2+ minimum) that may not be in the current
  environment. DevOps should scope whether a Fabric trial is available before
  Data Scientist time is committed. If available, the Eventhouse distributed scan
  latency measurement (Experiment A in t_52851042) and Fabric DW DiskANN recall
  (Experiment 8.3 in t_66c2feb4) give the Microsoft ecosystem's best answer to
  Priority 1's pgvector baseline.

Explicitly lower priority (diminishing returns or high infra cost):
  - LSH-in-Athena workaround (confirmed limited viability; tecracer author
    themselves abandoned it)
  - MySQL HeatWave experiments (managed cloud only, outside locked stack)
  - Azure AI Search OneLake indexer (external service, files-only limitation)
  - MySQL Community third-party ANN plugins (high build cost, in-memory risk)


---


## 9. Cross-cutting findings (not system-specific)

Finding A — The "two-system join" pattern is universal for analytical platforms
  Every analytical/data-warehouse platform that lacks native vector support
  (Redshift, Athena, Synapse) converges on the same architecture: an external
  vector store handles ANN retrieval and returns candidate IDs; the analytical
  platform filters and enriches by those IDs via SQL. This is AWS's and
  Microsoft's own recommended pattern, not an improvised workaround. The
  implication: teams should design for this pattern explicitly and measure the
  latency of the "join step" (how much latency does the second SQL query add
  on top of the ANN query?). The Athena experiment 8.3 (t_4e7a5728) and the
  Redshift Direction C (t_7f188f7b) both test exactly this.

Finding B — Embedding generation is always external for non-managed-cloud systems
  With the exception of MySQL HeatWave, Fabric Eventhouse (slm_embeddings_fl,
  January 2026), and Fabric DW (AI_GENERATE_EMBEDDINGS in preview), every
  researched system requires embeddings to be generated outside the database
  in Python and loaded in. This is not a limitation specific to the locked stack's
  LM Studio/OpenRouter constraint — it would be true even with Azure OpenAI.
  The research confirms: for self-hosted or multi-cloud deployments, batch
  embedding generation in Python + storage in the database is the established
  production pattern. In-database embedding generation is an emerging capability
  limited to specific managed platforms.

Finding C — Self-correction loops are an established NL-to-SQL component
  Every NL-to-SQL reference implementation reviewed (Athena t_4e7a5728, MySQL
  HeatWave t_6f5097bc, Redshift t_7f188f7b, Fabric t_52851042) includes a
  self-correction or validation step: the generated SQL is submitted to the
  database; if it returns an error, the error is fed back to the LLM for
  correction. AWS documents this as having "negligible cost compared to value
  delivered" for dialect and syntax errors. The research notes consistently
  flag that self-correction handles syntax errors but does NOT fix semantic
  errors (valid SQL that answers a different question). Logging self-correction
  iteration counts and error types per query is a recommended measurement in
  every system's experiment design.

Finding D — The BM25 vs tf-idf distinction matters for hybrid search quality
  PostgreSQL's built-in tsvector ranking (ts_rank) is not BM25 — it is tf-idf
  based and generally weaker for enterprise search use cases (t_9fe0b568,
  section 4). MySQL's FULLTEXT is also tf-idf (t_6f5097bc, section 6). True
  BM25 quality on the keyword leg requires either ParadeDB pg_search (Postgres),
  MariaDB 11.8 native FULLTEXT (which uses a different scoring), Fabric Cosmos DB
  BM25, or MySQL HeatWave ML_RAG. For teams building hybrid search where the
  keyword leg matters for recall (exact product IDs, codes, rare proper nouns),
  the difference between tf-idf and BM25 is worth testing, not assuming.

Finding E — pgai (Timescale in-database LLM calls) is unmaintained as of Feb 2026
  This is a currency flag: literature and blog posts widely cite pgai as the
  pattern for in-database LLM calls from Postgres. As of February 2026, the pgai
  repository banner explicitly marks it as no longer maintained. Any experiment
  design that references pgai should use the lower-risk alternative: a Postgres
  function or trigger calling the LM Studio/OpenRouter endpoint directly via
  the Postgres HTTP extension (Crunchy Data pattern), or application-layer
  Python glue, rather than depending on pgai's continued existence.


---


## 10. Coverage gaps: categories not researched

The following categories are identified in the synthesis task as required but
not covered by the six available research notes. The synthesis cannot make
evidence-backed claims for them; they are flagged as genuine research gaps.

HTAP (Hybrid Transactional/Analytical Processing):
  Systems like TiDB, SingleStore (formerly MemSQL), and CockroachDB are designed
  to handle both OLTP and analytical workloads in a single system. Their vector
  search capabilities, NL-to-SQL integrations, and hybrid search support are not
  researched in any of the six available notes. SingleStore in particular has
  marketed vector search capabilities; TiDB has added AI features. These would
  be important additions to the comparison matrix, especially for use cases that
  need real-time updates alongside semantic retrieval.

Standalone NoSQL databases:
  MongoDB (vector search via Atlas Vector Search with HNSW), Cassandra/DataStax
  (vector search in recent versions), Elasticsearch/OpenSearch as a primary store
  (not just as a co-deployed companion as in the Redshift architecture), and
  Redis (with RedisSearch/RediSearch vector index) are each significant platforms
  for semantic workloads that are not represented in the research notes.
  Specifically: Elasticsearch/OpenSearch's HNSW + BM25 hybrid search is arguably
  the most widely deployed semantic search stack in production, and its absence
  from the comparison matrix is a significant gap.

LLM inference patterns as a first-class research topic:
  The task scope includes "synthesize LLM inference patterns research" but no
  dedicated research note on LLM inference patterns exists in the repository at
  synthesis time. The research notes include LLM inference as a component of
  specific system capabilities (Redshift ML + Bedrock, Fabric Data Agent,
  HeatWave NL_SQL) but not as a cross-system analysis of: inference cost per
  query, latency profiles for different model sizes in NL-to-SQL, local
  (LM Studio) vs cloud (OpenRouter) latency tradeoffs, or context window
  management for large schema prompts. This gap means the implementation team
  does not yet have a principled guide to LLM selection and configuration for
  the NL-to-SQL path, beyond what is embedded in individual system notes.


---


## 11. Summary: locked architectural decisions

These are decisions that the research evidence supports strongly enough to
treat as settled for experiment design purposes, rather than leaving as open
variables.

Decision 1 — PostgreSQL + pgvector (HNSW) is the reference Regime A baseline.
  Rationale: most comprehensively benchmarked ANN system, Docker-native, well-
  understood tuning parameters. All other systems' vector search results should
  be compared against pgvector HNSW on the same corpus as the baseline. This is
  not a recommendation to use Postgres in production; it is a measurement anchor.

Decision 2 — Metadata quality is the most important accuracy investment for NL-to-SQL.
  Rationale: established across multiple AWS reference implementations. Before
  choosing an LLM, before tuning self-correction loop parameters, and before
  testing multiple models: invest in schema metadata quality (column descriptions,
  sample categorical values, PK/FK relationships, partition hints). This applies
  regardless of backend (Athena, Redshift, Fabric, MySQL, Postgres).

Decision 3 — Use Lambda UDFs (not Python UDFs) for any Redshift similarity compute code.
  Rationale: Redshift Python UDF creation was blocked as of October 2025; existing
  Python UDFs stop executing June 30, 2026. Lambda UDFs are the production path.
  Building on Python UDFs today means migrating under deadline.

Decision 4 — Do not build natively against Azure Synapse dedicated or serverless pool
  for vector features. Target Fabric DW instead.
  Rationale: Microsoft's confirmed product direction. Synapse dedicated pool has no
  VECTOR type and no ANN index, with no Microsoft commitment to add them. Fabric DW
  has the VECTOR type and DiskANN index in GA/preview rollout. Any Microsoft-
  ecosystem native vector experiment should target Fabric DW, not Synapse.

Decision 5 — For self-hosted deployments, MariaDB 11.8 is a viable alternative to
  PostgreSQL + pgvector when the MySQL ecosystem is preferred.
  Rationale: MariaDB 11.8 provides native HNSW (no extension install), ACID
  consistency, BM25+vector hybrid via RRF, SIMD acceleration, and Docker
  deployability. It is the closest self-hosted equivalent to pgvector in the
  MySQL family. Vendor benchmarks claim performance advantages; these should be
  independently verified on the program's own data before treating them as settled.

Decision 6 — pgai is not a viable build-on dependency as of February 2026.
  Rationale: confirmed unmaintained per the repository's own banner. Use the
  Crunchy Data HTTP extension pattern or application-layer Python glue instead
  for in-database LLM calls from Postgres.


---


## Sources

All citations are inherited from the six source research notes. The synthesis
introduces no new primary sources; claims in this document map back to
citations in the following files in this repository:

  research-notes/t_9fe0b568-semantic-querying-postgres.md (PostgreSQL)
  research-notes/t_6f5097bc-mysql-semantic-queries-with-lms.md (MySQL/MariaDB)
  research-notes/t_7f188f7b-redshift-semantic-querying.md (Amazon Redshift)
  research-notes/t_4e7a5728-athena-semantic-querying-with-lms.md (AWS Athena)
  research-notes/t_66c2feb4-azure-synapse-semantic-querying-lms.md (Azure Synapse)
  research-notes/t_52851042-microsoft-fabric-semantic-querying.md (Microsoft Fabric)
