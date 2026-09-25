# Proxy Approximation for Semantic Querying in NoSQL Systems

Task: t_095f32fc -- Research proxy approximation capabilities for semantic querying in
NoSQL systems: MongoDB, Elasticsearch, DynamoDB, Cassandra, Redis, Weaviate, Milvus.

"Proxy approximation" here means any technique that uses a cheaper surrogate computation
(HNSW graph traversal, IVF cluster restriction, quantized distance, sparse learned expansion)
to approximate the exact nearest-neighbor result in embedding space, trading provable
exactness for practical latency and cost. This is the engine-level mechanism that makes
semantic search feasible at scale.

Scope note: findings are grouped into Established / Active-research / Hypothesis per the
program's workflow. LM/embedding provider policy for any experiment from this doc:
LM Studio (local) or OpenRouter (cloud) only.

---

## 1. MongoDB Atlas Vector Search

### 1.1 Established: HNSW via Lucene, aggregation-stage API

MongoDB Atlas Vector Search exposes HNSW through a $vectorSearch aggregation stage.
The index is a Lucene HNSW graph; the API is declarative (index definition JSON, aggregation
pipeline stage). Supported since Atlas Search, broadly available as of 2023 and materially
improved in 2024-2025.

Key parameters and their costs (documented in Atlas docs and analyzed in a detailed public
math post [1]):

  - numCandidates: beam width at query time; paid per query; useful range is roughly
    10x-20x the requested limit. Recall climbs steeply at first then flattens -- tune by
    measuring against an exact: true baseline, not by intuition.
  - efConstruction (maxEfConstruction in Atlas): one-time build cost; higher values
    improve graph quality permanently; be generous here, not at numCandidates.
  - maxConnections (M): edges per node; higher M improves recall but increases RAM.
    Defaults (M=16, efConstruction=150) are Atlas's recommended starting point.

Distance metrics: euclidean, cosine, dotProduct. On unit-normalized vectors all three
produce identical rankings (they differ only by a monotone transform); for un-normalized
vectors dotProduct rewards magnitude over semantic closeness [1].

Index build is O(N log N); search complexity is O(log N * d). For N=5M, d=1536, fp32:
vectors alone need ~30.7 GB + graph ~0.68 GB -- HNSW must reside in RAM for latency
guarantees [1]. Atlas requires Dedicated Search Nodes to isolate this from operational
database memory.

Exact-search mode (exact: true) is available for small or heavily-filtered collections
and falls back to O(N*d) brute force.

Sources:
[1] aicassindra.com/blogs/transformer_math/tm_atlas_vec_math.html (detailed math post
    covering HNSW internals, quantization cost model, and filtering mechanics; not a
    peer-reviewed paper but a carefully derived engineering analysis)
[2] MongoDB Atlas Vector Search docs -- mongodb.com/docs/vector-search/

### 1.2 Established: quantization (scalar + binary) for memory/cost reduction

Atlas supports two quantization levels in the vector index definition:

  - scalar quantization (int8): ~4x storage reduction, recall typically >95% vs fp32.
  - binary quantization: ~32x reduction from fp32; recall ~90%, distribution-dependent.

For a 20M-vector/1536-dim fp32 index: 6 search nodes needed. Scalar quantization drops
that to 2 nodes. Binary quantization also reaches 2 nodes. The graph component (~0.68 GB
at fp32 for 5M/1536) is fixed and does not compress, so the floor on savings is set by
graph size, not vector size alone [1].

The vendor recommended pattern for binary quantization: use it for first-pass candidate
filtering, then re-rank top candidates by cosine on scalar/full vectors (same pipeline
as the Postgres pgvector pattern documented in t_9fe0b568).

### 1.3 Established: pre-filtering -- critical gotcha for selective filters

Atlas executes the filter operand inside the $vectorSearch stage as a Lucene pre-filter
during HNSW graph traversal (fields must be declared with type "filter" in the index
definition). Post-filtering (applying a $match stage after $vectorSearch) causes
catastrophic silent recall degradation: with selectivity s=0.001, a numCandidates=10000
(Atlas cap) search expects ~10 survivors -- but you asked for k. The result set is
silently under-populated with no error [1][2].

When selectivity falls below roughly 1%, the HNSW graph itself fragments because too
few nodes satisfy the filter, degrading navigation quality even with pre-filtering.
Atlas documentation recommends switching to exact: true in those cases [2].

### 1.4 Established: hybrid search (semantic + keyword)

Atlas supports both vector search and Atlas Search (full-text BM25/Lucene) as separate
aggregation stages. Combining them requires running both pipelines and fusing results
at the application layer or via a $unionWith/$lookup pattern -- unlike Elasticsearch,
there is no single native combined retriever stage. This is an architectural gap relative
to Elasticsearch's retriever framework.

### 1.5 Gaps / doesn't work

- No native RRF fusion stage in MongoDB aggregation; hybrid ranking must be implemented
  in application code or with a workaround ($unionWith + FULL OUTER JOIN-style merge).
- numCandidates hard cap of 10,000 limits recall recovery for highly selective pre-filters.
- HNSW index must reside in RAM; very large corpora require Dedicated Search Nodes
  (a paid Atlas tier separation from the operational database).
- Cassandra-style partition-key scoping is not available; the HASH scoping that DynamoDB
  added (see section 4) is absent -- all tenant isolation must be handled via filter fields.

---

## 2. Elasticsearch

### 2.1 Established: kNN search on dense_vector fields (HNSW, since 8.0)

Elasticsearch added approximate kNN via dense_vector fields with index: true in version 8.0.
The index algorithm is HNSW. Key query parameters [3][4]:

  - k: final number of nearest neighbors to return (across all shards, merged globally).
  - num_candidates: per-shard beam width; cannot exceed 10,000; defaults to 1.5*k.
  - The shard-level model: each shard finds num_candidates approximate neighbors,
    computes similarity against the query, selects top k per shard, then the coordinator
    merges to find global top k.

Quantization options on dense_vector (as of ES 8.x/9.x, documented in official docs [5]):

  - hnsw: default for byte and bit vectors.
  - int8_hnsw: default for float vectors under 384 dims; ~4x memory reduction (scalar
    quantization to int8).
  - bbq_hnsw (Better Binary Quantization): default for float vectors at 384+ dims;
    ~32x memory reduction (~96%); requires >64 dims; ES 9.x vendor claim of 5x faster
    than OpenSearch at comparable recall (vendor benchmark, not independently verified).
  - int4_hnsw: ~8x reduction, requires even dimension count.
  - Flat variants (flat, int8_flat, int4_flat, bbq_flat): brute-force; suitable for
    small datasets; bbq_disk for disk-backed quantized search (Enterprise subscription).

Rescore_vector (oversampling + rescoring): apply an oversample factor to k at ANN search
time, collect a larger candidate set, then rerank using full-precision vectors. This is
the two-pass approximation-then-refine pattern, same as Redis/Weaviate/pgvector.

### 2.2 Established: ELSER (sparse learned embeddings, no external model needed)

ELSER (Elastic Learned Sparse EncodeR) v2 is GA. It produces sparse vector representations
(expanded term-weight pairs indexed on an inverted index, not a vector graph). This means:

  - No GPU required; CPU inference on Elasticsearch ML nodes.
  - Storage is an inverted index, not HNSW -- behaves like keyword search infrastructure.
  - English-focused; Elastic recommends E5 for multilingual.
  - Requires a dedicated ML node (minimum 4 GB on Elastic Cloud) and a subscription
    tier that includes semantic search [5].
  - Throughput: ~26 docs/sec per allocation (vendor-stated, single allocation).
  - 512 token limit per field.

ELSER is a proxy approximation mechanism distinct from HNSW: instead of graph traversal
over dense vectors, it does inverted-index lookup on learned sparse expansions. This
makes it much more memory-efficient and easier to operate than dense HNSW at the cost
of English-only scope and token limits.

### 2.3 Established: retriever framework + RRF native hybrid search

Since ES 8.16 (GA) the Retrievers framework composes BM25, kNN, and ELSER in a single
declarative query. The rrf retriever natively fuses multiple ranked lists with Reciprocal
Rank Fusion inside the query execution plan [5]. This is native server-side RRF -- no
application-side re-ranking code required, unlike MongoDB.

The semantic_text field (GA since 8.18) wraps auto-chunking, inference endpoint invocation,
and mapping configuration behind a single field type; removes the need for manual ingest
pipelines and explicit dense_vector/sparse_vector mapping [5].

### 2.4 Established: pre-filter vs post-filter behavior

Same two modes as Atlas: pre-filtering restricts graph traversal to matching nodes
(cost independent of selectivity but connectivity degrades as selectivity -> 0);
post-filtering applies filter after kNN and can return fewer than k results with no error.
ES behavior mirrors Atlas on this failure mode [3].

### 2.5 Gaps / doesn't work

- ELSER requires a dedicated ML node and specific subscription tiers; not freely
  available on all deployment options.
- GPU-accelerated inference is not native (ES runs inference on CPU ML nodes by
  default; GPU support requires additional configuration).
- shard-level kNN is approximate per shard before global merge: if relevant results
  are spread unevenly across shards (which is the typical case with large deployments),
  per-shard top-k can miss globally relevant documents. This is an inherent property
  of the distributed sharded ANN model, not an ES-specific bug.
- Reindexing cost when switching embedding models is a stated challenge even in ES's
  own guidance: "Budget for reindexing. Your embedding strategy will change as models
  improve and requirements evolve." [5]

Sources:
[3] Elasticsearch kNN search docs -- elastic.co/docs/solutions/search/vector/knn
[4] Elasticsearch knn query reference -- elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query
[5] datastudios.org/post/elasticsearch-hybrid-search-bm25-dense-vectors-rrf-and-reranking
    (comprehensive summary drawing from official ES docs and release notes)

---

## 3. Amazon DynamoDB

### 3.1 Established (very recent): native vector search via SearchVectors API

DynamoDB added native vector search on August 5, 2026 (confirmed from AWS announcements
and coverage [6][7][8]). Prior to this date, semantic search on DynamoDB data required
replication to OpenSearch or a separate vector database with a synchronization pipeline.

The vector index is a new DynamoDB index type, distinct from GSIs and LSIs:

  - Embeddings are stored as ordinary List-of-Number (L attribute type) on the item;
    no new attribute type.
  - The index is built asynchronously; vectors become searchable in ~136 ms after a
    PutItem call in empirical testing [6] -- eventual consistency, not read-your-own-write.
  - Dimensions: up to 4,096.
  - Distance functions: COSINE, EUCLIDEAN, DOT_PRODUCT (fixed at index creation, immutable).
  - Precision: vectors are stored at f32 internally; float64 inputs lose precision.
    Recall benchmarks should be run against f32 copies, not original float64.
  - Inline filtering: up to 18 INLINE_FILTER attributes, equality filters at search time
    (no range filter support mentioned in available documentation).
  - HASH element: scopes every search to one partition value -- semantic search is bounded
    within a partition, not across the whole table. This is a meaningful architectural
    constraint for cross-tenant or corpus-wide search.
  - Query API: SearchVectors (new), not Query/Scan/PartiQL. No PartiQL support.
  - Capacity mode: on-demand tables only; provisioned mode not supported.
  - Storage: no storage limit; scales horizontally [7].
  - Billing: $0.52/GB vector writes, $0.002/GB vector data examined per search,
    $0.25/GB-month storage (us-east-1 pricing as of announcement).

The ANN algorithm is not disclosed in available public documentation. "Approximate
nearest-neighbor" is confirmed, but the specific index structure (HNSW, IVF, or other)
is not published by AWS [6][7].

### 3.2 What works

- Eliminates the synchronization pipeline between DynamoDB and a separate vector store
  (the primary operational benefit).
- Serverless, no infrastructure to manage, scales automatically.
- Model-agnostic at the storage layer: any embedding model can generate the vectors.
- Filtered ANN search within a partition out of the box.
- Very low latency for within-partition search: empirical measurement of p50 39 ms
  (SearchVectors) vs p50 44 ms (GetItem) on a 1024-dim index [6] -- although this
  is a single practitioner's measurement on a specific dataset, not a published benchmark.

### 3.3 What doesn't work / gaps

- Scope constraint: search is bounded to one HASH partition value per query; cross-partition
  (corpus-wide) approximate search is not supported natively. This is the most significant
  architectural limit for proxy approximation of full-corpus semantic search.
- Eventual consistency with no read-your-own-write guarantee on the vector index.
- On-demand tables only: existing provisioned-capacity tables cannot use vector indexes.
- No range filters in INLINE_FILTER (equality only based on available documentation).
- No PartiQL integration; cannot compose vector search with DynamoDB's query language.
- The ANN algorithm's tunability is unknown (no efConstruction/numCandidates equivalent
  exposed yet in public documentation as of the task date).
- Very new feature (August 2026): limited independent benchmarks and production case studies
  available; treat vendor claims about latency and scale as preliminary.

Sources:
[6] dynotable.com/learn/dynamodb-vector-search (detailed technical walkthrough with
    empirical latency measurements; practitioner post, not a peer-reviewed paper)
[7] AWS announcement via wpnews.pro/news/aws-introduces-native-vector-search-for-dynamodb
[8] infoq.com/news/2026/08/aws-dynamodb-vector-search/

---

## 4. Apache Cassandra

### 4.1 Established: vector search via SAI (Storage-Attached Indexing), JVector

Cassandra 5.0 added vector search using Storage-Attached Indexing (SAI), with JVector
as the underlying ANN algorithm. JVector is described in Cassandra documentation as
a close cousin of HNSW, inspired by DiskANN for disk-backed graph storage [9][10].

Key properties:
  - CQL syntax: ORDER BY <vector_col> ANN OF [float, ...] LIMIT n;
  - Index creation: CREATE INDEX ... USING 'sai'
  - Similarity functions: cosine (default), dot product, euclidean.
  - Scalar similarity functions exposed in SELECT: similarity_cosine(), similarity_dot_product(),
    similarity_euclidean() for retrieving distance scores.
  - Hard limit: LIMIT must be <= 1,000.
  - JVector uses the Panama SIMD API for accelerated index build and queries.

Architectural properties of JVector (from Cassandra docs [10]):
  - Disk-backed graphs (inspired by DiskANN): graph stored on disk with in-memory PQ
    codes for fast approximate distance, then precise reranking from disk for top candidates.
    This avoids the full in-memory HNSW requirement at cost of disk I/O latency.
  - Hierarchical structure like HNSW: coarse upper layers for navigation, fine lower layers.

### 4.2 What works

- Native CQL integration: vector search is a first-class CQL query pattern without
  requiring a separate query language or API.
- Disk-backed index reduces the in-memory pressure relative to pure HNSW -- suitable for
  large datasets where memory is the binding constraint.
- Cassandra's existing high-availability and multi-datacenter replication applies to
  the underlying table data; the SAI index is maintained per node.
- Combined queries: SAI indexes on non-vector columns can be combined with the ANN
  vector search in the same query (partial filter support via SAI equality/range on other
  columns, similar to pre-filtering).

### 4.3 What doesn't work / gaps

- Performance on update-heavy workloads: Cassandra documentation explicitly warns that
  "Vector Search works optimally on tables with no overwrites or deletions of the item_vector
  column. For an item_vector column with changes, expect slower search results." [9]
  This is a significant limitation for any use case with frequent embedding refreshes
  (e.g., when re-embedding documents with an updated model).
- LIMIT <= 1,000 is a hard cap; no query-level numCandidates control is exposed (unlike
  HNSW systems where the candidate pool is tunable).
- Least-similar searches are not supported.
- Distributed ANN across a Cassandra cluster means each node's SAI index covers only
  that node's data; coordinator aggregation of ANN results across nodes introduces
  additional complexity and potential recall issues (the distributed shard-merge problem
  noted for Elasticsearch applies here too).
- Eventual consistency is the Cassandra default; vector index freshness mirrors the
  replication/consistency level behavior of the underlying table.

Sources:
[9] cassandra.apache.org/doc/latest/cassandra/vector-search/vector-search-working-with.html
[10] cassandra.apache.org/doc/latest/cassandra/vector-search/data-modeling.html

---

## 5. Redis

### 5.1 Established: three index types (FLAT, HNSW, SVS-VAMANA) in Redis Query Engine

Redis (through the Redis Query Engine, formerly RediSearch, now integrated in Redis 8)
supports three vector index algorithms [11][12]:

FLAT (exact brute force):
  - Full scan; perfect recall by construction; use for small datasets (<1M) or when
    recall is non-negotiable.

HNSW:
  - Graph-based ANN; logarithmic search complexity.
  - Parameters: M (max edges per node, default 16), EF_CONSTRUCTION (build-time beam
    width, default 200), EF_RUNTIME (query-time candidate pool, default 10, adjustable
    per-query without reindexing).
  - Supports 8-bit scalar quantization (SQ8).
  - Range query support via EPSILON parameter.
  - Redis publishes a billion-vector benchmark: at 768-dim FLOAT16 vectors, 50 concurrent
    queries for top-100 neighbors: 90% precision at ~200 ms median latency; insertion
    throughput of ~66,000 vectors/sec at >=95% precision [11][12].
    These are Redis's own vendor benchmarks run on Redis hardware. Treat with appropriate
    skepticism; benchmark against your own data.

SVS-VAMANA (Redis 8.2+):
  - Graph-based index based on Intel's Scalable Vector Search (SVS) library.
  - Compression options: LVQ8, LVQ4, LVQ4x4, LVQ4x8, LeanVec4x8, LeanVec8x8.
  - On non-Intel hardware and Redis Open Source without Intel SVS optimizations enabled,
    SVS-VAMANA falls back to SQ8 path.
  - Redis internal benchmarks: 26-37% total memory savings vs HNSW at high recall levels;
    largest gains tied to Intel-specific LVQ/LeanVec optimizations [12].
  - Best choice when memory budget is the binding constraint on Intel hardware.

### 5.2 Established: hybrid search via FT.HYBRID (Redis 8.4+)

Redis 8.4 added FT.HYBRID: a single command combining vector similarity, full-text search,
and metadata filters in one execution plan, with server-side score fusion [12]:

  - RRF (Reciprocal Rank Fusion): ranks results higher when they appear near the top
    of both full-text and vector ranked lists.
  - Linear Combination: explicit weighting of text and vector scores.
  - Parallel shard I/O processing: up to 4.7x throughput increase in sharded deployments
    by eliminating a single-thread bottleneck in shard response handling.

### 5.3 What works

- In-memory architecture: extremely low query latency for datasets that fit in RAM --
  Redis's strongest advantage for latency-sensitive semantic search.
- Three index types cover the memory/accuracy tradeoff spectrum from exact (FLAT)
  to approximate with compression (SVS-VAMANA).
- EF_RUNTIME is adjustable at query time without reindexing; unique among this set of
  systems (DynamoDB has no tunable ANN parameter, Cassandra LIMIT is fixed, Atlas
  numCandidates is set at query time but bounded).
- Native hybrid search in Redis 8.4 removes the need for application-side fusion.
- Real-time indexing: ~66,000 vectors/sec insertion at 95% precision (vendor benchmark).

### 5.4 What doesn't work / gaps

- Memory requirement is the primary constraint: HNSW must be in RAM; any spill to
  disk reshapes the latency distribution from millisecond to much higher due to random
  access I/O [11]. A 20M-vector/1536-dim fp32 HNSW index requires ~125 GB RAM.
- Redis clustering for vector search distributes the dataset across shards, which
  introduces the distributed shard-merge ANN problem: recall guarantees per shard
  do not sum to guaranteed global recall.
- SVS-VAMANA's best compression modes are Intel-specific and unavailable on non-Intel
  hardware or open-source Redis without Intel SVS.
- Redis is not a document database; joining vector results with rich document structures
  requires explicit data modeling (hash or JSON documents); less flexible than MongoDB
  for complex document schemas.

Sources:
[11] redis.io/blog/vector-search-practical-guide/
[12] redis.io/en/blog/vector-indexes-in-redis/
[13] redis.io/docs/latest/develop/ai/search-and-query/vectors/

---

## 6. Weaviate

### 6.1 Established: HNSW as primary index, four quantization methods

Weaviate uses HNSW as its primary vector index. It offers four quantization techniques
(as of v1.33+) [14][15]:

Product Quantization (PQ):
  - Reduces vector dimensions to fewer "segments," each quantized to 8-bit integers.
  - ~85% memory reduction.
  - Requires training data: Weaviate trains a codebook on the first 100,000 objects
    per shard (configurable; training takes longer with more objects). AutoPQ automates
    this.
  - Most configurable but requires expertise to tune well.
  - Recall: varies by configuration; approaches uncompressed recall when recall >97%.

Scalar Quantization (SQ):
  - 32-bit float -> 8-bit integer; 4x compression; ~75% memory reduction.
  - ~95-97% recall; 3-4x faster search than uncompressed.
  - Requires training to determine bucket boundaries.
  - Optional vector cache for frequently used uncompressed vectors.

Rotational Quantization (RQ) -- recommended as of v1.33:
  - 8-bit RQ: applies a pseudorandom rotation to spread information across dimensions,
    then quantizes to 8-bit; 4x compression; 98-99% recall in Weaviate internal testing;
    no training required; begins compressing immediately.
  - 4-bit and 1-bit RQ available; rely on rescoring for recall.
  - 1-bit RQ: ~32x compression as dimensionality increases; asymmetric (full precision
    for query); more robust than BQ on non-ideal datasets.
  - RQ with SIMD-optimized distance computations: 2-3x faster than uncompressed.
  - Weaviate's current recommended default for HNSW.

Binary Quantization (BQ):
  - 32-bit float -> 1 bit; 32x reduction; 97% memory savings.
  - Recall is highly data/model dependent: strong on OpenAI ada-002 and Cohere V3 models;
    poor on SIFT. Must be evaluated against your specific embedding model and data [14].
  - BQ uses bitwise Hamming distance; 10-20x faster search on flat indexes.

Rescoring: for SQ, RQ, BQ -- Weaviate over-fetches candidates from compressed vectors,
then fetches original uncompressed vectors for the top candidates and recomputes distances.
This is the same two-pass pattern as pgvector's binary+halfvec pattern. With 8-bit RQ's
high native recall (98-99%), rescoring can often be disabled [14].

### 6.2 Established: native hybrid search (HNSW + BM25)

Weaviate natively supports hybrid search combining dense vector search (semantic) with
BM25 sparse keyword search, with adjustable weighting (alpha parameter). This is a
first-class feature, not an application-layer workaround. Results are ranked using
weighted fusion or RRF.

### 6.3 Established: multi-vector embeddings support

Weaviate supports multi-vector embeddings (ColBERT, ColPali, ColQwen patterns):
multiple vectors per object, with MaxSim operation for scoring. Compressed vectors
are used for the initial search phase; uncompressed vectors are used for MaxSim
scoring [14]. This is an active area and not yet evaluated in the broader benchmark
literature; treat as active research.

### 6.4 What works

- Most complete quantization menu of any system in this survey (PQ, SQ, RQ, BQ),
  with RQ as a strong no-training default.
- Native hybrid search; no application-side fusion required.
- Modular vectorizer architecture: plug in different embedding providers (OpenAI,
  Cohere, Hugging Face, custom) without changing the schema.
- RQ's no-training property removes the PQ training phase dependency that can delay
  compression availability on fresh collections.
- Dynamic indexes: Weaviate can switch from flat to HNSW automatically as collection
  size grows (dynamic index type).

### 6.5 What doesn't work / gaps

- HNSW in-memory requirement: same constraint as Redis; large corpora require
  proportional RAM.
- Once quantization is enabled on a collection, it cannot be disabled (only RQ can
  be set as a system default; PQ/SQ must be enabled at collection creation). Changing
  compression type effectively requires reindexing [14].
- Multi-vector / ColBERT support is still maturing; MaxSim at scale adds memory and
  compute overhead compared to single-vector search.
- Schema-less flexibility is bounded: Weaviate uses a collection schema with declared
  vector fields; it is more structured than DynamoDB or pure document stores.

Sources:
[14] docs.weaviate.io/weaviate/concepts/vector-quantization
[15] docs.weaviate.io/weaviate/starter-guides/managing-resources/compression

---

## 7. Milvus

### 7.1 Established: the broadest index menu in this survey

Milvus is purpose-built as a vector database and offers the largest set of index types [16][17]:

For FLOAT_VECTOR:
  FLAT (exact), IVF_FLAT, IVF_SQ8, IVF_PQ, IVF_RABITQ, HNSW, HNSW_SQ, HNSW_PQ, HNSW_PRQ,
  DISKANN, SCANN, AISAQ, FAISS, GPU_CAGRA, GPU_IVF_FLAT, GPU_IVF_PQ, GPU_BRUTE_FORCE.

For SPARSE_FLOAT_VECTOR:
  SPARSE_INVERTED_INDEX (inverted index for sparse/learned sparse embeddings).

The three-component model for every index in Milvus: data structure (IVF/HNSW/DiskANN) +
optional quantization + optional refiner. At query time: retrieve topK * expansion_rate
candidates, apply refiner for high-precision reranking, return topK. This is the general
two-pass proxy approximation pattern [16].

Selection guidance from Milvus docs (established, from official documentation):
  - HNSW: best for in-memory datasets, small topK, high recall. Higher memory footprint.
  - DiskANN: best when raw data is on SSD and does not fit in RAM; stable latency.
  - IVF_PQ/SQ + mmap: disk data with limited RAM budget.
  - FLAT (brute force): when filter ratio > 98% (tiny candidate set after filtering).
  - IVF variants: preferred over HNSW when topK >= ~2,000 or filter ratio 85-95%.
  - Graph-based (HNSW, DiskANN): preferred when filter ratio < 85%.

### 7.2 Established: DiskANN for billion-scale out-of-memory search

Milvus's DiskANN integration uses a Vamana graph (disk-stored) + PQ codes (in-memory)
for approximate distance, with precise reranking from disk for top candidates [18].

Parameters:
  - pq_code_budget_gb_ratio: fraction of total data size reserved for PQ codes in RAM.
  - search_list (query time): size of candidate list; larger = higher recall, lower throughput.
  - MaxDegree (default 56), SearchListSize (default 100), BeamWidthRatio (default 4.0):
    Milvus config for the Vamana graph construction and search.

Requires: Ubuntu 18.04+, NVMe SSD for data path (not spinning disk), float vectors only.

### 7.3 Established: academic benchmark on Milvus index types

A 2026 peer-reviewed paper (doi.org/10.1142/s0218194026500130) benchmarks six ANNS
algorithms in Milvus across standalone and distributed (k3s) deployments on 1.6M embedding
datasets (Turkish text + visual, 768-dim) [19]:

  - ScaNN and IVF_SQ8: highest throughput, especially for image embeddings.
  - HNSW: superior recall but highest memory pressure.
  - DiskANN: stable, memory-efficient, bounded recall ceiling for text data.
  - Distributed experiments: graph-based indexes (HNSW, DiskANN) benefit from multi-node
    parallelism; disk-aware methods (DiskANN) maintain consistent performance.
  - Distinct operational signatures by algorithm: algorithm selection requires holistic
    evaluation of retrieval quality AND system-level resource behavior.

This is the strongest independently validated benchmark in this survey for Milvus.

### 7.4 Established: sparse vector and hybrid search

Milvus supports sparse float vectors with SPARSE_INVERTED_INDEX. Combined sparse + dense
hybrid search (multi-vector search) is supported natively, allowing BM25-style or SPLADE-
style sparse representations alongside dense embeddings in one query. The architecture
supports iterative multi-vector and cross-modal search as well.

### 7.5 Architecture: storage-compute disaggregation

Milvus Distributed uses a four-layer architecture (access/proxy, coordinator, worker nodes,
storage). Workers are stateless; storage is disaggregated to object storage (MinIO/S3/Blob).
The proxy aggregates and post-processes intermediate results from multiple query nodes
before returning final results to the client [20].

This architecture provides horizontal scalability but introduces the distributed shard-merge
ANN problem: each query node searches its local segment; the proxy merges per-segment
top-k lists. True global top-k requires sufficient per-shard candidate pools (nprobe in IVF,
ef in HNSW), which adds latency.

### 7.6 What works

- Most comprehensive index menu; can match almost any memory/latency/recall tradeoff.
- GPU-accelerated indexes (GPU_CAGRA, GPU_IVF_FLAT, GPU_IVF_PQ) available for bulk
  indexing and search when GPU is available.
- DiskANN enables billion-scale search on NVMe-backed deployments without requiring
  full-RAM indexes.
- Sparse vector support enables learned sparse retrieval (SPLADE, BM25-compatible)
  without a separate text search engine.
- Benchmark-backed: the 2026 academic paper [19] provides independent evidence for
  performance tradeoffs on realistic workloads.
- Linear QPS scalability with Querynode replicas (Milvus 2.2 benchmark shows linear
  scaling from 1 to 8 replicas [21]).

### 7.7 What doesn't work / gaps

- Operational complexity: Milvus Distributed requires Kubernetes, Pulsar (log broker),
  MinIO, etcd, and multiple node types. Not minimal-stack friendly; Docker Compose for
  Standalone is simpler but limited in scale.
- DiskANN requires NVMe SSD and Ubuntu 18.04+; spinning disk or other OS configurations
  degrade performance significantly.
- GPU indexes require GPU availability (not part of the program's minimal stack unless
  provisioned specifically).
- No built-in embedding generation: Milvus is storage and retrieval only; embedding
  model calls must happen in the application layer (unlike Weaviate's modular vectorizers
  or Elasticsearch's inference endpoints).
- Schema is not fully schema-less: collections require declared fields; although Milvus
  supports dynamic schema (enable_dynamic_field), the vector field dimensions are fixed
  at collection creation and cannot be changed without dropping and recreating the collection.

Sources:
[16] milvus.io/docs/index-explained.md
[17] milvus.io/docs/v2.4.x/architecture_overview.md
[18] milvus.io/docs/diskann.md
[19] doi.org/10.1142/s0218194026500130 (peer-reviewed benchmark: "Search at Scale:
     Quantifying the Performance Trade-offs of ANNS on Milvus")
[20] milvus.io/docs/v2.4.x/four_layers.md
[21] github.com/milvus-io/milvus-docs/blob/v3.0.x/site/en/reference/benchmark.md

---

## 8. Cross-cutting Findings and Industry Challenges

### 8.1 Established: the two-pass proxy approximation pattern is universal

Every system in this survey implements some variant of the same two-pass pattern:

  Pass 1 (coarse): restrict search to a candidate pool using a compressed or indexed
  structure (HNSW graph traversal, IVF cluster scan, BQ bitwise Hamming, sparse inverted
  index lookup). Fast, approximate, potentially lossy.

  Pass 2 (refine): re-rank the candidate pool using higher-precision distance computation
  on original or less-compressed vectors. Restores most of the recall lost in pass 1.

The key per-system parameter governing pass 1 width is:
  - MongoDB/ES/Redis: numCandidates / num_candidates / EF_RUNTIME
  - DynamoDB: not exposed (opaque ANN implementation)
  - Cassandra: not tunable per-query (only LIMIT)
  - Weaviate: ef (HNSW), rescoreLimit (for quantization)
  - Milvus: ef (HNSW), nprobe (IVF), search_list (DiskANN)

### 8.2 Established: pre-filter selectivity is the universal failure mode

Across all systems that support pre-filtering, highly selective filters (selectivity < 1%)
cause ANN graph connectivity to degrade catastrophically. This is an inherent property of
graph-based ANN: when the graph is built over the full dataset but only a fraction satisfies
the filter, navigating toward the query through the graph often passes through filtered-out
nodes, breaking the graph path structure.

The practical mitigations are system-specific but follow the same pattern:
  - Fall back to exact search (FLAT) for very selective filters.
  - Partition by the most selective dimension (tenant, date range) so vector indexes are
    built over already-filtered subsets.
  - Index per filter-bucket rather than global HNSW.

### 8.3 Established: distributed shard-level ANN introduces a recall accuracy gap

All distributed systems (Elasticsearch, Milvus, Redis Cluster, Cassandra cluster) split
vectors across shards/nodes. ANN search is performed per shard, and per-shard top-k lists
are merged. The merged top-k is not guaranteed to be the true global top-k unless each
shard returns more candidates than k (at cost of latency).

This is an acknowledged architecture-level challenge, not a fixable bug. The only
mitigations are: (a) increase per-shard candidate pools (numCandidates/nprobe/ef), at
latency cost; (b) replicate the full dataset to each node (expensive); (c) use a centralized
single-node deployment (does not scale). No system in this survey has solved this cleanly.

### 8.4 Active research: disk-backed graph indexes for out-of-memory corpora

DiskANN / Vamana (used in Cassandra/JVector and Milvus) represents the current leading
direction for handling datasets that exceed RAM. A 2025 arxiv survey on disk-resident graph
ANN ([arxiv.org/pdf/2603.01779]) benchmarks eight disk-ANN methods across multiple datasets
and finds:
  - Major-in-disk designs (graph mostly on disk, some nodes cached) outperform all-in-disk.
  - Optimal caching strategy is dimensionality-dependent: dynamic/hybrid caching for low
    dimensions; static graph-prioritized caching for high dimensions.
  - I/O bottleneck is now the primary limit, not compute, as datasets grow.

This is an active area: the field has not converged on a single best disk-ANN design.
Milvus and Cassandra/JVector both use Vamana-derived approaches; improvements are ongoing.

### 8.5 Active research / hypothesis: embedding model updates and re-indexing cost

None of the systems surveyed have a native solution to the model-update problem: when a
better embedding model becomes available, all stored embeddings must be re-computed and
re-indexed. This cost is proportional to corpus size, and for large NoSQL deployments
with billions of documents, it can be weeks of compute + storage churn.

The pattern emerging in practice (hypothesis, based on observed recommendations in several
sources): maintain a "shadow index" built on new embeddings, gradually shift traffic, then
cut over. No system exposes this natively; it is an application-layer concern. Elasticsearch
explicitly acknowledges this as a cost to budget for [5]. This is a genuine open problem
for proxy approximation at scale.

### 8.6 Hypothesis: schema-less flexibility conflicts with embedding pipeline discipline

NoSQL systems are valued for schema flexibility, but proxy approximation requires structural
discipline: fixed embedding dimension (changing it requires dropping and recreating the
vector index on every system surveyed), consistent distance metric (set at index creation,
immutable on DynamoDB, Atlas, Milvus collections), and a stable document structure for
filter fields declared in the index.

This creates a practical tension: teams that use NoSQL for schema flexibility often encounter
friction when adding or changing embedding fields, as the change requires coordinated index
rebuilds that relational schema migrations do not. This is not established in literature as
a specifically studied problem; it is a hypothesis from the constraints documented above.

---

## 9. System-by-System Assessment Matrix

This table summarizes the proxy approximation capabilities for comparison against other
DB categories (SQL, columnar, graph, etc.) in downstream analysis:

System         | Primary ANN Algorithm | Quantization Support  | Native Hybrid    | Distributed ANN | Disk-backed Index | Filter Pre-filter | Open Tuning Params
---------------|----------------------|-----------------------|-----------------|-----------------|-------------------|------------------|-------------------
MongoDB Atlas  | HNSW (Lucene)        | scalar, binary        | App-layer only  | Via sharding    | No (RAM required) | Yes (pre-filter) | numCandidates, M, efConstruction
Elasticsearch  | HNSW + ELSER sparse  | int8, int4, BBQ, flat | Yes (native RRF) | Yes (shards)    | bbq_disk (Ent.)  | Yes (pre-filter) | num_candidates, m, ef_construction
DynamoDB       | Undisclosed ANN      | Unknown               | No              | Partition-scoped| No                | Equality only    | None exposed
Cassandra      | JVector (HNSW-like)  | PQ (internal)        | No              | Per-node SAI    | Yes (disk-backed) | Via SAI on other cols | LIMIT only
Redis          | HNSW + SVS-VAMANA   | SQ8, LVQ (Intel)     | Yes (FT.HYBRID) | Via cluster     | No (RAM required) | Yes (pre-filter) | M, EF_CONSTRUCTION, EF_RUNTIME
Weaviate       | HNSW                 | PQ, SQ, RQ, BQ       | Yes (native)    | Via sharding    | Flat only (BQ)   | Yes (pre-filter) | ef, efConstruction, quantizer
Milvus         | HNSW/IVF/DiskANN/+  | SQ8, PQ, BQ, LVQ     | Yes (sparse+dense) | Yes (storage-disagg) | Yes (DiskANN) | Yes (pre-filter) | ef, nprobe, search_list, pq_code_budget

---

## 10. Experimental Direction for This Program

The following are concrete, testable directions using the program's minimal stack
(Python, SQL/Spark, LM Studio or OpenRouter for embeddings):

1. Pre-filter recall degradation test (feasible without special infra):
   Use MongoDB Atlas or Elasticsearch (both accessible via Python SDK). Generate
   a synthetic corpus with varying selectivity values (0.001, 0.01, 0.1). Measure
   recall@10 vs a brute-force baseline as selectivity decreases. Compare pre-filter
   vs post-filter behavior. This directly tests the most widely cited failure mode.

2. Two-pass quantization recall vs. latency (feasible on Redis or Weaviate):
   Index the same corpus with FLAT, HNSW (uncompressed), HNSW + SQ, HNSW + RQ.
   Measure recall@10 and p50/p99 latency at each quantization level. This validates
   the claimed recall curves in vendor documentation against actual data.

3. Hybrid search RRF fusion benchmark (feasible on Elasticsearch or Weaviate):
   Compare pure vector search, pure BM25/keyword, and hybrid (RRF) on a dataset
   with both exact-match and paraphrase queries. The program already has a hypothesis
   from the PostgreSQL research (t_9fe0b568) that hybrid search dominates pure semantic;
   test whether the same holds in these NoSQL systems.

4. DynamoDB partition-scope constraint (requires DynamoDB access):
   Construct a two-partition scenario and verify that SearchVectors does not cross
   partition boundaries. This confirms the architectural constraint documented above.

Note: Milvus Distributed requires Kubernetes + Pulsar + MinIO -- beyond the minimal stack.
Milvus Standalone (Docker Compose) is accessible and covers HNSW/IVF/DiskANN testing,
but does not replicate distributed behavior.

---

## Citation Index

[1]  aicassindra.com/blogs/transformer_math/tm_atlas_vec_math.html -- HNSW math analysis for Atlas
[2]  mongodb.com/docs/vector-search/ -- Atlas Vector Search docs (filter pre/post, exact mode)
[3]  elastic.co/docs/solutions/search/vector/knn -- kNN search in Elasticsearch
[4]  elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query -- knn query ref
[5]  datastudios.org/post/elasticsearch-hybrid-search-bm25-dense-vectors-rrf-and-reranking
     bigdataboutique.com/blog/ai-powered-search-with-elasticsearch
[6]  dynotable.com/learn/dynamodb-vector-search -- DynamoDB vector search technical walkthrough
[7]  wpnews.pro/news/aws-introduces-native-vector-search-for-dynamodb -- AWS announcement
[8]  infoq.com/news/2026/08/aws-dynamodb-vector-search/ -- InfoQ coverage
[9]  cassandra.apache.org/doc/latest/cassandra/vector-search/vector-search-working-with.html
[10] cassandra.apache.org/doc/latest/cassandra/vector-search/data-modeling.html
[11] redis.io/blog/vector-search-practical-guide/
[12] redis.io/en/blog/vector-indexes-in-redis/
[13] redis.io/docs/latest/develop/ai/search-and-query/vectors/
[14] docs.weaviate.io/weaviate/concepts/vector-quantization
[15] docs.weaviate.io/weaviate/starter-guides/managing-resources/compression
[16] milvus.io/docs/index-explained.md
[17] milvus.io/docs/v2.4.x/architecture_overview.md
[18] milvus.io/docs/diskann.md
[19] doi.org/10.1142/s0218194026500130 -- "Search at Scale: Quantifying the Performance
     Trade-offs of ANNS on Milvus" (peer-reviewed, 2026)
[20] milvus.io/docs/v2.4.x/four_layers.md
[21] github.com/milvus-io/milvus-docs/blob/v3.0.x/site/en/reference/benchmark.md

Additional sources consulted but not individually cited:
  - redis.io/blog/how-hnsw-algorithms-can-improve-search/
  - arxiv.org/pdf/2603.01779 (disk-resident graph ANN experimental evaluation)
  - arxiv.org/html/2601.11557v1 (information-theoretic binarization / serverless ANN)
  - docs.weaviate.io/weaviate/concepts/vector-index
  - aimastery.page/news/aws-dynamodb-native-vector-search-searchvectors
  - oneuptime.com/blog/post/2026-03-31-mongodb-vectorsearch-atlas-ai
