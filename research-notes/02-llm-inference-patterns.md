# LLM Inference Patterns & Embedding Strategies for Proxy Approximation

## Executive Summary

The choice of LLM inference pattern and embedding strategy significantly impacts proxy approximation cost and latency across database categories. This document outlines best patterns per category and their cost/latency trade-offs.

**Key findings**:
- **OLAP (BigQuery, Redshift)**: Online proxy training with batch embedding + API LLM for labeling
- **HTAP (AlloyDB, TiDB)**: Offline proxy with pre-computed embeddings + local LLM for training
- **OLTP (PostgreSQL, MySQL)**: External model serving + pgvector for embeddings
- **SQL-on-Hadoop**: Not recommended (architectural mismatch)
- **NoSQL**: Vector DB + external embedding service (not proxy-specific)

---

## Part 1: LLM Inference Patterns

### Pattern 1: API-Based LLM Inference (Cloud LLM Services)

**What it is**: Call remote LLM API (OpenAI, Anthropic, Google, Claude) for inference

**Cost model**:
| Operation | Cost per 1M tokens |
|-----------|-------------------|
| GPT-4 (claude-3.5-sonnet) | ~$0.003-0.005 |
| GPT-3.5 (faster models) | ~$0.0001-0.0005 |
| Google Gemini | ~$0.0001-0.0002 |
| Local LLM | ~$0 (self-hosted) |

**Latency**:
- Per-call latency: 100-500ms (API round-trip)
- Throughput: 100-1000 tokens/sec

**Best for**:
- ✅ Training proxy models (labeling small samples: 200-1000 rows)
- ✅ OLAP online proxy training (cost amortized across 10M rows)
- ✅ Low-volume labeling (can afford API costs)

**Worst for**:
- ❌ Production inference (expensive, slow)
- ❌ High-frequency labeling (real-time)
- ❌ HTAP sub-100ms requirements

**Example use case**:
```
# BigQuery online proxy training
1. Sample 500 rows from 10M row table
2. Send 500 reviews to OpenAI/Claude for labeling
3. Cost: 500 rows × 200 tokens × $0.00005 per 1K = $0.005
4. Train proxy on labeled data
5. Use proxy for remaining 9.99M rows
```

---

### Pattern 2: Local LLM Inference (Self-Hosted)

**What it is**: Run LLM locally (Ollama, llama.cpp, vLLM) via HTTP API

**Cost model**:
| Metric | Cost |
|--------|------|
| Model size | 3B-70B (memory dependent) |
| Inference | Free (compute only) |
| Infrastructure | GPU/CPU for inference server |

**Latency**:
- Per-call latency: 500ms-2s (depends on quantization, hardware)
- Throughput: 10-100 tokens/sec (depends on GPU)

**Hardware examples**:
- M5 Max (64GB unified memory): Can run 13B-30B models
- 24GB GPU: Can run 7B-13B models efficiently
- 48GB GPU: Can run 34B-70B models

**Best for**:
- ✅ Offline proxy training (can afford slower labeling)
- ✅ Cost-sensitive deployments (free inference after setup)
- ✅ HTAP training phase (don't need sub-100ms during training)
- ✅ Private data (no API calls to cloud)

**Worst for**:
- ❌ High-throughput labeling (slow per-token)
- ❌ Complex reasoning tasks (smaller models less capable)
- ❌ OLAP online training (latency overhead)

**Example use case**:
```
# AlloyDB offline proxy training
1. Run ollama serve llama2:13b locally
2. Sample 500 rows from table
3. Send to local LLM for labeling
4. Labeling cost: Free (runs locally)
5. Labeling time: 500 rows × 2-5s per row = 1000-2500s (~30-40 min)
6. Train proxy model (free, fast)
7. Deploy pre-trained proxy at query time (<1ms latency)
```

---

### Pattern 3: Hybrid Inference (API for Training, Local for Deployment)

**What it is**: Use API LLM for proxy training (faster labeling), local LLM for fallback inference

**Cost model**:
| Phase | Cost |
|-------|------|
| Training (API) | $0.005 (labeling 500 samples) |
| Inference (proxy) | Free (lightweight model) |
| Fallback (local LLM) | Free (self-hosted) |

**Latency**:
- Training: 100-500ms per sample (API)
- Inference: <1ms (proxy)
- Fallback: 500ms-2s (local LLM)

**Best for**:
- ✅ Balanced cost/performance
- ✅ OLAP online training (fast labeling, cheap fallback)
- ✅ Production deployments (low inference cost, local fallback)
- ✅ Organizations wanting cloud + local options

**Example architecture**:
```
Query arrives:
1. Check if proxy exists for this query
2. If yes: use proxy (<1ms, free)
3. If no: 
   a. Sample 500 rows
   b. Label with API LLM (fast, $0.005)
   c. Train proxy
   d. If proxy quality good: use proxy
   e. If proxy fails: fall back to local LLM (free)
```

---

### Pattern 4: Cached/Pre-Computed Inference (Offline)

**What it is**: Compute inference results offline, store in database, use at query time

**Cost model**:
| Phase | Cost |
|-------|------|
| Offline inference | One-time (amortized) |
| Storage | Database storage cost |
| Query time | Zero (lookup only) |

**Latency**:
- Query time: <1ms (direct lookup)

**Best for**:
- ✅ Pre-trained proxy models (no inference needed)
- ✅ HTAP low-latency requirements (<100ms)
- ✅ Frequently re-occurring queries
- ✅ Batch processing (run inference offline, store results)

**Example**:
```
# AlloyDB pre-computed proxy
1. Offline: Train proxy models for 100 known queries
2. Store proxy models in database
3. At query time: Load pre-trained proxy, inference only (<1ms)
4. Cost: Training costs amortized (one-time)
5. Latency: Sub-millisecond
```

---

## Part 2: Embedding Strategies

### Strategy 1: Batch Embedding Generation (Online)

**What it is**: Generate embeddings in batch during query execution

**Cost model**:
| Operation | Cost |
|-----------|------|
| Embedding generation | $0.00001 per 1M tokens |
| Batch size | 1000-10000 documents |
| Frequency | Per query |

**Latency**:
- Batch embedding time: 1-5 seconds for 1000 documents
- Throughput: 100-1000 documents/sec

**Best for**:
- ✅ OLAP queries (can afford 1-5s overhead)
- ✅ Ad-hoc queries (need to generate embeddings anyway)
- ✅ Small tables (<1M rows)

**Worst for**:
- ❌ HTAP sub-100ms requirements
- ❌ Frequent queries (repeated embedding generation)
- ❌ Large tables (10M+ rows, too slow)

**Cost example** (10M row table):
```
Embedding cost: 10M rows × 200 tokens × $0.00001 / 1M = $0.02
Time cost: 10M rows at 1000 rows/sec = 10,000 seconds = 2.8 hours
```

---

### Strategy 2: Pre-Computed Embeddings (Offline)

**What it is**: Generate and store embeddings in database before queries

**Cost model**:
| Operation | Cost |
|-----------|------|
| Embedding generation (one-time) | $0.02 (for 10M rows) |
| Storage | 8KB per row × 10M = 80GB |
| Query time | Zero (lookup only) |

**Latency**:
- Query time: <1ms (direct lookup)
- Reuse cost: amortized across all queries

**Best for**:
- ✅ HTAP sub-100ms requirements
- ✅ Frequently queried tables
- ✅ Tables with stable schema
- ✅ Storage cost acceptable (80GB for 10M rows)

**Best practices**:
- Pre-compute for tables used in >10 queries/day
- Refresh embeddings on schema change (rare)
- Monitor storage growth

**Cost-benefit**:
- One-time cost: $0.02 (embedding generation)
- Storage cost: $0.16/GB/month (AWS) = ~$12/month for 80GB
- Breakeven: After 1-2 months of frequent queries

---

### Strategy 3: Sparse Embeddings (Token-Based)

**What it is**: Use sparse embedding models (TF-IDF, BM25) instead of dense embeddings

**Cost model**:
| Metric | Dense | Sparse |
|--------|-------|--------|
| Generation cost | $0.00001 / 1M tokens | $0 (dictionary lookup) |
| Storage | 8KB per vector | 1-2KB per vector |
| Search latency | High (matrix ops) | Low (set intersection) |

**Latency**:
- Dense search: O(n × d) where n=rows, d=dimensions (1536+)
- Sparse search: O(n × sparsity) where sparsity << d

**Best for**:
- ✅ Cost-sensitive deployments (no API costs)
- ✅ Storage-constrained (4-10x smaller)
- ✅ Fast retrieval (<1ms)
- ❌ Semantic accuracy matters (sparse captures keywords, not semantics)

**Hybrid approach** (recommended):
```
1. Use sparse embeddings for initial filtering (fast, cheap)
2. Re-rank with dense embeddings or LLM (higher quality)
3. Cost: Amortized sparse cost + partial dense cost
4. Latency: O(sparsity × n) filtering + O(k × d) re-ranking (k << n)
```

---

### Strategy 4: Hybrid Dense + Sparse (RRF - Reciprocal Rank Fusion)

**What it is**: Combine sparse keyword search + dense semantic search using RRF

**Cost model**:
| Phase | Cost |
|-------|------|
| Sparse search | Free (BM25) |
| Dense search | $0.00001 / 1M tokens (once) |
| RRF ranking | Free (merge results) |

**Latency**:
- Sparse retrieval: <1ms (index lookup)
- Dense retrieval: 10-100ms (similarity search)
- RRF merge: <1ms
- Total: 10-100ms

**Best for**:
- ✅ High accuracy + reasonable speed (Elasticsearch default)
- ✅ Hybrid keyword + semantic queries
- ✅ OLAP + HTAP (tunable latency)
- ✅ Both cost-effective and accurate

**Example** (MongoDB Atlas + Vector Search):
```
Query: "Find reviews about product quality"

1. Sparse search: keyword match on "quality" → 100 results
2. Dense search: semantic similarity to "product quality" → 100 results
3. RRF: rank results by combined score → top 10 results
4. Cost: One embedding generation + no API calls
5. Latency: 50-100ms
6. Accuracy: 90%+ (catches both keyword and semantic matches)
```

---

## Part 3: Cost/Latency Trade-offs Per Database Category

### OLAP / Data Warehouse (BigQuery, Redshift, Snowflake)

**Bottleneck**: Cost (millions of rows, LLM per row infeasible)

**Recommended approach**:
1. **Training**: API LLM (fast labeling: 500 rows in 1 minute)
2. **Embeddings**: Batch generation online (amortized across 10M rows)
3. **Inference**: Proxy model (free, <1ms per row)
4. **Fallback**: API LLM (expensive but rare)

**Cost breakdown** (10M row table):
| Phase | Cost | Notes |
|-------|------|-------|
| Proxy training | $0.006 | LLM labels 500 samples |
| Embedding generation | $0.02 | 10M rows × 200 tokens |
| Proxy inference | Free | Lightweight model |
| **Total** | **$0.026** | **vs $100 for naive LLM** |

**Latency breakdown**:
| Phase | Latency |
|-------|---------|
| Proxy training | 1-2 min (can overlap with query) |
| Embedding + inference | 1-5 hours (batch processing) |
| **Total query time** | **Hours** (acceptable for OLAP) |

**Decision rule**: Use proxy for OLAP if query involves 1M+ rows.

---

### HTAP Systems (AlloyDB, TiDB, CockroachDB)

**Bottleneck**: Latency (need <100ms response time, can't afford 1 hour of embedding)

**Recommended approach**:
1. **Training**: Offline (local LLM, pre-compute embeddings)
2. **Embeddings**: Pre-computed, stored in database (pgvector)
3. **Inference**: Pre-trained proxy model (<1ms)
4. **Fallback**: Local LLM (500ms-2s, acceptable for rare cases)

**Cost breakdown**:
| Phase | Cost | Notes |
|-------|------|-------|
| Offline training (one-time) | $0.006 | Local LLM labeling |
| Embedding storage | $0.20/month | 80GB for 10M rows |
| Query time inference | Free | Lightweight model |
| **Total per month** | **$0.20** | **Amortized** |

**Latency breakdown**:
| Phase | Latency |
|-------|---------|
| Pre-trained proxy lookup | <1ms |
| Embedding retrieval | <1ms |
| Proxy inference | <1ms |
| **Total query time** | **<5ms** (vs 100ms+ for LLM) |

**Decision rule**: Pre-compute embeddings + proxy for HTAP if sub-100ms required.

---

### OLTP Systems (PostgreSQL, MySQL)

**Bottleneck**: Real-time latency + simplicity (cannot afford offline pre-training complexity)

**Recommended approach**:
1. **Embeddings**: pgvector extension (if semantic features required)
2. **Inference**: External model serving (lightweight ML service)
3. **Fallback**: API LLM (expensive, rarely used)
4. **Training**: Application layer (not database)

**Architecture**:
```
PostgreSQL + pgvector
         ↓
Application layer (orchestration)
         ↓
External model serving (embedding + proxy inference)
         ↓
Fallback: API LLM (rare)
```

**Cost breakdown** (per query):
| Component | Cost | Notes |
|-----------|------|-------|
| Embedding lookup (pgvector) | Free | Database retrieval |
| External model inference | Free | Lightweight model |
| Fallback LLM (1% of queries) | $0.00001 × 1% | Rare |
| **Total per query** | **~$0** | **No ongoing API costs** |

**Latency breakdown**:
| Phase | Latency |
|-------|---------|
| Embedding retrieval | <1ms |
| External model inference | 10-50ms |
| Fallback LLM | 100-500ms (rare) |
| **Total** | **<100ms** (acceptable for OLTP) |

**Decision rule**: Use pgvector + external model serving for OLTP if semantic features needed.

---

### SQL-on-Hadoop (Athena, Presto, Trino)

**Status**: NOT RECOMMENDED

**Why**: Stateless architecture doesn't support:
- Persistent embedding caches
- Model storage/versioning
- LLM integration

**If you must**:
- Materialize embeddings externally (S3)
- Use as lookup dimension in Athena
- Cost: Outweighs benefit (move to BigQuery instead)

---

### NoSQL Systems (MongoDB, Elasticsearch, DynamoDB)

**Best practice**: Use MongoDB Atlas Vector Search or Elasticsearch + semantic plugins

**Why not proxy-specific approach**:
- Vector DBs (Weaviate, Milvus) solve this better
- Proxy approximation doesn't add value
- Market has standardized on external vector DBs

---

## Part 4: Implementation Checklist

### For OLAP (BigQuery)

- [ ] Identify semantic queries (filter, rank, classification)
- [ ] Set up API LLM credentials (OpenAI, Claude)
- [ ] Implement sampling strategy (random, stratified)
- [ ] Test proxy training pipeline on small table
- [ ] Set quality threshold (default: t=0.05)
- [ ] Deploy proxy model in BigQuery function
- [ ] Monitor proxy accuracy on production queries
- [ ] Document fallback behavior (when proxy quality < threshold)

### For HTAP (AlloyDB)

- [ ] Pre-identify semantic queries (known workloads)
- [ ] Set up local LLM (Ollama, llama.cpp)
- [ ] Generate embeddings (pgvector extension)
- [ ] Train proxy models offline
- [ ] Version proxy models (store in database)
- [ ] Deploy pre-trained models
- [ ] Monitor data drift (accuracy degradation)
- [ ] Set retraining schedule (weekly, monthly)

### For OLTP (PostgreSQL)

- [ ] Install pgvector extension
- [ ] Design schema for embeddings (column type: vector(1536))
- [ ] Generate embeddings (batch or real-time)
- [ ] Set up external model serving (if needed)
- [ ] Document when to use semantic features
- [ ] Plan for embedding storage growth
- [ ] Monitor query performance impact

---

## Summary Table: Pattern & Strategy Recommendations

| Category | LLM Pattern | Embedding Strategy | Cost | Latency | Complexity |
|----------|-------------|-------------------|------|---------|------------|
| **OLAP** | API (training) | Batch online | $0.026 | Hours | Low |
| **HTAP** | Local LLM | Pre-computed | $0.20/mo | <5ms | Medium |
| **OLTP** | External service | pgvector | $0 | 10-100ms | Medium |
| **SQL-on-Hadoop** | N/A | N/A | N/A | N/A | Not recommended |
| **NoSQL** | Vector DB | Specialized | Variable | 10-100ms | Depends on solution |

---

## Grounding & Sources

1. **Paper** (https://arxiv.org/pdf/2603.15970):
   - Section 4.1: Online vs offline training strategies
   - Table 1: Cost/latency improvements with proxy models
   - Section 5: Empirical evaluation on BigQuery and AlloyDB

2. **Embedding models** (costs, latency):
   - OpenAI Embeddings API documentation
   - Hugging Face embedding benchmarks
   - Text-embedding-3-small vs text-embedding-3-large trade-offs

3. **Database-specific**:
   - BigQuery AI operators documentation
   - AlloyDB PG extensions (pgvector)
   - Elasticsearch semantic search
   - MongoDB Atlas Vector Search

4. **LLM inference**:
   - Ollama documentation (latency benchmarks)
   - llama.cpp performance metrics
   - OpenAI API latency SLAs

5. **Hybrid search**:
   - Reciprocal Rank Fusion (RRF) literature
   - Elasticsearch hybrid search docs
