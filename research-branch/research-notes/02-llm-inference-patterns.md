# LLM Inference Patterns for Proxy Approximation

## Executive Summary

The choice of LLM inference pattern significantly impacts proxy approximation cost and latency. This document outlines the 4 patterns and their implications for embedding handling and database integration.

**Key finding**: Embedding strategy is **not a separate decision** — it's determined by which LLM inference pattern you choose.

---

## Part 1: LLM Inference Patterns

### Pattern 1: API-Based LLM Inference (Cloud LLM Services)

**What it is**: Call remote LLM API (OpenAI, Anthropic, Google, Claude) for proxy training and fallback inference

**Cost model**:
| Operation | Cost per 1M tokens |
|-----------|-------------------|
| GPT-4 (claude-3.5-sonnet) | ~$0.003-0.005 |
| GPT-3.5 (faster models) | ~$0.0001-0.0005 |
| Google Gemini | ~$0.0001-0.0002 |

**Latency**:
- Per-call latency: 100-500ms (API round-trip)
- Throughput: 100-1000 tokens/sec

**Embedding handling**: **On-the-fly generation** (no pre-computation)
- Generate embeddings during query execution (cheap API cost)
- Cost: $0.00001 per 1M tokens (embedding API much cheaper than LLM)
- Tradeoff: Acceptable latency overhead for OLAP workloads (1-5 seconds amortized across millions of rows)

**Use case**: OLAP online proxy training
```
BigQuery query arrives:
1. Sample 500 rows
2. Call API LLM to label samples → $0.005
3. Call API embedding service to generate vectors → $0.001
4. Train lightweight proxy model → free
5. Deploy proxy for 10M rows
6. Cost total: $0.026 (vs $100 naive LLM)
```

**Best for**:
- ✅ OLAP queries (cost is primary concern, latency acceptable)
- ✅ Ad-hoc queries (can't pre-compute)
- ✅ Cost-conscious deployments (pay-per-use model)

**Worst for**:
- ❌ HTAP sub-100ms requirements (training latency too high)
- ❌ High-frequency labeling (API cost accumulates)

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
- Throughput: 10-100 tokens/sec

**Hardware examples**:
- M5 Max (64GB unified memory): Can run 13B-30B models efficiently
- 24GB GPU: Can run 7B-13B models
- 48GB GPU: Can run 34B-70B models

**Embedding handling**: **On-the-fly generation** (same as Pattern 1)
- Use local embedding API or pre-trained embedding model
- Cost: Free (self-hosted)
- Benefit: No cloud dependencies, works offline

**Use case**: Offline proxy training (cost-sensitive)
```
AlloyDB offline training:
1. Run ollama serve llama2:13b locally
2. Sample 500 rows
3. Call local LLM for labeling → free (runs locally)
4. Time: 500 rows × 2-5s per row = 30-40 min
5. Generate embeddings locally → free
6. Train proxy model → free
7. Deploy pre-trained proxy
```

**Best for**:
- ✅ Offline proxy training (can afford slower labeling)
- ✅ Cost-sensitive deployments (no API costs)
- ✅ Private data (no cloud calls)
- ✅ Pre-training for known HTAP workloads

**Worst for**:
- ❌ High-throughput labeling (slow per-token)
- ❌ Complex reasoning tasks (smaller local models less capable)
- ❌ Real-time requirements

---

### Pattern 3: Hybrid Inference (API for Training, Local for Fallback)

**What it is**: Use API LLM for fast proxy training, local LLM for fallback inference

**Cost model**:
| Phase | Cost |
|-------|------|
| Training (API LLM + embedding) | $0.006 (labeling 500 samples) |
| Proxy inference | Free (lightweight model) |
| Fallback (local LLM) | Free (self-hosted) |

**Latency**:
- Training: 100-500ms per sample (API)
- Proxy inference: <1ms (lightweight)
- Fallback: 500ms-2s (local LLM)

**Embedding handling**: **Pre-computed** (stored in database)
- Why: Need to support both fast inference (proxy) and fallback (local LLM)
- Pre-compute embeddings once, reuse for both
- Cost: One-time embedding generation + storage
- Benefit: Sub-millisecond inference time, amortized training cost

**Example architecture**:
```
Query arrives → Check proxy exists?
├─ YES: Use proxy (<1ms, free)
│   └─ Lookup pre-computed embedding
│   └─ Lightweight ML inference
│   └─ Return result
└─ NO: Train proxy on-the-fly
    ├─ Sample rows
    ├─ Label with API LLM ($0.005)
    ├─ Use pre-computed embeddings
    ├─ Train proxy model
    ├─ If quality good: cache proxy, use for future queries
    └─ If quality bad: fall back to local LLM (free)
```

**Cost breakdown** (10M row table):
| Phase | Cost |
|-------|------|
| Training (one-time) | $0.006 |
| Embedding storage | $0.20/month |
| Query inference | Free |
| **Total/month** | **$0.20** |

**Best for**:
- ✅ OLAP + HTAP hybrid (balances cost and latency)
- ✅ Production deployments (reliable fallback)
- ✅ Known workloads + ad-hoc queries (mixed)
- ✅ Organizations with API budget + local infrastructure

**Worst for**:
- ❌ Extremely cost-sensitive (API LLM training cost)
- ❌ Storage-constrained (embedding storage overhead)

---

### Pattern 4: Cached/Pre-Computed Inference (Offline Only)

**What it is**: Generate everything (embeddings + proxy models) offline, use at query time with zero inference cost

**Cost model**:
| Phase | Cost |
|-------|------|
| Offline training (one-time) | $0.006 (local LLM labeling, free) or $0.005 (API LLM labeling) |
| Embedding storage | 8KB per row (typical) |
| Embedding generation (one-time) | $0.02 (10M rows) |
| Query time | Zero (lookup only) |

**Latency**:
- Query time: <1ms (direct lookup + inference)
- No training overhead in critical path

**Embedding handling**: **Pre-computed, materialized in database**
- Store embeddings in pgvector, BigQuery ML, etc.
- Store proxy models as functions or external services
- Result: Zero inference cost at query time

**Example**:
```
AlloyDB offline proxy:
1. Pre-train proxy models for 100 known queries (offline, local LLM)
2. Pre-compute embeddings for entire table (stored in pgvector)
3. At query time:
   ├─ Load pre-trained proxy model
   ├─ Lookup pre-computed embedding
   ├─ Single inference (<1ms)
   └─ Return result
```

**Cost breakdown** (10M row table, BigQuery):
| Phase | Cost | Notes |
|-------|------|-------|
| Offline training | $0.006 | Local LLM labeling (free) + vCPU |
| Offline embedding generation | $0.02 | One-time, amortized |
| Storage | $0.20/month | 80GB embeddings |
| Query inference | Free | Pre-computed |

**Latency breakdown**:
| Phase | Latency |
|-------|---------|
| Embedding lookup | <1ms |
| Proxy model inference | <1ms |
| **Total** | **<5ms** |

**Best for**:
- ✅ HTAP sub-100ms requirements
- ✅ Frequently queried tables (cost amortization)
- ✅ Stable workloads (known queries)
- ✅ Interactive applications

**Worst for**:
- ❌ Ad-hoc queries (can't pre-compute)
- ❌ Rapidly changing data (embedding staleness)
- ❌ Storage-constrained environments (80GB for 10M rows)
- ❌ Rare queries (cost amortization poor)

---

## Part 2: Per-Pattern Embedding Strategy Details

### Pattern 1 & 2: On-the-Fly Embeddings

**Cost-latency trade-off** (from paper Table 6, Amazon Polarity dataset):

| Table Size | Cost Improvement | Latency Improvement |
|-----------|:---------------:|:------------------:|
| 10,000 | 2x | 1.3x |
| 100,000 | 2.5x | 3x |
| 1,000,000 | 2.5x | 5x |
| 10,000,000 | 2.5x | 5x |

**Why these ratios**:
- Cost: Embedding generation is ~33% of LLM cost; proxy eliminates 67% of LLM cost
- Latency: Amortized across large row counts in OLAP (parallelization helps)

**Implementation**:
```python
# OLAP (BigQuery) - Pattern 1
def proxy_filter_with_on_the_fly_embeddings(table, condition):
    sample = random_sample(table, 500)
    embeddings = api_embedding_service(sample)  # $0.001
    labels = api_llm(sample, condition)         # $0.005
    proxy_model = train_logistic_regression(embeddings, labels)
    
    all_embeddings = api_embedding_service(table)  # $0.02 for 10M
    predictions = proxy_model.predict(all_embeddings)
    return predictions
```

---

### Pattern 3 & 4: Pre-Computed Embeddings

**Cost-latency trade-off** (from paper Table 6, Amazon Polarity dataset):

| Table Size | Cost Improvement | Latency Improvement |
|-----------|:---------------:|:------------------:|
| 10,000 | 9x | 111x |
| 100,000 | 81x | ~900x |
| 1,000,000 | 422x | ~5000x |
| 10,000,000 | 728x | ~320x |

**Why these ratios**:
- Cost: No embedding generation per query (amortized once)
- Latency: Massive because no embedding generation needed per query

**Storage calculation** (10M row table):
- Embedding dimension: 1536 (OpenAI text-embedding-3-small)
- Bytes per embedding: 1536 dimensions × 4 bytes = 6,144 bytes
- Total storage: 10M × 6KB = 60GB
- Storage cost: $0.20/GB/month (AWS) = ~$12/month

**Implementation**:

```python
# AlloyDB (HTAP) - Pattern 4, Pre-computed
def setup_offline_proxy():
    # One-time setup (offline)
    sample = random_sample(table, 500)
    embeddings = local_embedding_model(sample)  # free
    labels = local_llm(sample, condition)       # free
    proxy_model = train_logistic_regression(embeddings, labels)
    
    # Pre-compute all embeddings
    all_embeddings = local_embedding_model(table)
    store_in_pgvector(table_name, all_embeddings)
    store_proxy_model(condition, proxy_model)

def query_with_precomputed_proxy(condition):
    # Query time: ultra-fast
    proxy_model = load_proxy_model(condition)
    embeddings = lookup_pgvector(condition)  # <1ms
    predictions = proxy_model.predict(embeddings)  # <1ms
    return predictions
```

---

## Part 3: Pattern Selection Per Database Category

### OLAP / Data Warehouse (BigQuery, Redshift, Snowflake)

**Recommended**: **Pattern 1 (API LLM + On-the-fly embeddings)**

**Why**:
- Cost is primary blocker (millions of rows)
- Latency acceptable (hours of batch processing)
- On-the-fly embeddings work because cost is amortized across dataset
- No pre-computing needed for ad-hoc queries

**Cost breakdown** (10M rows):
- Naive LLM: $100
- Proxy (Pattern 1): $0.026
- **Savings: 3846x**

**Latency breakdown**:
- Proxy training: 1-2 minutes
- Embedding + inference: 1-5 hours (batch)
- **Total: Hours (acceptable for OLAP)**

**Implementation checklist**:
- [ ] Set up API LLM credentials (OpenAI, Claude, Gemini)
- [ ] Implement sampling strategy (random, stratified)
- [ ] Create embedding API calls (batch)
- [ ] Train lightweight classifier (logistic regression)
- [ ] Set quality threshold (default: t=0.05)
- [ ] Monitor proxy accuracy on production queries
- [ ] Document fallback behavior

---

### HTAP Systems (AlloyDB, TiDB, CockroachDB, ClickHouse)

**Recommended**: **Pattern 4 (Offline pre-computed)**

**Why**:
- Latency is critical blocker (sub-100ms needed)
- Pre-computed embeddings required for <5ms inference
- Pre-trained models eliminate training latency from critical path
- Works for known workloads

**Cost breakdown** (10M rows):
- One-time training: $0.006 (local LLM, free)
- Monthly storage: $0.20
- Query inference: Free
- **Savings: LLM baseline eliminated**

**Latency breakdown**:
- Embedding lookup: <1ms
- Proxy inference: <1ms
- **Total: <5ms (vs 100ms+ for LLM)**

**Operational overhead**:
- Monitor data drift (model degradation over time)
- Retrain on new data (weekly, monthly)
- Versioning: track which proxy model trained when
- Test on data slices (WHERE clauses filter differently)

**Implementation checklist**:
- [ ] Identify high-frequency semantic queries
- [ ] Set up local LLM (Ollama, llama.cpp)
- [ ] Pre-generate embeddings (pgvector extension)
- [ ] Train proxy models offline
- [ ] Version proxy models in database
- [ ] Deploy with monitoring
- [ ] Set retraining schedule
- [ ] Implement data drift detection

---

### OLTP Systems (PostgreSQL, MySQL, Oracle, SQL Server)

**Recommended**: **Pattern 3 (Hybrid: API training + local fallback) OR Pattern 2 (Local LLM only)**

**Why**:
- Real-time latency important (100ms acceptable)
- External model serving already common pattern
- Pre-computed embeddings optional (depends on query patterns)

**Cost breakdown** (per query):
- Lightweight model inference: Free
- Fallback LLM (rare): <1% of queries, externalized cost

**Latency breakdown**:
- Model inference: 10-50ms
- Fallback LLM: 100-500ms (rare)
- **Total: <100ms (acceptable for OLTP)**

**Architecture**:
```
PostgreSQL + pgvector extension
         ↓
Application layer (orchestration)
         ↓
External model serving (embedding + proxy inference)
         ↓
Fallback: API LLM (rare)
```

**Implementation checklist**:
- [ ] Install pgvector extension
- [ ] Design schema for embeddings
- [ ] Generate embeddings (batch or real-time)
- [ ] Set up external model serving
- [ ] Document when to use semantic features
- [ ] Monitor query performance
- [ ] Plan for embedding storage growth

---

### SQL-on-Hadoop (Athena, Presto, Trino)

**Recommended**: **Not recommended** (architectural mismatch)

**Why**:
- Stateless engines can't maintain embedding caches
- No native model deployment
- Embedding management overhead outweighs savings
- Better to materialize to BigQuery/Redshift instead

---

### NoSQL Systems (MongoDB, Elasticsearch, DynamoDB)

**Recommended**: Use **vector DB** instead (Milvus, Weaviate, Pinecone)

**Why**:
- Purpose-built for semantic search (already solves the problem)
- Proxy approximation adds complexity without benefit
- Embedding generation is the main cost (not LLM per-row)
- Market has standardized on external vector DBs

---

## Summary Table: Pattern → Database → Embedding Strategy

| Pattern | Database | Embedding | Cost/Latency | Complexity |
|---------|----------|-----------|:---:|:---:|
| **1: API LLM** | OLAP | On-the-fly | $0.026 / Hours | Low |
| **2: Local LLM** | Training (offline) | On-the-fly | Free / 30-40min | Low |
| **3: Hybrid** | OLAP + HTAP mixed | Pre-computed | $0.20/mo / <5ms | Medium |
| **4: Cached** | HTAP | Pre-computed | $0.20/mo / <5ms | Medium |
| **N/A** | SQL-on-Hadoop | N/A | N/A | N/A |
| **External VDB** | NoSQL | Specialized | Variable | Depends |

---

## Key Decision Framework

**Choose Pattern 1** if:
- [ ] OLAP workload (cost blocker)
- [ ] Ad-hoc queries (can't pre-compute)
- [ ] API LLM budget available
- [ ] Latency acceptable (hours)

**Choose Pattern 2** if:
- [ ] Offline training only
- [ ] Cost-sensitive (no API budget)
- [ ] Private data (no cloud)
- [ ] Local LLM infrastructure ready

**Choose Pattern 3** if:
- [ ] Hybrid OLAP + HTAP workloads
- [ ] Mixed ad-hoc + known queries
- [ ] API LLM + local fallback available
- [ ] Storage budget for embeddings

**Choose Pattern 4** if:
- [ ] HTAP workload (latency blocker)
- [ ] Known query patterns (can pre-train)
- [ ] Storage available (80GB for 10M rows)
- [ ] Can afford retraining overhead

---

## Grounding & Sources

1. **Paper** (https://arxiv.org/pdf/2603.15970):
   - Section 4.1: Online vs offline training strategies
   - Table 6: On-the-fly vs pre-computed embedding cost/latency comparison
   - Section 5: Empirical evaluation on BigQuery (OLAP) and AlloyDB (HTAP)

2. **Cost references**:
   - OpenAI Embeddings API: $0.00001 per 1M tokens
   - LLM API cost: $0.0001-0.005 per 1M tokens
   - AWS storage: $0.20/GB/month

3. **Database-specific**:
   - BigQuery AI operators documentation
   - AlloyDB pgvector extension
   - Ollama local LLM serving
   - llama.cpp performance benchmarks
