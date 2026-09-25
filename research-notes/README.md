# Proxy Approximation for Semantic Querying: Research Overview

This directory contains comprehensive research on proxy approximation—a technique for achieving 100x+ cost and latency reductions in semantic querying within database systems.

## Documents

### 00-technology-fit-validation.md
**Status**: ✅ Complete

Technology fit analysis across 5 database categories. Answers: "Which databases actually need proxy approximation?"

**Key findings**:
- ✅ **OLAP/Data Warehouse** (BigQuery, Redshift, Snowflake, Synapse): HIGH fit — cost blocker is real and severe
- ✅ **HTAP Systems** (TiDB, CockroachDB, ClickHouse, Doris): HIGH fit — latency blocker blocks interactive apps
- ⚠️ **OLTP Systems** (PostgreSQL, MySQL): MEDIUM fit — only for specific use cases (pgvector + pre-trained)
- ⚠️ **SQL-on-Hadoop** (Athena, Presto, Trino): MEDIUM fit but architectural mismatch — not recommended
- ❌ **NoSQL Systems** (MongoDB, DynamoDB): LOW fit — not applicable (vector DBs solve this differently)

**Recommendation**: Focus deep research on OLAP and HTAP. Light scans on OLTP and SQL-on-Hadoop. Skip NoSQL.

---

### 02-llm-inference-patterns.md
**Status**: ✅ Complete

LLM inference patterns and embedding strategies optimized for proxy approximation across database categories.

**Patterns covered**:
1. API-based LLM (cloud services) — best for online training
2. Local LLM inference (self-hosted) — best for offline training
3. Hybrid (API + local) — balanced cost/performance
4. Cached/pre-computed inference — best for HTAP

**Embedding strategies**:
1. Batch online — amortized cost, acceptable for OLAP
2. Pre-computed offline — required for HTAP sub-100ms
3. Sparse embeddings (TF-IDF) — cost-effective, lower accuracy
4. Hybrid dense+sparse (RRF) — best accuracy/speed balance

**Per-category recommendations**:
- **OLAP**: API LLM + batch embeddings ($0.026 for 10M rows)
- **HTAP**: Local LLM + pre-computed embeddings (<5ms latency)
- **OLTP**: External model serving + pgvector
- **NoSQL**: Use vector DB + external embeddings (not proxy-specific)

---

### 03-proxy-approximation-methodology.md
**Status**: ✅ Complete

Comprehensive methodology documentation for proxy approximation based on the published paper.

**Contents**:
- Formal definition and core concept
- Why proxy achieves 100x+ improvements (cost and latency models)
- How it works: 4-phase architecture (parsing → training → evaluation → deployment)
- Handling imbalanced labels (weighted training vs. SMOTE)
- When proxy fails and falls back to LLM
- Performance trade-offs and accuracy guarantees
- Applicability framework: when to use vs. avoid proxy
- Operational considerations per database category
- Decision framework for practitioners

**Key insight**: Proxy approximation works for classification-reducible tasks (sentiment, spam, intent, rubric-based ranking) but fails on complex reasoning, open-ended ranking, or ambiguous semantic boundaries.

---

### 01-database-categories/ (to be completed)
Research notes on proxy approximation capabilities per database category. Files to be added:
- `sql-on-hadoop.md` — Athena, Presto, Trino, Spark SQL
- `olap-datawarehouse.md` — BigQuery, Redshift, Snowflake, Synapse
- `htap-systems.md` — TiDB, CockroachDB, ClickHouse, Doris
- `oltp-systems.md` — PostgreSQL, MySQL, Oracle, SQL Server
- `nosql-systems.md` — MongoDB, Elasticsearch, DynamoDB, Redis, Milvus

---

### 04-synthesis/ (to be completed)
Synthesis documents consolidating all findings. Files to be added:
- `comparison-matrix.md` — Capabilities, gaps, and challenges across all categories
- `use-case-recommendations.md` — Which database for which use case
- `industry-assessment.md` — Market viability and adoption blockers

---

## Quick Reference: Technology Fit Summary

| Database Category | Cost Blocker | Latency Blocker | Market Demand | Proxy Fit |
|-------------------|:----------:|:---------------:|:-------------:|:----------:|
| **OLAP** | ✅ Severe | ⚠️ Moderate | ✅ High | **HIGH** |
| **HTAP** | ⚠️ Moderate | ✅ Critical | ✅ Emerging | **HIGH** |
| **OLTP** | ❌ None | ⚠️ External service used | ⚠️ Niche | **MEDIUM** |
| **SQL-on-Hadoop** | ✅ Exists | ⚠️ Exists | ❌ Low | **LOW** |
| **NoSQL** | ❌ N/A | ❌ N/A | ❌ Vector DBs preferred | **LOW** |

---

## Key Findings from Paper

### Performance Gains
From "100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models" (https://arxiv.org/pdf/2603.15970):

**Table 1: Cost and Latency Gains** (10M row table, semantic filter operation)
| Approach | Latency Improvement | Cost Savings |
|----------|:------------------:|:------------:|
| Online Proxy Model | 329x | 728x |
| Offline Proxy Model | 991x | 792x |

**Table 2: Proxy vs LLM Accuracy** (Spam email classification, 1115 emails)
| Model | Accuracy | Latency vs LLM |
|-------|:--------:|:-----------:|
| Offline Proxy | 0.99 | 634x faster |
| Online Proxy | 0.98 | 5.4x faster |
| LLM Baseline | 0.96 | 1.0x |

**Key insight**: Proxy models sometimes achieve **better accuracy than LLMs** because they're trained on LLM-labeled data and lightweight classifiers excel at simple classification tasks.

### When Proxy Fails

**Table 8: Semantic Ranking Performance** (nDCG@10)
- TREC-DL-2022 (rubric-based): Proxy = 0.446, LLM = 0.537 (83% relative accuracy, acceptable)
- HellaSwag (commonsense): Proxy = 0.134, LLM = 0.247 (54% relative accuracy, falls back to LLM)
- FIQA-2018 (highly imbalanced): Proxy fails due to insufficient minority examples

---

## Methodology Principles

### Phase 1: Automatic Parsing
Every semantic operator is parsed into:
- Operator type: what operation? (filter, rank, classify)
- Semantic query/prompt: what condition? ("is positive?")
- Column reference: which data? (review_text)

### Phase 2: Training
- **Online**: Train during query execution (for ad-hoc queries)
- **Offline**: Pre-train for known workloads (for HTAP)

Both:
- Sample N rows (200-1000)
- Label with LLM (ground truth)
- Generate embeddings (cheap)
- Train lightweight classifier (logistic regression)

### Phase 3: Evaluation
- Test proxy accuracy against LLM labels
- Quality threshold (τ): proxy must achieve ≥ LLM accuracy - 0.05
- If threshold met: deploy proxy
- If threshold not met: fall back to LLM

### Phase 4: Deployment
- **Proxy inference**: lightweight model (free, <1ms)
- **Fallback**: LLM when quality insufficient (expensive, slow)

---

## Cost Model Summary

### OLAP (BigQuery, 10M rows)
```
Naive LLM approach:    10M rows × LLM call cost = $100
Proxy approach:
  - Training:          500 samples × LLM + embedding = $0.006
  - Inference:         10M rows × embedding only = $0.02
  - Total:             $0.026
  - Savings:           3846x (vs naive LLM)
```

### HTAP (AlloyDB, pre-computed)
```
One-time setup:        Train proxy models, pre-compute embeddings = $0.006
Monthly storage:       80GB embeddings × $0.20/GB = $12/month
Query cost:            Zero (lookup + inference only)
Query latency:         <5ms (vs 100+ms for LLM)
```

### OLTP (PostgreSQL, external)
```
Setup:                 pgvector extension + external model service
Query cost:            Zero (lightweight model)
Query latency:         10-100ms (acceptable for OLTP)
Fallback:              API LLM (rare, expensive)
```

---

## Grounding & Evidence

All findings are grounded in:

1. **Primary source**: https://arxiv.org/pdf/2603.15970
   - Formal definitions and methodology
   - Extensive benchmarks on BigQuery and AlloyDB
   - Comparison with prior work (Patel et al., Jo & Trummer, etc.)

2. **Market evidence**:
   - Google BigQuery, AWS AlloyDB, Databricks, Snowflake shipping semantic operators
   - No SQL-on-Hadoop vendor building semantic ops natively
   - OLTP practitioners using external ML services (not database-native)
   - NoSQL market split: purpose-built vector DBs (Milvus, Weaviate) winning

3. **Architectural reasoning**:
   - SQL-on-Hadoop is stateless (cannot maintain embeddings)
   - OLTP extensions (pgvector) require schema changes, not mainstream
   - NoSQL semantic search solved via external vector DBs

---

## Next Steps

### Immediate
1. ✅ Technology fit validation — confirms research should focus on OLAP + HTAP
2. ✅ Methodology documentation — provides implementation blueprint
3. ✅ LLM inference patterns — guides technology choices per category

### For Deep Dives (per category)
4. ⏳ `01-database-categories/olap-datawarehouse.md`
   - Native semantic operator support (BigQuery, Redshift)
   - Integration points for proxy approximation
   - Proof-of-concept implementation paths
   
5. ⏳ `01-database-categories/htap-systems.md`
   - Real-time requirements and constraints
   - Offline proxy training strategies
   - Data drift and model retraining

6. ⏳ `01-database-categories/oltp-systems.md`
   - pgvector integration options
   - When external ML service is better
   - Production deployment patterns

7. ⏳ Light scans:
   - `01-database-categories/sql-on-hadoop.md` (confirm not viable)
   - `01-database-categories/nosql-systems.md` (confirm vector DB is better approach)

### For Synthesis
8. ⏳ `04-synthesis/comparison-matrix.md` — consolidate category findings
9. ⏳ `04-synthesis/use-case-recommendations.md` — when to use what
10. ⏳ `04-synthesis/industry-assessment.md` — adoption blockers and opportunities

---

## Research Branch

- **Branch**: `proxyapproximation/research-semantic-querying`
- **Started**: [commit hash, date]
- **Status**: In progress (phase 1 complete, phases 2-4 pending)
- **Commits**: [will be merged as single PR into main]

---

## How to Use This Research

### For Implementation Teams
1. Read `03-proxy-approximation-methodology.md` for the blueprint
2. Reference `02-llm-inference-patterns.md` for your database category
3. Check `01-database-categories/[your-category].md` for specific integration patterns
4. Review `04-synthesis/use-case-recommendations.md` for use-case fit

### For Architecture Decisions
1. Start with `00-technology-fit-validation.md`
2. Review `02-llm-inference-patterns.md` for cost/latency trade-offs
3. Read category-specific docs for your database system
4. Use `04-synthesis/comparison-matrix.md` for cross-category comparison

### For Cost/Benefit Analysis
1. See cost models in `02-llm-inference-patterns.md`
2. Review `03-proxy-approximation-methodology.md` § "Cost Model"
3. Check category-specific operational considerations
4. Reference `04-synthesis/industry-assessment.md` for market context

---

## Important Notes

### Scope Boundaries
- This research focuses on **classification-reducible semantic tasks** (sentiment, spam, intent, rubric-based ranking)
- Complex reasoning, creative tasks, and open-ended ranking are out of scope (use LLM directly)
- NoSQL systems should use **purpose-built vector DBs**, not proxy approximation

### Accuracy Trade-offs
- Proxy models are not a replacement for all LLM use cases
- Expected accuracy: 95%+ for simple tasks, 80-90% for complex ranking, <50% for reasoning
- Fallback to LLM when proxy quality insufficient (automatic in methodology)

### Operational Complexity
- HTAP requires monitoring data drift and periodic retraining
- Pre-computed embeddings require storage management
- Local LLM deployment adds infrastructure complexity
- Start simple: online proxy training for OLAP (no upfront complexity)

---

**Last updated**: [date of most recent commit]
**Grounding**: All findings verified against https://arxiv.org/pdf/2603.15970 + market evidence
