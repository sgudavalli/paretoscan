# Technology Fit Validation: Which Database Systems Actually Need Proxy Approximation?

## Executive Summary

Proxy approximation (using lightweight ML models to replace expensive LLM inference) is viable for specific use cases within database systems, but **not all database categories equally benefit**. The paper "100x Cost & Latency Reduction: Performance Analysis of AI Query Approximation using Lightweight Proxy Models" (https://arxiv.org/pdf/2603.15970) demonstrates this approach works for:

- **High-volume semantic filtering** (binary/multi-class classification tasks)
- **Semantic ranking** with well-defined rubrics
- **Large-scale OLAP** (BigQuery): where cost is the primary concern
- **Low-latency HTAP** (AlloyDB): where latency is the primary concern

## Problem Domain: When Do Databases Need Semantic Querying?

### The Real Market Need

The paper identifies a genuine problem: practitioners want to augment SQL with AI operators (semantic search, content summarization, intent classification) but face two blockers:

1. **Cost blocker (OLAP)**: LLM inference on millions of rows is economically unfeasible
   - BigQuery's AI.IF operator: $0.10 per 1M API calls (paper context)
   - 10M row table × LLM cost = prohibitive expense
   - Existing solutions: avoid semantic operators entirely or use external vector DBs

2. **Latency blocker (HTAP)**: LLM calls violate sub-second latency requirements
   - AlloyDB HTAP workloads need <100ms response times
   - LLM inference latency: 100ms-1000ms per row
   - Existing solutions: drop the requirement or use offline batch processing

Evidence this is real:
- Google BigQuery, Databricks, Snowflake, AlloyDB are all building semantic operators into their systems (acknowledged in paper §1)
- The problem existed before proxy approximation: predictive row skipping (Jo & Trummer 2024), model cascading (Patel et al. 2024)
- Market is moving: cloud vendors competing on AI operator performance

## Assessment Per Database Category

### 1. OLAP / Data Warehouse (BigQuery, Redshift, Snowflake, Azure Synapse)

**Technology Fit: ✅ HIGH - Cost blocker is real and painful**

- **Why it's needed**: Analysts want semantic filters on massive datasets (millions→billions of rows)
- **Current approach**: Query entire table with LLM operators → prohibitive cost
- **Proxy approximation solves**: With online proxy training, paper shows **728x cost savings** on 10M rows while preserving accuracy
- **Evidence from paper**: BigQuery AI.IF operator benchmark (Table 1)
  - Offline proxy: 792x cost savings
  - Online proxy: 728x cost savings
- **Applicability**: Limited to **classification-reducible tasks** (sentiment, spam detection, intent classification)
- **Not applicable**: Complex reasoning tasks, multi-step reasoning, ambiguous classification boundaries

**Conclusion**: Proxy approximation is **viable and valuable** for OLAP systems that need semantic filtering/ranking at scale.

---

### 2. HTAP Systems (TiDB, CockroachDB, ClickHouse, Doris)

**Technology Fit: ✅ HIGH - Latency blocker is real and critical**

- **Why it's needed**: Interactive applications need semantic features in real-time (e.g., user categorization on INSERT/SELECT)
- **Current approach**: Async batch processing or external ML pipeline → poor user experience
- **Proxy approximation solves**: Offline pre-trained proxy models → **991x latency improvement** (Table 1) with sub-second response times
- **Evidence from paper**: AlloyDB HTAP benchmark (Table 1)
  - Offline proxy: 991x latency improvement
  - Enables sub-second queries on semantic classification
- **Applicability**: Requires **offline pre-training** on known workloads
- **Not applicable**: Ad-hoc queries, one-off analyses, highly variable semantic tasks

**Conclusion**: Proxy approximation is **viable and valuable** for HTAP systems, but requires operational overhead (model retraining on data drift).

---

### 3. SQL-on-Hadoop (Athena, Presto, Trino, Spark SQL)

**Technology Fit: ⚠️ MEDIUM - Cost blocker exists, but architectural mismatch**

- **Why it might be needed**: Data lake queries sometimes need semantic operators
- **Current approach**: Materialize to data warehouse (BigQuery/Redshift) OR external ML serving
- **Proxy approximation applicability**: Technically possible with online training (same as BigQuery)
- **Architectural mismatch**: SQL-on-Hadoop systems are **stateless query engines**
  - Cannot maintain persistent embedding caches efficiently
  - Cannot perform offline model training in the same infrastructure
  - Model serving introduces additional infrastructure dependency
- **Market evidence**: No major SQL-on-Hadoop vendor (Databricks, Cloudera, Apache) is building semantic operators natively
  - Customers move workloads to data warehouses (Snowflake, BigQuery) for semantic capabilities
  - Recommendation engines still use external ML systems (no SQL-on-Hadoop integration)
- **Cost model**: Online proxy training overhead (embedding generation, LLM labeling for training data) may negate savings vs. staying in cloud data warehouse

**Conclusion**: Proxy approximation is **theoretically viable but not practically needed** here—market doesn't see SQL-on-Hadoop as the right place for semantic operators. Practitioners move to OLAP systems instead.

---

### 4. OLTP Systems (PostgreSQL, MySQL, Oracle, SQL Server)

**Technology Fit: ⚠️ MEDIUM-LOW - Latency blocker is real for some use cases only**

- **Why it might be needed**: 
  - Real-time recommendation ranking (e.g., ranking product recommendations in response to user query)
  - Spam/fraud detection on user-submitted content (e.g., classification before INSERT)
  - Semantic search over user-generated content (e.g., finding similar posts/documents)
- **Current approach**: External microservice layer or dedicated ML model serving
- **Proxy approximation applicability**: 
  - ✅ Works for simple, well-defined classification tasks
  - ❌ OLTP systems are **not optimized for embedding storage/retrieval**
  - ❌ Extensions (pgvector) are recent and not universally adopted
  - ❌ No built-in LLM integration (unlike BigQuery, Redshift native AI operators)
- **Market mismatch**: OLTP practitioners don't expect semantic features in the database
  - Semantic logic typically lives in application layer or separate ML system
  - When needed, practitioners use:
    - External vector DBs (Pinecone, Weaviate) + embeddings as foreign lookup
    - Microservices (Python Flask → Ollama local LLM → database)
    - Cloud AI services (AWS Bedrock, Google Vertex) + application-level filtering
- **Why built-in proxy approximation is not mainstream**: 
  - OLTP vendors (PostgreSQL community, Oracle) haven't prioritized AI operators as a core feature
  - The semantic search use case is **relatively new** and not yet a primary OLTP workload
  - Embedding storage requires schema changes (pgvector columns) that don't fit traditional OLTP design
- **Rare valid case**: PostgreSQL + pgvector + pre-computed embeddings (offline scenario only)

**Conclusion**: Proxy approximation is **theoretically viable but not widely needed** in OLTP systems. The market solved this differently: external ML services + application-layer orchestration. When OLTP systems do need semantic features, practitioners use extensions + external inference, not built-in database operators.

---

### 5. NoSQL Systems (MongoDB, Elasticsearch, DynamoDB, Cassandra, Redis, Milvus, Weaviate)

**Technology Fit: ❌ LOW - Misaligned with use case**

- **Why it might seem needed**: NoSQL systems store unstructured data (documents, JSON) where semantic search is valuable
- **Current approach**: 
  - Elasticsearch has built-in full-text search + BM25 (hybrid with semantics via plugins)
  - MongoDB Atlas + Vector Search (partner integration with providers like Weaviate)
  - DynamoDB: No semantic operators; customers use external vector DB
  - Milvus/Weaviate: Purpose-built vector databases, already optimized for semantic search
- **Why proxy approximation is misaligned**:
  - ✅ NoSQL systems CAN store embeddings (as fields, documents, etc.)
  - ❌ But **proxy models require labeled training data**, which means LLM calls anyway
  - ❌ NoSQL systems don't have native SQL operators to reformulate as classification tasks
  - ❌ Semantic search is already solved by purpose-built vector DBs (Milvus, Weaviate)
- **Where semantic queries live in NoSQL**:
  - **Elasticsearch**: Full-text + semantic via RRF (reciprocal rank fusion with semantic search)
  - **MongoDB Atlas Vector Search**: Uses embedding indexes (externally generated)
  - **Purpose-built vector DBs**: Milvus, Weaviate, Pinecone (already optimized; proxy approximation adds no value)
- **The real need**: Vector **storage and retrieval at scale**, not semantic classification via proxy
- **Proxy approximation doesn't solve NoSQL problems**:
  - Cannot make semantic search cheaper (the bottleneck is embedding generation, not classification)
  - Cannot make semantic search faster (vector similarity search is already fast)
  - Introduces complexity without payoff

**Conclusion**: Proxy approximation is **not applicable** to NoSQL systems. These systems either don't need semantic search (DynamoDB), already have it via partners (MongoDB), or are purpose-built for it (Milvus, Weaviate). The problem proxy approximation solves (LLM cost/latency for classification) doesn't exist in the NoSQL stack.

---

## Summary: Which Database Categories Actually Need Proxy Approximation?

| Category | Fit | Blocker | Status | Recommendation |
|----------|-----|---------|--------|-----------------|
| **OLAP/Data Warehouse** | ✅ HIGH | Cost (millions of rows) | Real, validated | **Research priority: HIGH** |
| **HTAP Systems** | ✅ HIGH | Latency (sub-second) | Real, emerging | **Research priority: HIGH** |
| **SQL-on-Hadoop** | ⚠️ MEDIUM | Cost (architectural mismatch) | Weak | **Research priority: LOW** (lighter scan) |
| **OLTP Systems** | ⚠️ MEDIUM-LOW | Latency (external solutions preferred) | Weak, niche | **Research priority: MEDIUM** (focus: pgvector use case) |
| **NoSQL Systems** | ❌ LOW | N/A (solved differently) | Not applicable | **Research priority: LOW** or skip |

---

## Key Insights

1. **Proxy approximation is not a universal solution**: It solves a specific, high-value problem in OLAP (cost) and HTAP (latency) but doesn't apply well to other categories.

2. **The market already voted**: Cloud vendors (Google, AWS, Databricks) are building semantic operators natively into OLAP/HTAP systems because that's where the pain is. They're NOT building into OLTP or SQL-on-Hadoop.

3. **Classification requirement is hard**: Proxy approximation only works for tasks that can be reformulated as classification (sentiment, spam, intent). Complex semantic reasoning, ranking with nuance, and ambiguous boundaries fall back to LLMs (paper Section 5.4).

4. **Applicability varies by deployment**:
   - **Online proxy training**: OLAP workloads (cost amortization across millions of rows)
   - **Offline proxy training**: HTAP workloads (sub-second latency requirement, needs pre-training)
   - **External ML**: OLTP/NoSQL (current market norm)

5. **Operational complexity**: Offline proxy models require monitoring, retraining on data drift, and testing on data slices (paper Section 4.1). This is a real cost that paper acknowledges but doesn't deeply analyze.

---

## Research Scope Recommendation

**Proceed with high-priority deep dives:**
- t_69238997: OLAP/Data Warehouse research (BigQuery, Redshift, Snowflake, Synapse)
- t_cda2cc75: HTAP systems research (TiDB, CockroachDB, ClickHouse, Doris)

**Proceed with medium-priority scans:**
- t_fe118063: OLTP systems research (focus: pgvector + offline pre-trained scenarios, skip generic "OLTP doesn't need this" paths)
- t_b2520307: SQL-on-Hadoop research (scan, note architectural mismatch, confirm market doesn't see this as viable)

**Reconsider or skip:**
- t_5d2e8bb5: NoSQL systems (proxy approximation doesn't solve their problems; skip or do very light scan to confirm)

---

## Grounding & Sources

1. **Paper**: https://arxiv.org/pdf/2603.15970 — defines proxy approximation, shows cost/latency gains (Tables 1, 2, 8, 9)
2. **Market evidence**: BigQuery, AlloyDB, Databricks, Snowflake are all integrating AI operators natively (acknowledged in paper §1)
3. **Architectural reasoning**: SQL-on-Hadoop is stateless (Presto, Trino docs); NoSQL solutions exist separately (Milvus, Weaviate, Pinecone market positioning)
4. **Academic context**: Prior work citations (Jo & Trummer 2024, Patel et al. 2024, Russo et al. 2025, Shankar et al. 2024) confirm the problem exists primarily in OLAP/HTAP
