# Proxy Approximation Methodology: Cost-Effective Semantic Querying in Databases

## Definition & Core Concept

**Proxy Approximation** is a technique for dramatically reducing the cost and latency of semantic queries in databases by replacing expensive LLM inference with lightweight ML models for a relevant subset of queries, while falling back to LLMs only when approximation quality falls below a threshold.

### Formal Definition (from paper Definition 3.1)

Let M be a complex model (e.g., LLM: $M_{LLM}$) that maps input $x \in \mathcal{X}$ to output $y \in \mathcal{Y}$, such that $y = M(x)$.

A **proxy model** $M_P$ is a simpler model that maps $x \in \mathcal{X}$ to output $y_P \in \mathcal{Y}$, such that:
- $y_P = M_P(x)$
- $M_P(x) \approx M(x)$ for a relevant subset of $\mathcal{X}$
- The objective is to approximate the behavior of the complex model (LLM) for a specific task or query

### Key Insight: When Does Proxy Approximation Work?

Proxy approximation works **when a semantic task can be reformulated as classification**. Examples:
- ✅ Sentiment classification (positive/negative)
- ✅ Spam detection (spam/not spam)
- ✅ Intent classification (user intent categories)
- ✅ Relevance classification (relevant/irrelevant for ranking)
- ✅ Rubric-based scoring (4-level quality rubric)
- ❌ Complex reasoning (multi-step logic, ambiguous boundaries)
- ❌ Creative tasks (summarization, synthesis)
- ❌ Open-ended ranking without clear rubrics

---

## Why Proxy Approximation Achieves 100x+ Cost/Latency Reduction

### The Cost Model

**LLM-based semantic filtering (naive):**
- Query: Filter 10M rows by semantic condition (e.g., "is positive review?")
- Cost: 1 LLM call per row × 10M rows × LLM cost per call
- BigQuery LLM cost: ~$0.10 per 1M calls → 10M rows = $1.00
- At scale (billions of rows): economically unfeasible

**Proxy model approach:**
1. **Training phase** (one-time per query):
   - Sample N rows (e.g., 200-1000 rows)
   - Label sample with LLM: N × LLM cost per call
   - Generate embeddings for sample: embedding model cost (cheap, <$0.01/1M)
   - Train lightweight classifier (logistic regression, etc.): free

2. **Inference phase** (all 10M rows):
   - Use pre-trained proxy model for all rows: embedding generation + inference only
   - No LLM calls for the 9.99M+ rows

**Cost comparison** (from paper Table 1, 10M rows):
| Approach | LLM Calls | Cost vs Baseline |
|----------|-----------|-----------------|
| Naive LLM baseline | 10M | 1.0x |
| Online proxy | ~200 | 728x savings |
| Offline proxy | ~200 (pre-done) | 792x savings |

The savings come from:
- Amortizing training cost across millions of rows
- Replacing expensive LLM inference with cheap embedding + lightweight ML model

### The Latency Model

**LLM-based semantic ranking (naive):**
- Query: Rank 500 candidate documents by relevance
- Latency: 500 LLM calls × 100-500ms per call = 50-250 seconds
- Blocker for HTAP/interactive apps (need <100ms response time)

**Proxy model approach:**
1. **Training phase** (offline, done once):
   - Label 200 documents with LLM
   - Train embedding-based ranking classifier

2. **Inference phase** (at query time):
   - Score 500 documents with pre-trained proxy: ~10ms total
   - Latency: **100ms baseline → 0.1ms inference = 1000x improvement**

**Latency comparison** (from paper Table 1, 10M rows):
| Approach | Latency |
|----------|---------|
| LLM baseline | 1.0x |
| Online proxy | 5.4x faster (on 1115 rows) |
| Offline proxy | 634x faster (on 1115 rows); scales to 991x on 100K rows |

---

## How Proxy Approximation Works: The Architecture

### Phase 1: Parsing the Semantic Operator

Every incoming semantic query is parsed into three components:
- **Operator type** ($O$): What semantic operation? (filter, rank, summarize, etc.)
- **Semantic query/prompt** ($Q$): What's the semantic condition? ("Is positive review?")
- **Column reference** ($C$): Which column in the table? (review_text)

Only classification-reducible operators proceed. Complex reasoning falls back to LLM.

### Phase 2: Online Proxy Training (for ad-hoc queries)

**Workflow (for BigQuery/OLAP workloads):**

1. **Sampling**: Select representative subset from table
   - Random sampling: simple, works well for balanced distributions
   - Stratified sampling (active learning): better for imbalanced classes
   - Recommended: Random for 99% of cases (cheap, effective)

2. **LLM Labeling**: Label sample with LLM (ground truth for training)
   - Label cost: N samples × LLM call cost
   - Example: 200 samples × $0.00005 per LLM call = $0.01

3. **Embedding Generation**: Convert text to vectors
   - Use high-quality embedding model (e.g., text-embedding-3-small)
   - Cost: much cheaper than LLM ($0.00001 per 1M tokens)
   - Can reuse pre-computed embeddings if available

4. **Model Training**: Train lightweight classifier
   - Model type: embedding + logistic regression (paper default)
   - Training cost: free/negligible
   - Hyperparameters: use defaults (sklearn class_weight="balanced")
   - Imbalanced class handling: weighted training (automatic)

5. **Automatic Evaluation**: Validate proxy against LLM
   - Test proxy on held-out labeled sample
   - Quality metric: accuracy, F1, or task-specific metric
   - Threshold ($\tau$): if proxy accuracy ≥ LLM accuracy - t, deploy proxy
   - Default: t = 0.05 (allow 5% accuracy drop from LLM baseline)

6. **Adaptive Selection**: Deploy proxy or fall back
   - If quality ≥ threshold: **use proxy for entire table** (729x cost savings)
   - If quality < threshold: **fall back to LLM baseline** (avoid poor results)

### Phase 3: Offline Proxy Training (for known workloads in HTAP)

**Workflow (for AlloyDB/HTAP systems):**

1. **Pre-training**: Train proxy models on known queries **before query time**
   - Identify frequent semantic queries (e.g., user_category, content_moderation)
   - Label training set with LLM offline (can use expensive verification techniques)
   - Pre-compute embeddings for training data
   - Train proxy models and store them

2. **Deployment**: At query time, load pre-trained proxy
   - No training overhead: proxy is ready immediately
   - Inference only: embedding + lightweight model prediction
   - Latency: <1ms per row (vs. 100ms+ for LLM)

3. **Monitoring & Retraining**: Handle data drift
   - Monitor proxy accuracy on production queries
   - Retrain when accuracy drops (data distribution shift)
   - Challenge: Requires periodic batch retraining (operational overhead)

---

## Handling Imbalanced Label Distributions

A major challenge: when semantic conditions are imbalanced (e.g., 99% of reviews are positive, 1% negative), training data quality suffers.

### Strategies (paper Section 4.2)

1. **Weighted Training** (default):
   - Assign higher loss weights to minority class
   - Implementation: sklearn `class_weight="balanced"`
   - Cost: negligible
   - Result: Most cases work well

2. **SMOTE** (Synthetic Minority Over-sampling):
   - Generate synthetic minority class examples
   - Use only when insufficient minority samples
   - Cost: more expensive training, but still negligible
   - Result: Recovers quality when needed

### Recommendation
- Start with weighted training (automatic)
- Only use SMOTE if quality still falls below threshold
- Monitor imbalance ratio during sampling (paper Figure 4)

---

## When Proxy Approximation Fails

Proxy approximation falls back to LLM in these scenarios:

### 1. Heavy Class Imbalance
- **Example**: 1 relevant document per query, 499 irrelevant (FIQA dataset)
- **Problem**: Cannot train meaningful classifier with only 1-2 minority examples
- **Result**: Proxy accuracy < 50% → fall back to LLM
- **Paper evidence**: Table 8 (SciFact, FIQA, SCIDOCS all fail)

### 2. Complex Reasoning Tasks
- **Example**: 4-level rubric scoring (TREC-DL-2022)
- **Problem**: Requires nuanced semantic understanding beyond classification
- **Result**: Proxy = 0.446 nDCG@10, LLM = 0.537 → within threshold (paper Table 8)
- **Outcome**: Proxy still works but with accuracy trade-off

### 3. Commonsense Reasoning (HellaSwag)
- **Example**: "Which ending makes sense for this story?"
- **Problem**: Requires commonsense + semantic understanding
- **Result**: Proxy = 0.134 nDCG, LLM = 0.247 → below threshold
- **Outcome**: Fall back to LLM (paper Table 8)

### 4. Tasks Not Reducible to Classification
- **Example**: Summarization, open-ended ranking, creative tasks
- **Problem**: No natural classification formulation
- **Outcome**: Skip proxy, use LLM directly

---

## Performance Trade-offs & Accuracy Guarantees

### Accuracy Trade-off

From paper Table 2 (spam email classification):
| Model | Accuracy | Latency |
|-------|----------|---------|
| Offline Proxy | 0.99 | 634x faster |
| Online Proxy | 0.98 | 5.4x faster |
| LLM Baseline | 0.96 | 1.0x |

**Key observation**: Proxy models **sometimes exceed LLM accuracy** (0.99 vs. 0.96).

**Why?** Proxy models are trained on LLM-labeled data, so they learn what the LLM learned. Simple classification tasks allow embedding-based models to generalize well.

### When Accuracy Drops

From paper Table 8 (semantic ranking):
| Dataset | Proxy vs LLM |
|---------|--------------|
| TREC-DL-2022 | 0.446 vs 0.537 (83% relative accuracy) |
| HellaSwag | 0.134 vs 0.247 (54% relative accuracy) |
| FIQA-2018 | Falls back to LLM (too imbalanced) |

**Threshold rule**: If `accuracy(proxy) >= accuracy(LLM) - t`, deploy proxy.
- Default: t = 0.05 (5% tolerance)
- Aggressive: t = 0.02 (2% tolerance, more LLM fallbacks)
- Lenient: t = 0.10 (10% tolerance, more proxy use)

---

## Applicability: When to Use Proxy Approximation

### ✅ Good Use Cases

1. **Sentiment/polarity classification**
   - Problem: Filter reviews by sentiment
   - Proxy model: Embedding + logistic regression
   - Accuracy: 95%+
   - Cost savings: 700x+

2. **Intent classification**
   - Problem: Categorize user queries by intent
   - Proxy model: Embedding + multi-class classifier
   - Accuracy: 90%+
   - Cost savings: 500x+

3. **Spam/fraud detection**
   - Problem: Identify spam messages in large dataset
   - Proxy model: Embedding + binary classifier
   - Accuracy: 95%+
   - Cost savings: 700x+

4. **Relevance ranking (binary)**
   - Problem: Rank documents by relevance to query
   - Proxy model: Embedding + ranking model
   - Accuracy: 85%+ (depending on domain)
   - Cost savings: 300x+ (training cost still significant)

5. **Rubric-based scoring (well-defined rubrics)**
   - Problem: Score documents by 4-level quality rubric
   - Proxy model: Embedding + multi-class classifier
   - Accuracy: 80%+
   - Cost savings: 400x+ (if rubrics are clear)

### ❌ Poor/No Use Cases

1. **Complex multi-step reasoning**
   - Example: "Determine if this business plan is viable"
   - Reason: Cannot reformulate as simple classification
   - Outcome: Proxy fails, use LLM

2. **Open-ended ranking without rubrics**
   - Example: "Rank these papers by scientific impact"
   - Reason: No clear classification boundary
   - Outcome: Proxy fails, use LLM or specialized re-ranker

3. **Ambiguous semantic boundaries**
   - Example: "Is this review slightly positive or neutral?"
   - Reason: Boundary cases confuse classifier
   - Outcome: Proxy accuracy drops, falls below threshold

4. **Highly imbalanced classes**
   - Example: 1 fraud case per 10,000 transactions
   - Reason: Insufficient minority examples to train
   - Outcome: Proxy fails, use LLM or external fraud model

5. **Creative/generative tasks**
   - Example: "Summarize this document"
   - Reason: No well-defined output space for classification
   - Outcome: Proxy not applicable, use LLM

---

## Architecture: Where Proxy Approximation Lives

### Option 1: Database-Native (OLAP/HTAP)

**Where it runs**: Inside database engine (BigQuery, AlloyDB)
- Advantages:
  - Direct access to table data
  - Atomic query execution
  - No network latency
- Challenges:
  - Requires database vendor support
  - Model storage, versioning, updates

### Option 2: Middleware/Application Layer (OLTP/External)

**Where it runs**: Application service between app and database
- Advantages:
  - Language-agnostic
  - Easy to update models
  - Works with existing databases
- Challenges:
  - Network round-trips
  - Requires orchestration logic
  - Embedding generation overhead

### Option 3: Hybrid (Recommended for Adoption)

- **Proxy logic**: Application layer (easy to update, no vendor lock-in)
- **Embedding storage**: Database extension (pgvector, etc.)
- **Model serving**: Local LLM (Ollama, llama.cpp) + lightweight ML inference
- **Fallback**: LLM API only when proxy quality insufficient

---

## Cost Model: Detailed Breakdown

### Example: Filtering 10M reviews for sentiment

**Setup**:
- Query: "Find all positive reviews"
- Table size: 10M rows
- LLM cost: $0.00005 per 1K tokens (estimate)
- Embedding cost: $0.00001 per 1M tokens
- Review avg. length: 200 tokens

**Cost breakdown**:

**Naive LLM approach**:
- 10M reviews × 200 tokens × $0.00005 per 1K tokens = $100

**Proxy approach**:
- Training:
  - Sample: 500 reviews
  - LLM labeling: 500 × 200 tokens × $0.00005 / 1K = $0.005
  - Embedding: 500 × 200 tokens × $0.00001 / 1M = $0.001
  - Subtotal: $0.006
- Inference:
  - 10M reviews × embedding cost: 10M × 200 tokens × $0.00001 / 1M = $0.02
  - Lightweight ML inference: free
  - Subtotal: $0.02
- **Total proxy cost**: $0.026
- **Savings**: $100 / $0.026 = **3846x cost reduction**

**Real-world considerations**:
- If you run this query multiple times, amortize training cost
- If embeddings pre-computed, further cost reduction
- If using local LLM for labeling (self-hosted), cost ~$0

---

## Operational Considerations

### For OLAP (BigQuery, Redshift)

**Operations**:
- Monitor proxy quality over time (accuracy on validation set)
- No retraining needed (data changes slowly in warehouses)
- Simple: Train once, run forever

**Costs**:
- Training: one-time, ~$0.01-0.1 per query
- Inference: amortized across millions of rows

### For HTAP (AlloyDB, TiDB)

**Operations**:
- Monitor proxy quality on production queries
- Retrain when accuracy drops (data drift)
- Test proxy on data slices (queries with WHERE clauses)
- Update models without downtime

**Costs**:
- Training: periodic, depends on data drift frequency
- Inference: must be <100ms per query

**Challenges**:
- Data drift: trained on Day 1 data, model degradation by Day 30
- Schema changes: embeddings may become invalid
- Model versioning: ensure consistency across replicas

### For OLTP (PostgreSQL, MySQL)

**Operations**:
- Embedding storage: pgvector extension
- Model serving: external service or UDF
- Coordinate: application logic orchestrates proxy vs. LLM selection

**Costs**:
- Embedding storage: ~8KB per row (typical)
- Model serving: external inference service

---

## Decision Framework: Should You Use Proxy Approximation?

Ask these questions in order:

1. **Can your semantic task be reformulated as classification?**
   - YES → proceed
   - NO → use LLM directly

2. **How many rows do you need to process?**
   - <1000 rows: LLM is fine (cheap, no need for proxy)
   - 1K-1M rows: Proxy starts to matter (10-100x savings)
   - >1M rows: Proxy essential (100x+ savings)

3. **What's your latency requirement?**
   - >1 second: LLM is fine
   - 100ms-1s: Proxy with online training (OLAP)
   - <100ms: Offline proxy (HTAP) or external ML model

4. **What's your current bottleneck?**
   - Cost: Proxy is right answer (728x savings documented)
   - Latency: Proxy is right answer (991x speedup documented)
   - Accuracy: Proxy may or may not help (depends on task)

5. **Is the semantic task well-defined?**
   - Clear classification boundary: Proxy works (95%+ accuracy)
   - Ambiguous boundary: Proxy struggles (<80% accuracy)
   - Complex reasoning: Avoid proxy, use LLM

**If YES to all above**: Proxy approximation is a good fit.
**If NO to any**: Use LLM directly or alternative approach.

---

## Summary

**Proxy approximation is effective when**:
- Your task can be reformulated as classification
- You process high volume (>1M rows)
- You care about cost or latency
- Your semantic task has clear boundaries

**Proxy approximation is NOT for**:
- Complex reasoning requiring multiple steps
- Ambiguous or nuanced semantic boundaries
- Creative/generative tasks
- Tasks with heavy class imbalance

**Expected outcomes**:
- Cost reduction: 700x+ (online), 800x+ (offline)
- Latency reduction: 5x (online), 990x+ (offline)
- Accuracy: 95%+ (simple classification), 80-90% (complex ranking)

---

## Grounding & Sources

1. **Paper**: https://arxiv.org/pdf/2603.15970
   - Definition 3.1: Formal proxy model definition
   - Section 4: Training methodology (online/offline, imbalanced labels)
   - Section 4.3-4.4: Evaluation and adaptive selection
   - Tables 1-2, 8-9: Performance benchmarks
   - Section 5: Extensive evaluation on semantic filtering and ranking

2. **Benchmarks referenced**:
   - BigQuery AI.IF on 10M rows (Table 1)
   - Spam email classification (Table 2)
   - TREC semantic ranking (Table 8)
   - Paper's prototype implementations on BigQuery and AlloyDB

3. **Related work**: Dai et al. (2024), Patel et al. (2024), Russo et al. (2025) — prior art on semantic query optimization
