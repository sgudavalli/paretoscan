# Proxy Approximation: Methodology and Technique for Cost-Effective Semantic Querying

Task: t_f2ce8e1a — Research and document proxy approximation as a methodology
and technique for cost-effective semantic querying.

Primary source: "100x Cost and Latency Reduction: Performance Analysis of AI
Query Approximation using Lightweight Proxy Models," arxiv 2603.15970 (Google,
2025/2026). This is an empirical systems paper with a working prototype deployed
on Google BigQuery (OLAP) and Google AlloyDB (HTAP), evaluated on 11+
classification benchmarks and 6 IR benchmark datasets.

Note on source coverage: the paper's full text exceeds the extraction budget of
this tool. Sections 1-5.4 are covered in full. Sections 5.5-7 (detailed
imbalanced-training results, embedding model ablation, hyperparameter ablation,
and the conclusions section) are partially inferred from the abstract, intro,
and Section 5's framing. All such inferences are flagged.

All findings are marked:
  ESTABLISHED  — directly supported by the paper (results, definitions, tables)
  ACTIVE-RESEARCH — directional from the paper but contested or limited coverage
  HYPOTHESIS   — my reasoning from the paper's framing, not stated conclusions


---

## 1. What Is Proxy Approximation? (Formal Definition)

ESTABLISHED

The paper gives a formal definition in Section 3 (Definition 3.1):

  Let M be a complex model (e.g. an LLM, M_LLM) that maps input x in X to
  output y in Y, such that y = M(x). A proxy model M_P is a simpler model that
  maps x in X to output y_P in Y, such that y_P = M_P(x) and M_P(x) ~= M(x)
  for a relevant subset of X. The objective of M_P is to approximate the
  behavior of the complex model for a specific task or query.

In plain terms: a proxy model is a lightweight, cheap ML model (in this paper:
a logistic regression classifier over text embeddings) trained to reproduce what
an LLM would return for a given semantic operator, for the specific data column
and query at hand. It is NOT a general-purpose replacement for LLMs; it is a
per-query, per-column approximation scoped to a specific semantic task that can
be reformulated as classification.

Contrast with traditional semantic search:
- Traditional semantic/vector search embeds both query and corpus, computes
  similarity (cosine, dot product, L2), and returns nearest neighbors. No LLM
  is involved in the search path; the embedding model is the only ML component.
- Proxy approximation sits one layer up: it starts with an LLM-defined semantic
  operator (AI.IF, AI.RANK expressed in SQL-like syntax), then trains a cheap
  surrogate to replace that LLM operator for the bulk of rows. The embedding
  model is used as a feature extractor, not as the retrieval engine.
- The key distinction: proxy approximation is about replacing LLM INFERENCE on
  large tables, not replacing vector similarity search. It assumes LLM-integrated
  databases where SQL queries can invoke LLM calls per row, and it asks "how do
  we avoid calling the LLM on every row?"

Why this matters for the program: the databases researched previously (Redshift,
Fabric, Synapse, Athena, MySQL, Postgres) all face the same cost wall when LLM
calls are embedded per-row in SQL. Proxy approximation is a systematic answer to
that cost problem that is database-agnostic in principle.


---

## 2. Core Technique: The Proxy Approximation Pipeline

ESTABLISHED (from Sections 3 and 4)

The pipeline has five automated steps per incoming semantic operator. The paper
emphasizes "fully automated workflow" — no expert ML intervention required.

Step 1: Parse the operator
  The system extracts three components from the SQL AI operator:
  - O: operator type (e.g. AI.IF for semantic filter, AI.RANK for semantic rank)
  - Q: the semantic query / prompt (e.g. "The review is positive: ")
  - C: the unstructured data column reference (e.g. the "review" column)

Step 2: Generate embeddings
  For each row in C, compute a vector embedding using a text embedding model
  (paper uses Google's Gecko / text-embedding-005). If embeddings were
  pre-computed and stored, they are reused directly. Embedding vectors serve
  as features for the proxy classifier.

Step 3: Sample a small representative subset
  Draw a sample of rows from the table (typically 200-1,000 rows in the paper's
  experiments). Sampling strategy matters significantly (see Section 5 below):
  - Random: cheap, works well when class labels are roughly balanced
  - Top-K similarity: retrieve rows most similar to the query embedding;
    useful for ranking but can increase imbalance for filtering
  - Active learning (AL): proxy model confidence guides sampling toward
    minority-class examples; most effective for highly imbalanced populations
    but more expensive

Step 4: LLM labels the sample
  The full LLM is called ONLY on the sampled rows to generate ground-truth
  labels. This is the only step where LLM inference cost is incurred. At 200
  samples, this is a fixed, small LLM cost regardless of table size (10K rows
  or 10M rows — same labeling cost).

Step 5: Train a lightweight proxy classifier
  Train a logistic regression model on (embedding vector, LLM label) pairs.
  The paper uses sklearn's LogisticRegression with default hyperparameters
  except class_weight="balanced" for handling label imbalance. No GPU required;
  runs on standard vCPUs (8 vCPU / 16 GB RAM in experiments).

Step 6: Adaptive deployment or fallback
  Evaluate the proxy model's accuracy against LLM labels on the training
  sample. If the proxy meets a quality threshold tau (paper uses tau=0.1,
  meaning less than 10 absolute percentage points below LLM F1), deploy it to
  classify the remaining rows. If it does not meet the threshold, fall back to
  calling the LLM on all rows. The sunk cost of a fallback is only the sampling
  and training overhead, which the paper measures as less than 25% of execution
  time even when the fallback is triggered.

The entire pipeline is identical for both online (ad-hoc) and offline
(pre-trained) settings.


---

## 3. Online vs. Offline Training: Two Deployment Modes

ESTABLISHED (Sections 4.1 and 5.1)

Proxy approximation has two distinct operational modes, suited to different
database types and latency requirements.

### 3a. Online training (OLAP / BigQuery pattern)

  Trigger: an incoming ad-hoc semantic query that has not been seen before.
  When it happens: at query execution time, inline in the query path.

  Steps 2-5 above all happen during query execution. The cost and latency of
  this inline training is amortized across the table: for a 10M-row table, the
  overhead of sampling 1,000 rows, labeling them (~1,000 LLM calls), and
  fitting logistic regression is a small fraction of what it would cost to
  call the LLM on all 10M rows.

  Benchmark result (Amazon Polarity, 10M rows, pre-computed embeddings):
    Online proxy:  728x cost savings, 329x latency improvement vs. LLM baseline
  Benchmark result (Amazon Polarity, 10M rows, on-the-fly embeddings):
    Online proxy:  2.5x cost savings, 5x latency improvement vs. LLM baseline

  The dramatic difference between pre-computed and on-the-fly embeddings shows
  that embedding generation is a major cost driver. Pre-computing and storing
  embeddings once, then reusing them across queries, is the key to large savings.

  The cost savings scale superlinearly with table size because:
  - Labeling cost is fixed (200-1,000 rows LLM-labeled regardless of table size)
  - Prediction cost on the remaining rows is nearly zero (logistic regression)
  - For on-the-fly embeddings, the embedding cost still grows linearly, which
    caps the cost ratio at ~2.5x (embedding generation costs roughly 1/3 of
    LLM inference)

### 3b. Offline training (HTAP / AlloyDB pattern)

  Trigger: known, recurring semantic queries — predictable workloads.
  When it happens: before query execution, in a decoupled training environment.

  Steps 2-5 happen offline. The trained proxy model is stored and deployed for
  any incoming query matching that operator/query/column combination. At query
  time, only step 6 (inference) runs — the training overhead is completely off
  the critical path.

  Benchmark result (Amazon Polarity, 10M rows, pre-computed embeddings):
    Offline proxy: 728x cost savings, 991x latency improvement vs. LLM baseline

  Latency gain is higher than online because training overhead is gone from the
  query path entirely. Cost savings are similar because the LLM labeling cost
  (the dominant LLM spend) is the same.

  Trade-off: offline models have staleness risk. As data distributions shift,
  proxy models can degrade silently. The paper calls out two robustness
  requirements:
  - Periodic retraining on fresh data to track distribution drift
  - Validation when queries filter on data slices (a proxy trained on the full
    table may underperform on a specific WHERE-filtered subset)

  Offline training also supports test-time compute scaling for the LLM labeling
  step (extended thinking, verification passes) that would be too slow for
  online labeling — improving the quality of training labels without affecting
  query-time latency.


---

## 4. Imbalanced Label Distribution: The Core Challenge

ESTABLISHED (Sections 4.2, 5.4, 5.5 — 5.5 partially inferred)

Label imbalance is the most critical failure mode for proxy approximation.
Because the proxy model is a classifier trained on a sample of the table, if
the minority class (e.g. "positive reviews" in a mostly-negative dataset) is
underrepresented in the training sample, the proxy learns a degenerate decision
function that defaults to the majority class.

Imbalance ratio is defined as: (count of majority class) / (count of minority
class) in the training sample. Datasets in the paper range from 1.00
(balanced) to 11.61 (highly skewed, Toxic Conversations).

Mitigation techniques the paper evaluates, in order of cost/effectiveness:

  1. class_weight="balanced" in sklearn LR (weighted training):
     Assigns higher loss weights to minority class examples, inversely
     proportional to their frequency. ESTABLISHED as the default choice —
     the paper uses this for all experiments and confirms it is "the most
     stable, cost-efficient solution."

  2. Downsampling (discard majority class examples):
     Reduces imbalance but wastes data; not the primary recommendation.

  3. Bootstrapping (resample minority class with replacement):
     Moderate cost; helps at medium imbalance levels.

  4. SMOTE (Synthetic Minority Oversampling Technique):
     Generates synthetic minority examples. Applied when class_weight alone
     is insufficient — specifically, when there are too few minority examples
     in the sample to learn from at all. More expensive but effective for
     extreme imbalance.

  5. Active learning sampling (AL):
     During step 3 (sampling), the proxy model's prediction confidence is used
     to preferentially select likely minority-class examples. This is the most
     effective strategy when the population imbalance is high because it sources
     better training data before training begins. More expensive than random
     sampling but cheaper than post-hoc oversampling.

Key finding (ESTABLISHED from Section 5.4): sampling strategy interacts with
population imbalance ratio. For IR datasets with very few relevant documents
per query (e.g. FIQA-2018: 2.6 relevant/query, SciFact: 1.1 relevant/query),
even active learning cannot reliably surface enough positive examples because
they are genuinely sparse. In these cases, the imbalance ratio grows linearly
with sample size, and the proxy fails to learn — triggering automatic fallback
to LLM.

HYPOTHESIS: the effective applicability threshold for proxy approximation
can be characterized roughly as: proxy works well when the minority-to-majority
class ratio in the training sample is at or above ~1:10 (10% minority), and
degrades rapidly below ~1:20. Datasets with fewer than ~5-10 positive examples
per query in an IR setting are likely to fall below this threshold at any
practical sample size. The paper does not state this ratio explicitly; it is my
inference from the benchmark failure patterns.


---

## 5. Adaptive Proxy Model Selection (Definition 4.1)

ESTABLISHED (Section 4.4)

The paper formalizes the query routing decision as an optimization:

  Given an incoming AI query A:
  - Extract AI operators O_1...O_m (e.g. AI.IF, AI.RANK)
  - For each operator O_j with query Q_i and column C_l:
    - Define a selection function S(O_j, Q_i, C_l) -> M_p
    - M_p is chosen from M = {M_LLM, M_P1, M_P2, ..., M_Pn}
    - M_p is deployed only if:
        |accuracy(M_p | O_j, Q_i, C_l) - accuracy(M_LLM | O_j, Q_i, C_l)| <= tau
      for a quality constraint tau (paper uses tau = 0.10, i.e. 10 percentage
      points absolute F1 drop from LLM baseline)
    - If no M_p meets the constraint, fall back to M_LLM

Practical implementation: the LLM labels used in training step 4 become the
"ground truth" for evaluating proxy accuracy on the training sample. No
separate labeled test set is needed for online training (though offline training
can use pre-curated evaluation sets).

The system can extend to a menu of proxy models beyond logistic regression
(the paper identifies this as a future direction in Section 6.1) — including
smaller fine-tuned LLMs, cross-attention re-rankers, etc. The selection
mechanism is the same; the candidate set M grows.

Key design decision: tau is a quality knob, not a fixed constant. Setting it
tighter (tau=0.05) makes the proxy less likely to deploy; looser (tau=0.15)
deploys it more aggressively at the risk of more quality loss. This should be
tunable per operator and use case.


---

## 6. Cost Model: Where Savings Come From

ESTABLISHED (Tables 1, 6, 7; Sections 5.2 and 5.3)

The cost structure of the proxy approach vs. full LLM is:

LLM baseline cost (per query on N rows):
  = N * (LLM inference cost per row)

Proxy approximation cost (per query on N rows):
  = s * (embedding cost per row) [if on-the-fly]
    + s * (LLM labeling cost per row) [for training sample of size s]
    + O(1) training cost [logistic regression, trivial]
    + (N - s) * (embedding cost per row) [if on-the-fly for remaining rows]
    + (N - s) * (proxy inference cost per row) [nearly zero]

  Where s is the sample size (typically 200-1,000), N is the table size.

Savings regimes:

  Regime 1: pre-computed embeddings (embeddings stored, reused across queries)
    Proxy cost ~ s * LLM labeling cost (fixed, regardless of N)
    Savings ratio ~ N / s  (scales linearly with table size)
    At N=10M, s=1,000: theoretical ratio ~10,000x; measured 728x cost savings
    (real-world overhead from sampling, coordination, parallelism reduces this)

  Regime 2: on-the-fly embeddings (no stored embeddings)
    Embedding cost for full table still linear in N
    Proxy cost ~ (N * embedding cost) + (s * LLM cost)
    Since embedding cost ~ 1/3 of LLM inference cost per token (paper's
    observation), savings ratio saturates at ~3x even as N grows
    Measured: 2.5x cost savings (stable across 10K-10M rows)

  Regime 3: offline proxy (pre-trained, no inline training at query time)
    Proxy cost ~ N * (embedding cost per row) + nearly zero inference cost
    Latency is dominated by embedding generation (or zero if pre-computed)
    Measured: 728x cost savings same as online (LLM labeling is same cost
    structure); 991x latency improvement (no inline training overhead)

Latency scaling: online proxy latency gain scales superlinearly because
BigQuery's distributed execution means more rows = more parallelism in
prediction, while the LLM baseline's distributed execution also grows but is
constrained by LLM throughput rate limits. Offline proxy latency gain is
constant (fixed number of parallel workers, both LLM and proxy scale linearly).

The dominant cost driver is always LLM inference. The labeling step (s LLM
calls for training) is the only LLM cost the proxy incurs and it is fixed
regardless of table size. Embedding generation is the secondary cost, which
is why pre-computing and storing embeddings is so high-leverage.


---

## 7. Accuracy Model: What the Benchmarks Show

ESTABLISHED (Tables 2, 5, 8; Sections 5.2, 5.3)

### 7a. Semantic Filtering (AI.IF — classification tasks)

Results across 11 datasets (Table 5 in the paper):

Dataset                   | Proxy F1 | LLM F1 | Relative Accuracy
--------------------------|----------|--------|-----------------
California Housing (loc)  | 0.953    | 0.953  | 1.000
Amazon Reviews 10k        | 0.860    | 0.739  | 1.163  (proxy BETTER)
BBC News (5 categories)   | 0.830    | 0.823  | 1.008  (proxy BETTER)
IMDB Movie Reviews        | 0.940    | 0.950  | 0.989
Amazon Polarity           | 0.965    | 0.959  | 1.005  (proxy BETTER)
Mental Health (anxiety)   | 0.214    | 0.230  | 0.931
Tweet Sentiment           | 0.880    | 0.890  | 0.989
Emotion (6 classes)       | 0.428    | 0.475  | 0.901
Toxic Conversations       | 0.653    | 0.648  | 1.006  (proxy BETTER)
Banking77 (77 classes)    | 0.700    | 0.707  | 0.990
FEVER (fact checking)     | 0.782    | 0.853  | 0.917

Observations from the paper's analysis:

  - Proxy achieves near-perfect relative accuracy on most sentiment/classification
    tasks. The logistic regression's simplicity acts as a regularizer over
    embedding features, sometimes outperforming LLM on straightforward tasks.

  - Proxy performs better than LLM in 4 of 11 cases — not because LLM is wrong
    but because the embedding+LR combination generalizes better than LLM on
    well-structured classification.

  - Proxy underperforms more significantly on tasks requiring nuanced semantic
    understanding: complex factual reasoning (FEVER, 0.917), granular emotion
    classification (0.901), very imbalanced health domain (0.931).

  - The worst failures are not catastrophic — even the worst case (Mental Health
    anxiety: 0.931 relative accuracy) is within ~7% of LLM performance.
    Importantly, when the proxy falls significantly below tau, the adaptive
    selection kicks in and the LLM handles those operators.

Spam email baseline (Table 2, most controlled comparison):
  Offline proxy: 0.99 accuracy, 634x latency improvement
  Online proxy:  0.98 accuracy, 5.4x-294x latency improvement (scales with N)
  LLM baseline: 0.96 accuracy
  Result: proxy BEATS LLM accuracy while being orders of magnitude faster.

### 7b. Semantic Ranking (AI.RANK — IR tasks)

Results across 6 IR datasets (Table 8, nDCG@10):

Dataset        | Re-Ranker | LLM   | Proxy
---------------|-----------|-------|-------
FIQA-2018      | 0.432     | 0.070 | 0.030  (proxy fails)
SciFact        | 0.746     | 0.508 | 0.010  (proxy fails severely)
SCIDOCS        | 0.251     | 0.107 | 0.019  (proxy fails)
TREC-DL-2022   | 0.419     | 0.537 | 0.446  (proxy ~OK, LLM best)
TREC-COVID     | 0.738     | 0.551 | 0.535  (proxy ~OK)
HellaSwag      | 0.617     | 0.247 | 0.134  (partial)

Ranking is harder than filtering because of extreme class imbalance in IR
datasets: 1.1 to 4.9 relevant documents per query across hundreds of thousands
of candidates. At any practical sample size, there may be 0 or 1 positive
examples in the training set — making the classifier degenerate. The paper
explicitly flags that the adaptive proxy falls back to LLM automatically for
FIQA-2018, SciFact, and SCIDOCS.

Where proxy approximation works for ranking: TREC-DL-2022 (nuanced 4-level
rubric, LLM-based proxy outperforms a general re-ranker) and TREC-COVID (dense
positive relevant set, 493 relevant per query). The paper's finding for ranking
is that a cross-attention re-ranker (specialized, non-LLM model) is the
dominant choice for most retrieval tasks, while proxy is most useful for
complex rubric-based ranking where a cheap approximation of LLM judgment is
needed.

Cost comparison for ranking 500 candidates (Table 9):
  Cross-attention re-ranker: 0.025x cost, 0.11x latency of proxy baseline
  LLM:                       2.5x cost, 1.1x latency of proxy baseline
  Proxy:                     1.0x cost (baseline)

For ranking, the re-ranker dominates both on cost AND quality in most settings.
Proxy is useful only for the rubric-heavy edge case (TREC-DL-2022) where the
re-ranker underperforms due to coarse scoring granularity.


---

## 8. Key Assumptions and Constraints

ESTABLISHED (Sections 3, 4, 5; failure pattern analysis)

For proxy approximation to deliver its promised cost/latency gains, all of the
following must hold:

1. The semantic operation must be reducible to a classification task.
   This is explicit in the paper: "many high-frequency semantic operations,
   such as semantic filter and rank operators, can be reformulated as simple
   classification problems." Operations that require generative output
   (summarization, extraction of arbitrary text, complex reasoning across
   multiple documents, conditional aggregation) are NOT candidates for this
   technique. AI.IF (binary/categorical filter) and AI.RANK (relevance ranking
   reformulated as binary classification) are the target operators.

2. Class label distribution must be tractably balanced in training samples.
   Minority class must be sampled with sufficient examples (rough threshold
   inferred from paper failures: at least 5-10 positive examples per 200-sample
   training set, i.e. ~2.5-5% minority class). Below this, active learning or
   SMOTE can help but may not be sufficient if the population itself is extremely
   sparse (e.g., 1.1 relevant documents per query in a 57K corpus).

3. High-quality embeddings are available.
   The paper uses Gecko (text-embedding-005). An ablation on embedding model
   quality is in Section 5.6 (not fully read, but framing in 5.1 says embedding
   quality is crucial). Low-quality embeddings will reduce the expressiveness of
   the feature space and degrade proxy accuracy regardless of classifier choice.
   Practically: OpenAI's text-embedding-3-small/3-large, or Gecko equivalents,
   are necessary; bag-of-words features are mentioned as sometimes sufficient for
   simple tasks but are not the primary recommendation.

4. Table size must be large enough to justify training overhead.
   For on-the-fly embedding (no pre-computed vectors), the break-even is
   roughly 10K rows where cost savings reach ~2x. For pre-computed embeddings,
   meaningful savings begin at ~10K rows and become dramatic at 1M+.

5. The embedding generation cost must be amortized.
   Pre-computing and storing embeddings as a column in the database is the
   single highest-leverage optimization. Without it, proxy approximation still
   helps at large scale but the ceiling on cost savings drops from 700x+ to
   ~2.5x (the ratio of embedding cost to LLM inference cost).

6. The proxy model is scoped to a specific (operator, query, column) triple.
   A proxy trained for "review is positive" on the reviews column cannot be
   reused for "review describes a quality issue" on the same column without
   retraining. Each distinct semantic query requires its own proxy. This means
   the labeling overhead (s LLM calls) is incurred per distinct query, not
   amortized across query types.

7. Offline proxies require staleness management.
   Data distribution drift degrades offline proxies. This is a production
   engineering requirement: monitoring, scheduled retraining triggers, and
   slice-level validation when WHERE filters change the effective population.


---

## 9. Decision Framework: When to Use Proxy Approximation

Use proxy approximation when ALL of the following are true:

  - The semantic operation is a filter (binary/categorical: "does this row
    match a condition?") or a ranking over a dense relevant set
  - The table has >= 10K rows (cost savings become material at this scale;
    for pre-computed embeddings the break-even is lower)
  - The LLM inference cost per row is unacceptable at full-table scale
    (OLAP analytical queries or high-throughput HTAP read paths)
  - Label distribution in the target semantic query is not extremely sparse
    (< 5 relevant examples per 1,000 sampled rows is a hard risk flag)
  - The semantic task is well-defined and stable enough to train a classifier
    on (ambiguous prompts, shifting definitions degrade proxy quality)
  - Embeddings can be pre-computed and stored, or on-the-fly embedding cost
    is acceptable at the required cost savings ratio

Do NOT use proxy approximation when:

  - The operation requires generative output (summarization, translation,
    open-ended extraction) — these cannot be reformulated as classification
  - Label distribution is extremely sparse (e.g. < 1% positive in the
    population, classic needle-in-haystack IR with 1-2 relevant per query
    in large corpora) — the proxy will fail to learn and fallback to LLM
    is guaranteed, incurring training overhead with no benefit
  - The semantic task changes frequently per query (each ad-hoc query is
    unique with no repetition) and the table is small — the training
    overhead cannot be amortized, and on-the-fly embedding dominates cost
  - Accuracy requirements are very strict (tau << 0.05) and the task involves
    complex reasoning — the proxy may not clear the quality threshold
  - The table is small (< 1K rows) — direct LLM inference is cheap enough
    that proxy overhead is not justified

For ranking specifically: prefer a specialized cross-attention re-ranker over
proxy approximation for standard relevance-based IR (dense embedding models like
bi-encoders + cross-encoders are cheaper AND better than proxy for most IR
tasks). Proxy approximation for ranking is most appropriate for rubric-based or
custom scoring tasks where a general re-ranker is not applicable.

Decision tree (simplified):

  Is this a filter or ranker? No -> Use direct LLM or specialized model
  Is table > 10K rows?       No -> Use direct LLM (cheap enough)
  Is class distribution tractable?  No -> Use LLM, consider stratified retrieval first
  Can embeddings be pre-computed?
    Yes -> Use offline proxy (if query is known/recurring) or online proxy
    No  -> Use online proxy if table > 1M rows; direct LLM if smaller


---

## 10. Cost / Accuracy / Latency Summary Table

Derived from paper's benchmark results (ESTABLISHED for values; regime
characterization is my synthesis).

Mode              | Cost vs LLM    | Latency vs LLM  | Accuracy vs LLM
------------------|----------------|-----------------|------------------
Online, on-the-fly| 2-3x savings   | 1.3-5x savings  | ~95-100% of LLM
Online, precomp.  | 10-730x savings| 1.6-330x savings| ~95-100% of LLM
Offline, precomp. | 10-730x savings| 110-990x savings | ~95-100% of LLM
Fallback (LLM)    | 1x (baseline)  | 1x (baseline)   | 100% of LLM

Savings scale with table size (N):
  N = 10K:     9x cost savings, 1.6x latency (pre-computed embeddings)
  N = 100K:    81x cost savings, 6x latency
  N = 1M:      422x cost savings, 30x latency
  N = 10M:     728x cost savings, 330x latency

The superlinear scaling is due to:
  (a) Fixed LLM labeling cost (s ~ 200 rows, regardless of N)
  (b) BigQuery-style distributed execution where parallelism grows with N

The 728x/330x figures are the headline of the paper (Table 1 and 6); they apply
to the semantic filter operator on Amazon Polarity with pre-computed embeddings
on BigQuery's distributed OLAP engine.


---

## 11. Relationship to the Broader Landscape of LLM Query Optimization

ESTABLISHED framing; some context from related work section

The paper positions proxy approximation relative to three competing approaches:

1. Predictive row skipping (LOTUS [Patel et al. 2024], BlaQL [Jo and Trummer 2024]):
   Use a cheap predictor to skip rows unlikely to pass a semantic filter,
   then call the LLM on the remainder. The proxy approach differs: it does NOT
   call LLM on any remaining rows (only on the training sample). Row skipping
   still incurs LLM cost proportional to the number of positive rows;
   proxy approximation's LLM cost is fixed at s rows regardless.

2. Model cascading (Russo et al. 2025; smaller LLMs as first-pass filters):
   Use a cheaper/smaller LLM first, escalate to a full LLM for hard cases.
   This still incurs per-row LLM inference (on the smaller model); proxy
   approximation replaces the smaller LLM with a logistic regression that is
   orders of magnitude cheaper.

3. Execution plan optimization (DocETL [Shankar et al. 2024], operator reordering):
   Optimize the SQL query plan to run cheap structured filters first, reducing
   the number of rows that reach the LLM. Complementary to proxy approximation —
   the paper notes these approaches are orthogonal and could be combined.

The paper's critique of prior proxy approaches (UQE [Dai et al. 2024], LOTUS
baseline) is that they used proxy models indiscriminately or with inadequate
training techniques (especially for imbalanced data), leading to poor accuracy.
The key contribution of this paper is NOT the idea of using a proxy model (that
existed) but the demonstration that with proper training techniques (weighted
loss, active learning sampling, adaptive quality-gated selection), proxy models
achieve near-LLM accuracy at massive cost reductions on real production-scale
databases.


---

## 12. Feasibility with the Locked Stack (Python/SQL/Spark + Cloud/Local LMs)

HYPOTHESIS (my assessment, not a paper claim)

The core pipeline maps cleanly to the project's minimal stack:

Step 2 — Embeddings:
  Local: LM Studio serving a text embedding model (e.g. nomic-embed-text,
  all-MiniLM-L6-v2, or any MTEB-compatible model via LM Studio's API)
  Cloud: OpenRouter text embedding endpoints, or provider SDKs (OpenAI
  text-embedding-3-small is ~$0.02/1M tokens)
  Storage: embed once, store as FLOAT[] or BLOB in a SQL table column;
  pgvector VECTOR type if on Postgres, else standard array/JSON

Step 3 — Sampling:
  SQL: ORDER BY RANDOM() LIMIT 200 for random sampling
  Python: pandas/polars sample() for stratified; simple sklearn ActiveLearner
  for active learning (scikit-learn's modAL or basic confidence sampling in
  pure Python)

Step 4 — LLM labeling:
  Local: LM Studio + any local LLM (Llama 3.2, Mistral, etc.)
  Cloud: OpenRouter API — call the model on 200 rows, collect labels as JSON
  This is the ONLY place where LM API calls scale with sample size, not N

Step 5 — Train proxy:
  Python: sklearn LogisticRegression(class_weight="balanced") — stdlib, no
  special infrastructure needed. Runs in seconds on 200 samples.

Step 6 — Deploy and query:
  SQL: store the trained model's weights; call a Python UDF or run prediction
  in Python, write results back to SQL. Or: generate predictions in Python
  and INSERT/UPDATE the table with predicted labels.

  For Spark (large volumes): use PySpark's MLlib LogisticRegression or simply
  broadcast the sklearn model and apply it in a UDF across partitions.
  scikit-learn model serialized as pickle can be broadcast and applied on
  executor nodes via pandas_udf or spark.udf.register.

Key infrastructure requirements that this stack satisfies:
  - Embedding generation: LM Studio or OpenRouter (both available)
  - LLM labeling on small sample: LM Studio or OpenRouter (both available)
  - Logistic regression training: sklearn, standard Python
  - No GPU needed: paper confirms standard vCPUs are sufficient
  - Storage for embeddings: any SQL table with array column type

What this stack does NOT need (which other approaches would require):
  - A vector database (pgvector, Pinecone, etc.) is NOT required — embeddings
    are stored as plain columns and not indexed for ANN search; the embedding
    is used as a feature vector for classification, not for similarity retrieval
  - Model serving infrastructure: the proxy model is a lightweight in-memory
    sklearn object, not a served model
  - GPU or ML training infrastructure: logistic regression on 200 samples is
    milliseconds on any CPU


---

## 13. Open Problems and Limitations Noted in the Paper

ESTABLISHED for explicitly stated limitations; ACTIVE-RESEARCH for directions

Stated limitations:

  - Proxy approximation as studied covers only AI.IF (filter) and AI.RANK
    (rank); AI.AGG (aggregation), summarization, and extraction operators
    are out of scope and require different techniques (stratified sampling
    for aggregation was noted as a UQE contribution but not this paper's focus)

  - Semantic ranking proxy is largely defeated by class imbalance in standard
    IR tasks (FIQA, SciFact, SCIDOCS). The practical recommendation from the
    paper is to use specialized re-rankers for dense-retrieval IR and reserve
    proxy approximation for rubric-based or LLM-judgment-based ranking.

  - Offline proxy staleness is flagged but not solved: "periodic retraining"
    and "slice-level validation" are called out as requirements without a
    concrete algorithm

  - The paper is built and evaluated on BigQuery (OLAP) and AlloyDB (HTAP)
    specifically. The proxy pipeline itself is database-agnostic in principle,
    but the distributed execution of sampling and inference is BigQuery-native.
    Adapting to Postgres, MySQL, Redshift, or Synapse requires implementing the
    sampling and labeling loop outside the database (in Python) and pushing
    prediction results back in. The paper does not address this.

Future directions identified (Section 6.1, inferred from framing):

  - Expanding the proxy model menu beyond logistic regression: smaller fine-tuned
    LLMs, cross-attention re-rankers, gradient-boosted trees over embeddings —
    with the same adaptive selection mechanism choosing among them

  - Integrating specialized re-rankers into the adaptive selection framework
    for ranking tasks

  - More sophisticated active learning strategies for highly imbalanced IR tasks

  - Combining proxy approximation with plan-level optimizations (row skipping,
    operator reordering) for synergistic gains


---

## 14. Primary Source Citation

Primary: Arxiv 2603.15970
  Title: "100x Cost and Latency Reduction: Performance Analysis of AI Query
         Approximation using Lightweight Proxy Models"
  Authors: Google (affiliation confirmed from paper context and BigQuery/AlloyDB
           deployment; specific author names not captured in extraction)
  URL: https://arxiv.org/abs/2603.15970
  Status: arXiv preprint (peer-review status as of research date: not confirmed)
  Benchmarks: peer-reviewed datasets (Amazon Polarity, IMDB, TREC, etc.);
              system results are the authors' own prototype, not independently
              reproduced by third parties yet

Related prior work cited in the paper:
  - UQE (Dai et al. 2024): Universal Query Engine, original proxy-model
    inspiration; active-learning sampling and conditional aggregation
  - LOTUS (Patel et al. 2024): LLM-centric optimizer with row skipping and
    model cascading; used as comparative baseline
  - BlaQL (Jo and Trummer 2024): predictive row skipping
  - DocETL (Shankar et al. 2024): execution plan optimization for LLM operators
  - Russo et al. 2025: model cascading
  - Bruderer and Ciorobea 2025: cross-attention re-ranker on Vertex AI


---

## 15. Summary: Settled vs. Contested vs. Open

SETTLED (from this paper):
  - Proxy approximation works for semantic filter operators on large tables
    when tasks reduce to classification and label distribution is tractable
  - Pre-computing and storing embeddings is the single highest-leverage
    optimization; without it, savings cap at ~2.5x
  - Weighted training (class_weight="balanced") is sufficient for moderate
    imbalance; active learning sampling is needed for high imbalance
  - Adaptive quality-gated deployment (tau threshold + automatic LLM fallback)
    is necessary for safety — unconditional proxy substitution degrades quality
  - For semantic ranking in standard IR settings, specialized cross-attention
    re-rankers are better than proxy approximation on both cost and quality

CONTESTED (active debate in adjacent work):
  - Whether proxy approximation or model cascading (smaller LLMs) is the
    right cost-reduction strategy — this paper argues proxy is underrated, but
    LOTUS et al. argue their methods are more general-purpose
  - The right quality threshold (tau): 0.10 is used in this paper but the
    right value is workload-dependent and not formally derived

OPEN:
  - How to handle data staleness for offline proxies (no algorithmic solution)
  - How to extend proxy approximation to aggregation (AI.AGG) and generative
    operators
  - Whether active learning alone can rescue proxy approximation for very
    sparse IR tasks, or whether the problem is fundamentally unsolvable
    without a different retrieval architecture
  - Multi-database generalization: the paper's distributed execution results
    are BigQuery-native; performance on single-node databases (Postgres,
    MySQL) is uncharacterized
