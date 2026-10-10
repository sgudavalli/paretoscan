# OLAP semantic SQL — Amazon Polarity (good / bad)

Review-oriented SQL for each warehouse in the ParetoScan matrix. **Same logical task everywhere:** given `title` and `content`, decide whether the review is **good** or **bad**.

**S1** in [`OLAP_TEST_CATALOG.md`](./OLAP_TEST_CATALOG.md) is each engine’s **native** classification SQL (not a shared `sem_filter` UDF). Benchmarks generate it via `src/paretoscan/olap_s1_sql.py`.

---

## Workload (fixed across engines)

| Field | Value |
|-------|--------|
| Table | `amazon_polarity` in schema/database `proxy_benchmark` (see [`.env.example`](../.env.example) / [AUTH_PROGRAMMATIC.md](../scripts/olap/AUTH_PROGRAMMATIC.md)) |
| Columns used | `row_id`, `label` (ground truth 0/1), `title`, `content` |
| **Instructions** | `Is the customer review good or bad?` |
| **Criteria** (JSON) | `{"good": "Positive review", "bad": "Negative review"}` |
| **Review text in SQL** | `title` + newline + `content` (engine-specific concat below) |
| **Smoke sample** | Same `row_id`s as S0: `eval_row_ids(row_count, sample_size, seed)` — agents use **10** rows, **seed 42** |

**Label mapping for metrics:** model must emit the strings `good` or `bad` (same as local `sem_filter` / `evaluate_julia.py`).

---

## S0 — non-semantic read (context)

```sql
-- Example ids from seed 42, sample 3 (truncate or extend for your run)
SELECT row_id, label, title, content
FROM <table>
WHERE row_id IN (1639, 7296, 41905);
```

---

## S1 per engine (what benchmarks run)

| Engine | Function | Classifier id |
|--------|----------|----------------|
| BigQuery | `AI.CLASSIFY` | `bigquery_ai_classify` |
| Snowflake | `AI_CLASSIFY` | `snowflake_ai_classify` |
| Databricks | `ai_classify` | `databricks_ai_classify` |
| Redshift | Comprehend sentiment UDF | `redshift_comprehend_sentiment` |
| ClickHouse Cloud | — | S0 only |
| ClickHouse local (`clickhouse_local`) | `aiClassify` | `clickhouse_ai_classify` |

Local Julia **`sem_filter`** is paper **S4** / `scripts/eval/`, not OLAP S1.

---

## BigQuery

**Table (example):** `` `paretoscan-bq-experiment.proxy_benchmark.amazon_polarity` ``  
**S1 input column:** `content` (same idea as Snowflake)

### S1 — [`AI.CLASSIFY`](https://cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-classify) (benchmark)

Managed AI function (like Snowflake `AI_CLASSIFY`). Returns a **STRING** label in single-label mode. BigQuery picks a Gemini endpoint by default; override with `BIGQUERY_S1_AI_ENDPOINT` if needed. See [semantic analysis](https://cloud.google.com/bigquery/docs/semantic-analysis).

```sql
SELECT
  row_id,
  label,
  AI.CLASSIFY(content, categories => ['good', 'bad']) AS prediction
FROM `paretoscan-bq-experiment.proxy_benchmark.amazon_polarity`
WHERE row_id IN (1639, 7296, 41905);
```

**Side-by-side with Snowflake:**

| | Snowflake | BigQuery |
|---|-----------|----------|
| Function | `AI_CLASSIFY` | `AI.CLASSIFY` |
| Categories | `['good', 'bad']` | `categories => ['good', 'bad']` |
| Result | `:labels[0]::STRING` | `AS prediction` (STRING) |

**Heavier alternative:** `ML.GENERATE_TEXT` + your own remote model when you need full prompt control ([generative AI overview](https://cloud.google.com/bigquery/docs/generative-ai-overview)).

---

## Snowflake

**Table (example):** `paretoscan.proxy_benchmark.amazon_polarity`  
**S1 input column:** `content` (review body; not `title`)

### S1 — [`AI_CLASSIFY`](https://docs.snowflake.com/en/sql-reference/functions/ai_classify) (benchmark)

Role needs **`SNOWFLAKE.CORTEX_USER`**. Benchmarks use the same **`row_id`** sample as S0 (not arbitrary `LIMIT`).

```sql
SELECT
  row_id,
  label,
  AI_CLASSIFY(content, ['good', 'bad']):labels[0]::STRING AS prediction
FROM paretoscan.proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

**Ad-hoc preview (10 rows, not comparable to S0 timing):**

```sql
SELECT
  row_id,
  label,
  AI_CLASSIFY(content, ['good', 'bad']):labels[0]::STRING AS prediction
FROM paretoscan.proxy_benchmark.amazon_polarity
LIMIT 10;
```

**Filter rows classified as good:**

```sql
SELECT row_id, content
FROM paretoscan.proxy_benchmark.amazon_polarity
WHERE AI_CLASSIFY(content, ['good', 'bad']):labels[0]::STRING = 'good';
```

**Notes:** Category names are **case-sensitive** (`good` / `bad`). Optional third argument adds `task_description` and label descriptions if you need higher accuracy later.

---

## Databricks SQL

**Table (example):** `paretoscan_benchmark.proxy_benchmark.amazon_polarity`  
**S1 input column:** `content` (same as Snowflake / BigQuery)

### S1 — [`ai_classify`](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) v2.1 (benchmark)

Requires **SQL warehouse** (not SQL Classic), runtime **15.4+** (18.2+ recommended). Pin **v2.1** and read the label from `response[0].value`.

**Minimal (label names only):**

```sql
SELECT
  row_id,
  label,
  ai_classify(content, '["good", "bad"]', MAP('version', '2.1')):response[0].value::STRING AS prediction
FROM paretoscan_benchmark.proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

**Benchmark-generated (descriptions + instructions, matches `benchmark_workloads.py`):**

```sql
SELECT
  row_id,
  label,
  ai_classify(
    content,
    '{"good": "Positive review", "bad": "Negative review"}',
    MAP('version', '2.1', 'instructions', 'Is the customer review good or bad?')
  ):response[0].value::STRING AS prediction
FROM paretoscan_benchmark.proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

---

## Amazon Redshift

**Table (example):** `proxy_benchmark.amazon_polarity`  
**Text expression:** `title || CHAR(10) || content`

### S1 — Amazon Comprehend via Lambda UDF (benchmark)

Set `REDSHIFT_S1_COMPREHEND_FUNC` to your deployed sentiment function. Maps Comprehend **POSITIVE** / **NEGATIVE** to `good` / `bad`.

```sql
SELECT
  row_id,
  label,
  CASE UPPER(TRIM(comprehend_detect_sentiment(title || CHAR(10) || content)))
    WHEN 'POSITIVE' THEN 'good'
    WHEN 'NEGATIVE' THEN 'bad'
    ELSE NULL
  END AS prediction
FROM proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

### Optional — Redshift ML JumpStart LLM (not catalog S1)

[LLM sentiment in Redshift ML](https://aws.amazon.com/blogs/big-data/large-language-models-for-sentiment-analysis-with-amazon-redshift-ml-preview/): `CREATE MODEL` → SQL function taking JSON (`SUPER`), prompt embedded in SQL. Heavier setup; output parsing required.

```sql
-- After CREATE MODEL ... FUNCTION review_llm(super) RETURNS super ...
SELECT
  row_id,
  label,
  review_llm(
    json_parse(
      '{"inputs":"Is the customer review good or bad? Reply with only good or bad.\n\n'
      || replace(title || CHAR(10) || content, '"', '\\"')
      || '","parameters":{"max_new_tokens":8}}'
    )
  ) AS llm_response_super
FROM proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

---

## ClickHouse Cloud (`clickhouse`)

**S0 only.** Do not run `--strategy s1` on `benchmark_warehouse.py clickhouse`.

---

## ClickHouse local (`clickhouse_local`) — e.g. Mac Studio

Self-hosted ClickHouse with [AI functions](https://clickhouse.com/docs/reference/functions/regular-functions/ai-functions). Configure `CLICKHOUSE_LOCAL_HOST`, `CLICKHOUSE_LOCAL_USER`, `CLICKHOUSE_LOCAL_PASSWORD` in `.env` (port **8123**, `CLICKHOUSE_LOCAL_SECURE=0` for plain HTTP).

**S1** (after named collection + `allow_experimental_ai_functions` on the server):

```sql
SELECT
  row_id,
  label,
  aiClassify(content, ['good', 'bad']) AS prediction
FROM proxy_benchmark.amazon_polarity
WHERE row_id IN (1639, 7296, 41905)
SETTINGS allow_experimental_ai_functions = 1;
```

```bash
uv run --group olap python scripts/olap/benchmark_warehouse.py clickhouse_local \
  --dataset amazon_polarity --setup-check
```

---

## Local lab (SQLite + Python) — not OLAP S1

Julia / local reference (**S4** in the paper runbook), same SQL shape as warehouses will use:

```sql
SELECT row_id, label,
       sem_filter(
         title || char(10) || content,
         'Is the customer review good or bad?',
         '{"good": "Positive review", "bad": "Negative review"}'
       ) AS prediction
FROM amazon_polarity
WHERE row_id IN (1639, 7296, 41905);
```

Register `sem_filter` on the connection (`scripts/demos/julia_reviews_sql.py`, `README.md`).

---

## Checklist for your review

1. **Table names** — Do qualified names match your infra `.env` (project, catalog, database)?
2. **S1** — Are Cortex / BQ ML / Databricks AI / Redshift Comprehend enabled in your accounts?
3. **Labels** — Does each path return **`good`** / **`bad`** (or map cleanly) for F1 vs ground truth?
4. **Cost** — Native AI functions bill per row × tokens; document in run notes.
5. **Fairness** — Keep `WHERE row_id IN (...)` identical between S0 and S1 on the same run.

---

## References

- Catalog & timing: [`OLAP_TEST_CATALOG.md`](./OLAP_TEST_CATALOG.md), [`OLAP_BENCHMARKS.md`](./OLAP_BENCHMARKS.md)
- SQL generator: `src/paretoscan/olap_s1_sql.py`
- Prompts / criteria source: `src/paretoscan/benchmark_workloads.py` (`AMAZON_POLARITY_*`)
- Paper strategy matrix (S0–S4): [`OLAP_PAPER_RUNBOOK.md`](./OLAP_PAPER_RUNBOOK.md)
