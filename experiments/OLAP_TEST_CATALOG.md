# OLAP test catalog (S0, S1, …)

**Source:** [`src/paretoscan/olap_test_catalog.json`](../src/paretoscan/olap_test_catalog.json) · **Ops:** [AGENTS.md](../AGENTS.md)

```bash
uv run --group olap python scripts/olap/benchmark_bigquery.py --list-tests
```

---

## Same rows as S0

Every test uses the **same** `row_id` list: `eval_row_ids(row_count, sample_size, seed)` (smoke: **10** rows, **seed 42**).  
S0 times a **plain read**; S1 times a **semantic** query on those ids—not `LIMIT 10` in random table order.

---

## S0 — read baseline

- `COUNT(*)` on the full table  
- `SELECT` data columns `WHERE row_id IN (...)`  
- No model  

---

## S1 — native semantic SQL (best engine path)

**Goal:** use what each OLAP product offers for **in-SQL text classification**, not a shared custom `sem_filter` UDF.

**What you measure:** wall clock for **one SQL statement** that classifies each sampled row (same question as local eval: *Is the customer review good or bad?* → `good` / `bad`).

| Engine | S1 classifier | SQL surface | Config (`.env`) |
|--------|---------------|-------------|-----------------|
| **BigQuery** | `bigquery_ai_classify` | [`AI.CLASSIFY`](https://cloud.google.com/bigquery/docs/reference/standard-sql/bigqueryml-syntax-ai-classify) | Optional `BIGQUERY_S1_AI_ENDPOINT=gemini-…` |
| **Snowflake** | `snowflake_ai_classify` | [`AI_CLASSIFY`](https://docs.snowflake.com/en/sql-reference/functions/ai_classify) | Cortex enabled; role `SNOWFLAKE.CORTEX_USER` |
| **Databricks** | `databricks_ai_classify` | [`ai_classify`](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) | SQL warehouse + AI functions in region |
| **Redshift** | `redshift_comprehend_sentiment` | Comprehend sentiment **Lambda UDF** → map to `good`/`bad` | `REDSHIFT_S1_COMPREHEND_FUNC=<sql function name>` |
| **ClickHouse Cloud** (`clickhouse`) | — | **S1 excluded** | **S0 only** |
| **ClickHouse local** (`clickhouse_local`) | `clickhouse_ai_classify` | [`aiClassify`](https://clickhouse.com/docs/reference/functions/regular-functions/ai-functions#aiclassify) | `CLICKHOUSE_LOCAL_*`; optional `CLICKHOUSE_S1_AI_CREDENTIALS`; `allow_experimental_ai_functions` |

SQL is generated in `src/paretoscan/olap_s1_sql.py` from `olap_test_catalog.json`. Full examples: [`OLAP_SEMANTIC_SQL.md`](./OLAP_SEMANTIC_SQL.md).

**Smoke (live warehouse + AI enabled):**

```bash
uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake \
  --dataset amazon_polarity --strategy s1 --samples 10 --seed 42 --overwrite
```

`metrics.json` includes `s1_classifier`, `semantic_query_seconds`, and `semantic_sql`.

---

## Per-dataset

| Dataset | Tests |
|---------|--------|
| `amazon_polarity` | S0, S1 (engines in catalog backends only) |
| All other warehouse slugs | S0 only (extend JSON when workload + native path exist) |

Julia / local `sem_filter` evals are **not** OLAP S1 (see `scripts/eval/` and paper **S4**).

To add S1 on another dataset: register in `benchmark_workloads.py`, add `datasets.<slug>` backends in JSON.
