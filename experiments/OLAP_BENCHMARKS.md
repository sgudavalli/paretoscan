# OLAP engine benchmarks (BigQuery, Databricks, Redshift, Snowflake, …)

ParetoScan compares **the same semantic-filter workload** across **execution strategies** (Julia, Jev, proxy, …) and eventually across **database engines**. Engine work is a separate axis from `julia-1` / `typesafe-ai` strategy folders.

**Industry paper checklist (human runs):** [OLAP_PAPER_RUNBOOK.md](./OLAP_PAPER_RUNBOOK.md) — apples-to-apples workload spec, managed-cloud data landing, phases, and analysis outputs.

## Infra is out of scope for this repo

**Warehouse provisioning, IAM, datasets, load jobs, Terraform, CI for cloud accounts, and “stand up BigQuery/Databricks/…” live in `paretoscan-infra`** (not this repo). This repo **consumes** ready-made resources only.

| Owned elsewhere (infra repo / runbooks) | Owned here (paretoscan) |
|----------------------------------------|-------------------------|
| GCP project, BQ dataset, tables, loads, service accounts | `scripts/olap/benchmark_bigquery_*.py` that **query** an existing table |
| Snowflake account, warehouse, stages, grants | Benchmark SQL + timing/metrics scripts |
| Databricks workspace, clusters, Unity Catalog | Same pattern |
| Redshift cluster, security groups, COPY from S3 | Same pattern |
| Networking, VPC, secrets rotation | **Names** of env vars in `.env.example` (values never committed) |

Benchmark scripts should document **assumptions**, not implement setup:

- `INFRA_PROJECT` / link to external doc (optional env `PARETOSCAN_INFRA_DOCS_URL` or a one-line pointer you maintain outside git)
- Required table id: e.g. `BIGQUERY_TABLE=project.dataset.reviews` (table must already exist)
- “If missing, run infra repo procedure X” — **do not** add Terraform or load pipelines here

**Cursor agents:** archetype **F** tasks are **benchmark clients only**. Refuse PRs that add IaC, account bootstrap, or bulk ETL unless the human explicitly overrides (default: out of scope).

## Status

| Engine | Script pattern | Live benchmark in repo |
|--------|----------------|-------------------------|
| SQLite + Python UDF | `amazon_polarity_sqlite.py`, `julia_reviews_sql.py` | Yes (local lab) |
| BigQuery | `scripts/olap/benchmark_bigquery.py` | Yes (`s0`, `pull-julia`; `uv sync --group olap`) |
| Snowflake, Redshift, Databricks, ClickHouse | `scripts/olap/benchmark_warehouse.py <engine>` | Yes (`s0`, `--setup-check`) |
| All engines smoke | `scripts/olap/run_all_olap_smoke.sh` | Gate + S0 on one dataset |

## Design rules (when adding an engine)

1. **Same workload** — prompts, labels, and row selection match `benchmark_workloads.py` + proxy parquet (or documented table schema). Do not invent a new task per engine.
2. **Same read contract** — `src/paretoscan/olap_reads.py`: same **`seed` → `row_id` list** as local eval; fetch with **`WHERE row_id IN (...)`**. Subsets are slices of that list (e.g. positions 1–10 of a 100-id sample), not SQL ordering.
3. **One script per engine (or engine family)** — `scripts/olap/benchmark_<engine>_<topic>.py` with module docstring: prerequisites, env vars, example command, where artifacts go.
4. **Artifacts** — prefer the same shape as local runs where possible: timing, row count, optional sample of predictions; long-term home may be `data/benchmark_runs/<engine>-<strategy>/` or `data/benchmark_runs/olap/<engine>/` (pick one when the first engine lands; document here).
5. **Credentials** — default **operator on laptop** (ADC, AWS SSO, Snowflake `externalbrowser`, Databricks `auth login`); non-secrets in `.env` from Terraform outputs. Service accounts / PATs only for CI. See [scripts/olap/README.md](../scripts/olap/README.md). Never commit keys or passwords.
6. **Agent smoke** — `LIMIT 10` rows, dry-run, or `--samples 10` equivalent; no full table scan unless the human prompt names a sample size and accepts cost.
7. **Cost** — record documented $ or query billing metadata in run notes when the vendor exposes it (paper requirement in `AGENTS.md`).

## Typical flow per engine

```
[infra repo]  parquet/S3 → warehouse table (NOT in paretoscan)
        ↓
[paretoscan]  scripts/olap/benchmark_<engine>_*.py
        → SQL with semantic predicate on EXISTING table
        → compare to labels on same row ids / sample (LIMIT 10 for agent smoke)
        → write run metadata (json) under data/benchmark_runs/ or engine-specific log
```

## Cursor agent tasks (archetype **F**)

See [CURSOR_TASK_TEMPLATE.md](./CURSOR_TASK_TEMPLATE.md) — **F. OLAP engine**. Agents should scaffold SQL + driver wiring and RUNBOOK steps; live warehouse runs stay **local** with your credentials unless you explicitly authorize cloud spend.

## Human vs agent

| Agent (PR) | You (research) |
|------------|----------------|
| Script, env var docs, smoke query on 10 rows or mocked client | Load 1000+ rows, run timed benchmark, capture bills |
| pytest with mocked connector | Real warehouse integration test |
