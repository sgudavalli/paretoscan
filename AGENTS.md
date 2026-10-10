# Agent context — paretoscan

Read this first. **How to code/test/PR:** [CODING_STANDARDS.md](./CODING_STANDARDS.md). **Why this repo exists (research):** below. **Runs and credentials:** [Operations](#operations) first.

---

## Operations

### This repo vs `paretoscan-infra`

| | **paretoscan-infra** | **paretoscan** (here) |
|--|----------------------|------------------------|
| **You do** | `terraform apply`, load 13 tables into clouds | Run benchmark scripts, write `data/benchmark_runs/` |
| **Start here** | [`paretoscan-infra/AGENTS.md`](../paretoscan-infra/AGENTS.md) | This file + `.env` |

### Before benchmark runs (do this every new machine / after infra changes)

1. **Confirm infra:** Tables loaded; `amazon_polarity` has 400k rows on each engine you use — [`paretoscan-infra/VERIFY_BENCHMARK_WRITES.md`](../paretoscan-infra/VERIFY_BENCHMARK_WRITES.md) or `--setup-check` below.

2. **Copy env:** `cp .env.example .env` and fill secrets (git-ignored). Non-secret hostnames match **`environment = experiment`** in [`.env.example`](./.env.example).

3. **Install OLAP deps:** `uv sync --group olap`

4. **One-time logins for benchmark runners** (not for Terraform):
   - **BigQuery:** `gcloud auth application-default login` + `gcloud auth application-default set-quota-project paretoscan-bq-experiment` (Google user must be in infra `benchmark_admin_emails`)
   - **Databricks:** `databricks auth login --host https://dbc-d2cb8263-3be7.cloud.databricks.com` **or** set `DATABRICKS_TOKEN` in `.env`
   - **Snowflake / Redshift / ClickHouse:** only `.env` (PAT, `REDSHIFT_PASSWORD`, `CLICKHOUSE_PASSWORD`)

5. **Gate each engine:**
   ```bash
   uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --setup-check
   uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake --dataset amazon_polarity --setup-check
   uv run --group olap python scripts/olap/benchmark_warehouse.py redshift --dataset amazon_polarity --setup-check
   uv run --group olap python scripts/olap/benchmark_warehouse.py databricks --dataset amazon_polarity --setup-check
   uv run --group olap python scripts/olap/benchmark_warehouse.py clickhouse --dataset amazon_polarity --setup-check
   ```

6. **Smoke (agents: 10 rows, seed 42):**
   ```bash
   ./scripts/olap/run_all_olap_smoke.sh amazon_polarity 10 42
   ```

**Configured OLAP clients:** five engines, workload **`paretoscan-olap-v1`**, gate **`--setup-check`** + S0 on **`amazon_polarity`** (400k rows, `row_id` 0..399999). `.env` per [AUTH_PROGRAMMATIC.md](./scripts/olap/AUTH_PROGRAMMATIC.md). Infra layout: [`paretoscan-infra/AGENTS.md`](../paretoscan-infra/AGENTS.md); deploy/load checklist: [`STATUS.md`](../paretoscan-infra/STATUS.md).

**Redshift:** use `REDSHIFT_IAM_AUTH=false` and `REDSHIFT_USER=admin` + password in `.env`. If your shell exports `REDSHIFT_IAM_AUTH=true`, run `unset REDSHIFT_IAM_AUTH` or prefix commands with `REDSHIFT_IAM_AUTH=false`.

**BigQuery:** queries run as SA `paretoscan-run-experiment@…` via `BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT` in `.env`.

### Benchmark runner identities (what `.env` uses)

| Engine | Run as |
|--------|--------|
| BigQuery | Runner SA (impersonation) + your ADC |
| Snowflake | Snowflake user + `SNOWFLAKE_PROGRAMMATIC_ACCESS_TOKEN` |
| Redshift | `admin` + `REDSHIFT_PASSWORD` |
| Databricks | OAuth profile or `DATABRICKS_TOKEN` |
| ClickHouse | `default` + `CLICKHOUSE_PASSWORD` |

Infra operators who run Terraform: [`paretoscan-infra/AGENTS.md`](../paretoscan-infra/AGENTS.md). Field-by-field `.env`: [scripts/olap/AUTH_PROGRAMMATIC.md](./scripts/olap/AUTH_PROGRAMMATIC.md).

### OLAP scripts

| Script | Engines |
|--------|---------|
| `scripts/olap/benchmark_bigquery.py` | BigQuery — `s0`, `s1` (semantic) |
| `scripts/olap/benchmark_warehouse.py <engine>` | `snowflake`, `redshift`, `databricks` — `s0`, `s1`; `clickhouse` — **S0** (Cloud); `clickhouse_local` — **S0 + S1** (self-hosted) |
| `scripts/olap/run_all_olap_smoke.sh` | All five |

Artifacts: `data/benchmark_runs/olap-<engine>/runs/<run_id>/` (`run.json`, `metrics.json`). Workload id: **`paretoscan-olap-v1`**.

**S0 vs S1:** [experiments/OLAP_TEST_CATALOG.md](./experiments/OLAP_TEST_CATALOG.md). OLAP design (PRs): [experiments/OLAP_BENCHMARKS.md](./experiments/OLAP_BENCHMARKS.md).

| Engine | Common issue | Fix |
|--------|----------------|-----|
| Snowflake | 390190 / network | PAT + account id |
| Redshift | SSO errors | `REDSHIFT_IAM_AUTH=false`; `unset REDSHIFT_IAM_AUTH` |
| BigQuery | quota / serviceusage | ADC + `benchmark_admin_emails`; `set-quota-project` |
| Databricks | bad host | `terraform output` in `paretoscan-infra/databricks/setup` |
| ClickHouse | auth | Reset password in ClickHouse Cloud |

**Out of scope here:** Terraform, warehouse create, bulk load — **`paretoscan-infra` only.**

---

## What this repo is for (research)

**ParetoScan** studies **semantic queries in databases**: natural-language predicates in SQL. The question is **accuracy/recall vs cost, latency, and complexity** on the **same workload** across engines and strategies—not a model leaderboard.

**Primary activity:** controlled experiments → `data/benchmark_runs/`. Paper prose: **`abstract/`** (not executable). Datasets and runs: **`data/`**. Code: **`src/`** + **`scripts/`**. Local eval runbook: [experiments/RUNBOOK.md](./experiments/RUNBOOK.md).

**Sibling repos:** **`paretoscan-infra`** (Terraform + loads), **`paretoscan-train`** / **`paretoscan-training`** (model training), **`paretoscan`** (benchmarks + `benchmark_runs/`).

## Target systems

BigQuery, Snowflake, Redshift, Databricks, ClickHouse (OLAP S0 baseline); SQLite + Julia for local lab. Semantic strategies (UDF, proxy, vendor AI) are research axes on top — see strategy taxonomy in codebase.

## Metrics

Latency (p50/p95), cost where available, F1 vs labels; fixed workload across strategies — [experiments/OLAP_BENCHMARKS.md](./experiments/OLAP_BENCHMARKS.md).

## What exists in the repo

| Area | Location |
|------|----------|
| OLAP warehouse benchmarks | `scripts/olap/`, `src/paretoscan/benchmark_*.py` |
| Julia / TypeSafe / CLM eval | `scripts/eval/` |
| Datasets | `data/proxy_benchmark/` |
| Run registry | `data/benchmark_runs/`, `scripts/catalog/list_experiment_runs.py` |
| Strategies registry | `src/paretoscan/strategy_registry.py` |

**Still evolving:** semantic UDF rows in cloud engines, dollar accounting from vendor bills, proxy/cascade as first-class OLAP strategies.

## Publication

`abstract/` — align claims with completed runs in `catalog.json`.

## Agent reminders

- Tasks: [experiments/CURSOR_TASK_TEMPLATE.md](./experiments/CURSOR_TASK_TEMPLATE.md) (archetype **F** = OLAP clients only, no Terraform).
- **Smoke:** at most **10 rows** (`src/paretoscan/smoke_defaults.py`); `--samples 10 --seed 42`.
- Gate: `uv run ruff check .`, `uv run pytest -q`; OLAP changes: `uv sync --group olap`.
- No secrets in git; no commits unless the user asks.
