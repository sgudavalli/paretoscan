# OLAP benchmark scripts (`paretoscan-olap-v1`)

Warehouse **loads** and **IAM** live in **paretoscan-infra** (Terraform). This repo only **queries** existing `proxy_benchmark` tables.

| Script | Engines |
|--------|---------|
| `benchmark_bigquery.py` | BigQuery (`s0`, `pull-julia`) |
| `benchmark_warehouse.py <engine>` | `snowflake`, `redshift`, `databricks`, `clickhouse` (`s0` only) |
| `run_all_olap_smoke.sh` | Gate + S0 smoke on one dataset for all engines |

Deps: `uv sync --group olap` from repo root.

---

## Enable auth for benchmark tests

All secrets stay in **`paretoscan/.env`** (git-ignored). Copy from [`.env.example`](../../.env.example). Infra names: sibling repo **paretoscan-infra** `REFERENCE.md` (Snowflake `paretoscan.proxy_benchmark`; BigQuery dataset `proxy_benchmark`; Databricks `paretoscan_benchmark.proxy_benchmark`; etc.).

**Gate every engine before timed runs:**

```bash
uv run --group olap python scripts/olap/benchmark_bigquery.py --dataset amazon_polarity --setup-check
uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake --dataset amazon_polarity --setup-check
```

---

### BigQuery — your Google user (no JSON key)

1. **Login (Python uses Application Default Credentials):**
   ```bash
   gcloud auth application-default login
   gcloud config set project paretoscan-bq-experiment
   ```
   `gcloud auth login` alone is not enough for the benchmark client.

2. **`.env` (no `GOOGLE_APPLICATION_CREDENTIALS` on laptop):**
   ```bash
   BIGQUERY_PROJECT_ID=paretoscan-bq-experiment
   BIGQUERY_DATASET=proxy_benchmark
   ```

3. **Terraform / IAM:** your user needs `bigquery.jobUser` + read on dataset `proxy_benchmark`.

4. **CI / headless only:** service account JSON via `GOOGLE_APPLICATION_CREDENTIALS`.

---

### Snowflake — programmatic access token (recommended for drivers)

Snowsight in the browser is not enough: `benchmark_warehouse.py` uses the **Python connector**. **Browser SSO (`externalbrowser`)** often fails with SAML **390190** on org accounts; **PAT** is the supported path for local benchmarks.

1. **Account string (Snowsight → Account Details):**
   - Use **Account identifier** (e.g. `TVEKSOJ-VQ66197`).
   - **Do not** use `GM14104.AWS_US_EAST_2` / locator + `CURRENT_REGION()` — wrong host and TLS errors.

2. **Create a PAT:** Snowsight → your user → **Programmatic access tokens** → create (e.g. `paretoscan-benchmark`), copy secret once.

3. **Network policy (error 390432):** PAT auth requires a network policy on the user **or** token setting **Bypass requirement for network policy** (fine for home lab).  
   Alternatively (SECURITYADMIN), allow your public IP:
   ```sql
   CREATE OR REPLACE NETWORK POLICY paretoscan_benchmark_home
     ALLOWED_IP_LIST = ('YOUR.PUBLIC.IP');
   ALTER USER <your_user> SET NETWORK_POLICY = paretoscan_benchmark_home;
   ```
   (`curl -s https://ifconfig.me` for IP.)

4. **`.env`:**
   ```bash
   SNOWFLAKE_ACCOUNT_IDENTIFIER=TVEKSOJ-VQ66197
   SNOWFLAKE_USER=<Snowsight login name>
   SNOWFLAKE_WAREHOUSE=<warehouse name>
   SNOWFLAKE_DATABASE=paretoscan
   SNOWFLAKE_SCHEMA=proxy_benchmark
   SNOWFLAKE_PROGRAMMATIC_ACCESS_TOKEN=<pat secret>
   ```
   - Do **not** set `SNOWFLAKE_HOST` with PAT.
   - Do **not** set legacy `SNOWFLAKE_ACCOUNT=locator.region`.
   - Optional: `uv sync --group olap` installs `keyring` (fewer browser prompts if you use SSO later).

5. **Fallback — browser SSO:** only if `snowsql -a <identifier> -u <user> --authenticator externalbrowser` works:
   ```bash
   SNOWFLAKE_AUTHENTICATOR=externalbrowser
   # omit SNOWFLAKE_PROGRAMMATIC_ACCESS_TOKEN and SNOWFLAKE_HOST
   ```

---

### Databricks SQL — OAuth CLI

1. **Login:**
   ```bash
   databricks auth login --host "$(terraform -chdir=../paretoscan-infra/databricks/setup output -raw workspace_url)"
   ```

2. **`.env`:**
   ```bash
   DATABRICKS_HOST=https://<workspace host>
   DATABRICKS_HTTP_PATH=/sql/1.0/warehouses/<warehouse_id>
   DATABRICKS_CATALOG=paretoscan_benchmark
   DATABRICKS_SCHEMA=proxy_benchmark
   ```
   Warehouse id: `terraform -chdir=../paretoscan-infra/databricks/setup output -raw warehouse_id`.  
   Leave `DATABRICKS_TOKEN` unset when OAuth profile is present.

---

### Redshift Serverless — AWS SSO + DB password

1. **AWS:**
   ```bash
   export AWS_PROFILE=databricks-devops   # see paretoscan-infra/ACCESS.md
   aws sso login
   ```

2. **`.env`:**
   ```bash
   REDSHIFT_HOST=<terraform output redshift_workgroup_endpoint>
   REDSHIFT_PORT=5439
   REDSHIFT_DATABASE=dev
   REDSHIFT_SCHEMA=proxy_benchmark
   REDSHIFT_USER=<namespace admin from tfvars>
   REDSHIFT_PASSWORD=<from Secrets Manager / setup>
   ```

---

### ClickHouse Cloud — user + password

1. Console → service **paretoscan-clickhouse-experiment** → **Connect** (host, user).

2. **`.env`:**
   ```bash
   CLICKHOUSE_HOST=<https host without scheme>
   CLICKHOUSE_PORT=8443
   CLICKHOUSE_DATABASE=proxy_benchmark
   CLICKHOUSE_USER=...
   CLICKHOUSE_PASSWORD=...
   ```

---

## Snowflake troubleshooting (quick)

| Error | Fix |
|-------|-----|
| TLS / hostname `gm14104.*` | Use `SNOWFLAKE_ACCOUNT_IDENTIFIER`, not locator + `AWS_US_EAST_2` |
| **390190** SAML IdP | Use PAT; or fix SAML2 integration / try SSO email as `SNOWFLAKE_USER` |
| **390432** network policy | PAT bypass on token, or `NETWORK_POLICY` with your IP |
| `KeyError: 'n'` | Fixed in repo (Snowflake uppercase columns) — pull latest |

---

## Run benchmarks

**List table slugs:**

```bash
uv run --group olap python scripts/olap/benchmark_bigquery.py --list-datasets
uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake --list-datasets
```

**S0 smoke (10 rows, seed 42)** — same `row_id` sample as local `evaluate_julia`:

```bash
uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake \
  --dataset amazon_polarity --strategy s0 --samples 10 --seed 42

uv run --group olap python scripts/olap/benchmark_bigquery.py \
  --dataset amazon_polarity --strategy s0 --samples 10 --seed 42
```

**All engines** (after each passes `--setup-check`):

```bash
chmod +x scripts/olap/run_all_olap_smoke.sh
./scripts/olap/run_all_olap_smoke.sh amazon_polarity 10 42
```

Artifacts: `data/benchmark_runs/olap-<engine>/runs/<run_id>/`.

**S0** = `COUNT(*)` + `SELECT … WHERE row_id IN (...)` for the seeded sample (not `LIMIT 10` on arbitrary rows). **pull-julia** = BigQuery only.

More: [experiments/OLAP_PAPER_RUNBOOK.md](../../experiments/OLAP_PAPER_RUNBOOK.md), [experiments/OLAP_BENCHMARKS.md](../../experiments/OLAP_BENCHMARKS.md).
