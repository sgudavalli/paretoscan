# `paretoscan/.env` for OLAP (benchmark runner only)

**Configured `experiment` values** for `paretoscan/.env` (secrets git-ignored). Infra layout: [`paretoscan-infra/AGENTS.md`](../../../paretoscan-infra/AGENTS.md). Run steps: [`paretoscan/AGENTS.md`](../../AGENTS.md).

Copy [`.env.example`](../../.env.example). Secrets git-ignored. **`environment = experiment`** values below.

```bash
# BigQuery — ADC + impersonate runner SA
BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT=paretoscan-run-experiment@paretoscan-bq-experiment.iam.gserviceaccount.com
BIGQUERY_PROJECT_ID=paretoscan-bq-experiment
BIGQUERY_DATASET=proxy_benchmark

# Snowflake — user + PAT
SNOWFLAKE_ACCOUNT_IDENTIFIER=TVEKSOJ-VQ66197
SNOWFLAKE_USER=
SNOWFLAKE_WAREHOUSE=PARETOSCAN_EXPERIMENT_WAREHOUSE
SNOWFLAKE_DATABASE=paretoscan
SNOWFLAKE_SCHEMA=proxy_benchmark
SNOWFLAKE_PROGRAMMATIC_ACCESS_TOKEN=

# Databricks — OAuth (databricks auth login) or token
DATABRICKS_HOST=https://dbc-d2cb8263-3be7.cloud.databricks.com
DATABRICKS_HTTP_PATH=/sql/1.0/warehouses/8730160d48221e56
DATABRICKS_CATALOG=paretoscan_benchmark
DATABRICKS_SCHEMA=proxy_benchmark

# Redshift — admin password from Secrets Manager
REDSHIFT_IAM_AUTH=false
REDSHIFT_HOST=paretoscan-redshift-experiment.108703090165.us-east-2.redshift-serverless.amazonaws.com
REDSHIFT_PORT=5439
REDSHIFT_DATABASE=dev
REDSHIFT_SCHEMA=proxy_benchmark
REDSHIFT_USER=admin
REDSHIFT_PASSWORD=

# ClickHouse Cloud (benchmark: clickhouse — S0 only)
CLICKHOUSE_HOST=lcla78hl1f.us-west-2.aws.clickhouse.cloud
CLICKHOUSE_PORT=8443
CLICKHOUSE_DATABASE=proxy_benchmark
CLICKHOUSE_USER=default
CLICKHOUSE_PASSWORD=

# ClickHouse on Mac Studio / self-hosted (benchmark: clickhouse_local — S0 + S1)
# CLICKHOUSE_LOCAL_HOST=127.0.0.1
# CLICKHOUSE_LOCAL_PORT=8123
# CLICKHOUSE_LOCAL_SECURE=0
# CLICKHOUSE_LOCAL_DATABASE=proxy_benchmark
# CLICKHOUSE_LOCAL_USER=default
# CLICKHOUSE_LOCAL_PASSWORD=
```

`load_repo_dotenv()` does **not** override variables already set in your shell (e.g. `REDSHIFT_IAM_AUTH=true`).

Infra context: [paretoscan-infra/AGENTS.md](../../../paretoscan-infra/AGENTS.md).
