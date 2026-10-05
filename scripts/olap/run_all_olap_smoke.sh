#!/usr/bin/env bash
# Gate + S0 smoke (10 rows, seed 42) on amazon_polarity across all OLAP engines.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
DATASET="${1:-amazon_polarity}"
SAMPLES="${2:-10}"
SEED="${3:-42}"

run_bq() {
  uv run --group olap python scripts/olap/benchmark_bigquery.py \
    --dataset "$DATASET" --setup-check
  uv run --group olap python scripts/olap/benchmark_bigquery.py \
    --dataset "$DATASET" --strategy s0 --samples "$SAMPLES" --seed "$SEED"
}

run_wh() {
  local engine="$1"
  uv run --group olap python scripts/olap/benchmark_warehouse.py "$engine" \
    --dataset "$DATASET" --setup-check
  uv run --group olap python scripts/olap/benchmark_warehouse.py "$engine" \
    --dataset "$DATASET" --strategy s0 --samples "$SAMPLES" --seed "$SEED"
}

echo "=== BigQuery ==="
run_bq
for engine in snowflake redshift databricks clickhouse; do
  echo "=== ${engine} ==="
  run_wh "$engine"
done
echo "All OLAP smoke runs completed."
