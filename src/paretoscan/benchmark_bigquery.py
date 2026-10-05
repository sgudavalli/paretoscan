"""BigQuery helpers for OLAP benchmark runs (existing tables only)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paretoscan.benchmark_workloads import BenchmarkWorkload, workload_for_slug
from paretoscan.olap_reads import select_by_row_ids_sql
from paretoscan.proxy_benchmark_datasets import (
    DATA_ROOT,
    load_repo_dotenv,
    olap_warehouse_table_slugs,
    parquet_path_for_olap_slug,
)


@dataclass(frozen=True, slots=True)
class BigQueryTableRef:
    project_id: str
    dataset_id: str
    table_id: str

    @property
    def fqn(self) -> str:
        return f"{self.project_id}.{self.dataset_id}.{self.table_id}"

    def backtick_fqn(self) -> str:
        return f"`{self.fqn}`"


def resolve_table_ref(dataset_slug: str) -> BigQueryTableRef:
    load_repo_dotenv()
    env_key = f"BIGQUERY_TABLE_{dataset_slug.upper()}".replace("-", "_")
    override = os.environ.get(env_key, "").strip()
    if override:
        parts = override.split(".")
        if len(parts) != 3:
            raise ValueError(
                f"BIGQUERY_TABLE_{dataset_slug} must be project.dataset.table, got {override!r}"
            )
        return BigQueryTableRef(parts[0], parts[1], parts[2])
    project = os.environ.get("BIGQUERY_PROJECT_ID", "").strip()
    dataset = os.environ.get("BIGQUERY_DATASET", "").strip()
    if not project or not dataset:
        raise ValueError(
            "Set BIGQUERY_PROJECT_ID and BIGQUERY_DATASET, or "
            f"BIGQUERY_TABLE_{dataset_slug.upper()}=project.dataset.table"
        )
    return BigQueryTableRef(project, dataset, dataset_slug)


_CLOUD_PLATFORM_SCOPE = ("https://www.googleapis.com/auth/cloud-platform",)


def impersonate_service_account_email() -> str | None:
    """Service account to impersonate when org policy blocks JSON keys."""
    load_repo_dotenv()
    for key in ("BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT", "GOOGLE_IMPERSONATE_SERVICE_ACCOUNT"):
        value = os.environ.get(key, "").strip()
        if value:
            return value
    return None


def create_bigquery_client(project_id: str) -> Any:
    """BigQuery client using ADC, optional SA impersonation, or GOOGLE_APPLICATION_CREDENTIALS."""
    from google.cloud import bigquery

    target_sa = impersonate_service_account_email()
    if not target_sa:
        return bigquery.Client(project=project_id)

    import google.auth
    from google.auth.impersonated_credentials import Credentials as ImpersonatedCredentials

    source_credentials, _ = google.auth.default(scopes=_CLOUD_PLATFORM_SCOPE)
    credentials = ImpersonatedCredentials(
        source_credentials=source_credentials,
        target_principal=target_sa,
        target_scopes=list(_CLOUD_PLATFORM_SCOPE),
    )
    return bigquery.Client(project=project_id, credentials=credentials)


def local_manifest_row_count(dataset_slug: str) -> int | None:
    manifest_path = DATA_ROOT / dataset_slug / "manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data.get("rows")
        if rows is not None:
            return int(rows)
    parquet_path = parquet_path_for_olap_slug(dataset_slug)
    if parquet_path.is_file():
        return pq.ParquetFile(parquet_path).metadata.num_rows
    return None


def read_columns_for_table_slug(dataset_slug: str) -> tuple[str, ...]:
    """Data columns (excluding ``row_id``) for S0 reads."""
    try:
        return workload_for_slug(dataset_slug).parquet_columns
    except ValueError:
        path = parquet_path_for_olap_slug(dataset_slug)
        if not path.is_file():
            raise ValueError(
                f"No workload or local parquet for table slug {dataset_slug!r}. "
                f"Expected {path} or a registered benchmark workload."
            ) from None
        names = list(pq.read_schema(path).names)
        if not names or names[0] != "row_id":
            raise ValueError(f"{path}: first column must be row_id") from None
        return tuple(c for c in names if c != "row_id")


def try_workload_for_table_slug(dataset_slug: str) -> BenchmarkWorkload | None:
    try:
        return workload_for_slug(dataset_slug)
    except ValueError:
        return None


def pull_julia_table_slugs() -> tuple[str, ...]:
    """Slugs with a registered workload and Julia-compatible class count."""
    supported: list[str] = []
    for slug in olap_warehouse_table_slugs():
        workload = try_workload_for_table_slug(slug)
        if workload is None:
            continue
        if workload.strategy_supports("julia-1") is None:
            supported.append(slug)
    return tuple(supported)


def check_bigquery_table(
    client: Any,
    dataset_slug: str,
    *,
    spot_row_ids: tuple[int, ...] = (0, 1, 42),
) -> list[str]:
    """Validate env resolution, row counts, row_id column, and optional spot ids."""
    errors: list[str] = []
    table = resolve_table_ref(dataset_slug)
    print(f"Table: {table.fqn}")

    count_sql = (
        f"SELECT COUNT(*) AS n, MIN(row_id) AS min_r, MAX(row_id) AS max_r "
        f"FROM {table.backtick_fqn()}"
    )
    try:
        row = list(client.query(count_sql).result())[0]
    except Exception as exc:
        return [f"Query failed: {exc}"]

    n = int(row["n"])
    min_r, max_r = row["min_r"], row["max_r"]
    print(f"  rows={n}  min(row_id)={min_r}  max(row_id)={max_r}")

    expected = local_manifest_row_count(dataset_slug)
    if expected is not None and n != expected:
        errors.append(f"row count {n} != local expected {expected}")

    if n > 0:
        if min_r != 0 or max_r != n - 1:
            errors.append(f"row_id range expected 0..{n - 1}, got {min_r}..{max_r}")

    if not table_has_row_id(client, table):
        errors.append("no non-null row_id (required for sampled reads)")

    if not spot_row_ids or n == 0:
        return errors

    try:
        columns = read_columns_for_table_slug(dataset_slug)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    from google.cloud import bigquery

    ids_sql = select_by_row_ids_sql(table.backtick_fqn(), columns, engine="bigquery")
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("row_ids", "INT64", list(spot_row_ids)),
        ]
    )
    try:
        bq_rows = {
            int(r["row_id"]): r for r in client.query(ids_sql, job_config=job_config).result()
        }
    except Exception as exc:
        errors.append(f"spot-id fetch failed: {exc}")
        return errors

    path = parquet_path_for_olap_slug(dataset_slug)
    for rid in spot_row_ids:
        if rid >= n:
            errors.append(f"spot row_id {rid} >= table rows {n}")
            continue
        if rid not in bq_rows:
            errors.append(f"BigQuery missing row_id={rid}")
            continue
        if not path.is_file():
            continue
        local = _local_row_by_id(path, rid, columns)
        for col in columns:
            bq_val = bq_rows[rid][col]
            loc_val = local[col]
            if bq_val != loc_val:
                errors.append(f"row_id={rid} column {col} mismatch (BQ vs local parquet)")
                break

    return errors


def _local_row_by_id(path: Path, row_id: int, columns: tuple[str, ...]) -> dict[str, Any]:
    need_cols = ["row_id", *columns]
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=need_cols):
        for i in range(batch.num_rows):
            if offset + i == row_id:
                row = batch.slice(i, 1).to_pylist()[0]
                return {c: row[c] for c in columns}
        offset += batch.num_rows
    raise KeyError(f"row_id {row_id} not in {path}")


def table_has_row_id(client: Any, table: BigQueryTableRef) -> bool:
    query = f"SELECT 1 FROM {table.backtick_fqn()} WHERE row_id IS NOT NULL LIMIT 1"
    try:
        list(client.query(query).result())
        return True
    except Exception:
        return False


def run_query_timed(
    client: Any, sql: str, *, job_config: Any = None
) -> tuple[Any, float, dict[str, Any]]:
    started = time.perf_counter()
    job = client.query(sql, job_config=job_config)
    result = job.result()
    elapsed = time.perf_counter() - started
    stats: dict[str, Any] = {
        "total_bytes_billed": getattr(job, "total_bytes_billed", None),
        "slot_millis": getattr(job, "slot_millis", None),
        "job_id": job.job_id,
    }
    return result, elapsed, stats


def fetch_rows_by_row_id(
    client: Any,
    table: BigQueryTableRef,
    workload: BenchmarkWorkload,
    row_ids: list[int],
) -> dict[int, dict[str, Any]]:
    if not row_ids:
        return {}
    sql = select_by_row_ids_sql(table.backtick_fqn(), workload.parquet_columns, engine="bigquery")
    from google.cloud import bigquery

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("row_ids", "INT64", row_ids),
        ]
    )
    result, _, _ = run_query_timed(client, sql, job_config=job_config)
    found: dict[int, dict[str, Any]] = {}
    for row in result:
        record = {key: row[key] for key in workload.parquet_columns}
        found[int(row["row_id"])] = record
    missing = set(row_ids) - found.keys()
    if missing:
        raise RuntimeError(
            f"BigQuery missing row_id values (first 5): {sorted(missing)[:5]}. "
            "Tables need a row_id column matching parquet 0-based order."
        )
    return found


def workload_for_dataset_slug(dataset_slug: str) -> BenchmarkWorkload:
    return workload_for_slug(dataset_slug)
