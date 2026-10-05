"""Shared OLAP warehouse checks (paretoscan-olap-v1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paretoscan.benchmark_bigquery import local_manifest_row_count as expected_row_count
from paretoscan.benchmark_bigquery import read_columns_for_table_slug
from paretoscan.proxy_benchmark_datasets import parquet_path_for_olap_slug


def local_row_by_id(path: Path, row_id: int, columns: tuple[str, ...]) -> dict[str, Any]:
    need_cols = ["row_id", *columns]
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=need_cols):
        for i in range(batch.num_rows):
            if offset + i == row_id:
                row = batch.slice(i, 1).to_pylist()[0]
                return {c: row[c] for c in columns}
        offset += batch.num_rows
    raise KeyError(f"row_id {row_id} not in {path}")


def row_id_in_literals(row_ids: list[int]) -> str:
    if not row_ids:
        raise ValueError("row_ids must be non-empty")
    if not all(isinstance(i, int) and i >= 0 for i in row_ids):
        raise ValueError("row_ids must be non-negative integers")
    return ", ".join(str(i) for i in row_ids)


def select_by_row_ids_sql_literals(
    table_ref: str,
    columns: tuple[str, ...],
    row_ids: list[int],
) -> str:
    col_list = ", ".join(("row_id", *columns))
    return f"SELECT {col_list} FROM {table_ref} WHERE row_id IN ({row_id_in_literals(row_ids)})"


def compare_spot_rows_to_parquet(
    engine_label: str,
    dataset_slug: str,
    remote_rows: dict[int, dict[str, Any]],
    *,
    spot_row_ids: tuple[int, ...],
    table_rows: int,
) -> list[str]:
    errors: list[str] = []
    try:
        columns = read_columns_for_table_slug(dataset_slug)
    except ValueError as exc:
        return [str(exc)]

    path = parquet_path_for_olap_slug(dataset_slug)
    for rid in spot_row_ids:
        if rid >= table_rows:
            errors.append(f"spot row_id {rid} >= table rows {table_rows}")
            continue
        if rid not in remote_rows:
            errors.append(f"{engine_label} missing row_id={rid}")
            continue
        if not path.is_file():
            continue
        local = local_row_by_id(path, rid, columns)
        for col in columns:
            if remote_rows[rid][col] != local[col]:
                errors.append(
                    f"row_id={rid} column {col} mismatch ({engine_label} vs local parquet)"
                )
                break
    return errors


def validate_count_row_id_range(
    dataset_slug: str,
    n: int,
    min_r: int | None,
    max_r: int | None,
) -> list[str]:
    errors: list[str] = []
    expected = expected_row_count(dataset_slug)
    if expected is not None and n != expected:
        errors.append(f"row count {n} != local expected {expected}")
    if n > 0 and (min_r != 0 or max_r != n - 1):
        errors.append(f"row_id range expected 0..{n - 1}, got {min_r}..{max_r}")
    return errors


def row_fingerprint(record: dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
