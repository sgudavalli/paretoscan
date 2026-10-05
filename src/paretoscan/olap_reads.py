"""OLAP read contract (paretoscan-olap-v1): same row_id set per seed across engines."""

from __future__ import annotations

from paretoscan.eval_sampling import eval_row_ids
from paretoscan.proxy_benchmark_datasets import WORKLOAD_SPEC_ID


def seeded_row_ids(*, row_count: int, sample_size: int, seed: int) -> list[int]:
    """Same draw as local ``evaluate_julia`` / ``selected_row_ids`` (sorted list)."""
    return eval_row_ids(row_count=row_count, sample_size=sample_size, seed=seed)


def slice_sample_positions(
    row_ids: list[int],
    *,
    first: int,
    last: int,
    one_based: bool = True,
) -> list[int]:
    """Pick a contiguous run from the seeded list (e.g. positions 1–10 of 100).

    This is **not** SQL ``ORDER BY`` or “row 1 in the table”; it is index into the
    list returned by :func:`seeded_row_ids`.
    """
    if one_based:
        if first < 1 or last < first:
            raise ValueError(f"need 1 <= first <= last, got first={first}, last={last}")
        return row_ids[first - 1 : last]
    if first < 0 or last < first:
        raise ValueError(f"need 0 <= first <= last, got first={first}, last={last}")
    return row_ids[first:last]


def select_columns_sql(
    table_ref: str,
    columns: tuple[str, ...],
    *,
    include_row_id: bool = False,
) -> str:
    """Full-table S0 read. For samples use seed + ``row_id IN`` (no ``ORDER BY``)."""
    parts = list(columns)
    if include_row_id:
        parts = ["row_id", *parts]
    col_list = ", ".join(parts)
    return f"SELECT {col_list} FROM {table_ref}"


def select_by_row_ids_sql(
    table_ref: str,
    columns: tuple[str, ...],
    *,
    engine: str = "bigquery",
) -> str:
    """Fetch exactly the seeded ``row_id`` values (order of result rows is engine-defined)."""
    col_list = ", ".join(("row_id", *columns))
    if engine == "bigquery":
        return f"SELECT {col_list} FROM {table_ref} WHERE row_id IN UNNEST(@row_ids)"
    if engine == "snowflake":
        return (
            f"SELECT {col_list} FROM {table_ref} "
            "WHERE row_id IN (SELECT value FROM TABLE(FLATTEN(input => :row_ids)))"
        )
    return f"SELECT {col_list} FROM {table_ref} WHERE row_id IN :row_ids"


def read_contract_metadata() -> dict[str, str]:
    return {
        "workload_spec": WORKLOAD_SPEC_ID,
        "sampling": "eval_row_ids(row_count, sample_size, seed) → sorted row_id list",
        "subset": "slice_sample_positions(ids, first=1, last=10) for positions within sample",
        "sql": "WHERE row_id IN (...); no ORDER BY required for apples-to-apples",
    }
