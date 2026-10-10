"""S1 timing: native semantic SQL executed inside the warehouse."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from paretoscan.benchmark_workloads import BenchmarkWorkload
from paretoscan.olap_s1_sql import metrics_from_s1_rows, s1_classify_query_sql
from paretoscan.olap_test_catalog import s1_backend_for_engine

QueryFn = Callable[[str], list[dict[str, Any]]]

_S1_DESCRIPTIONS: dict[str, str] = {
    "snowflake_ai_classify": "Snowflake AI_CLASSIFY on review text (same row_ids as S0).",
    "databricks_ai_classify": "Databricks ai_classify on review text (same row_ids as S0).",
    "bigquery_ai_classify": "BigQuery AI.CLASSIFY on content (same row_ids as S0).",
    "redshift_comprehend_sentiment": (
        "Redshift Comprehend sentiment UDF mapped to good/bad (same row_ids as S0)."
    ),
    "clickhouse_ai_classify": (
        "ClickHouse aiClassify on content (self-hosted; same row_ids as S0)."
    ),
}


def run_s1_native(
    query: QueryFn,
    engine: str,
    dataset_slug: str,
    table_ref: str,
    workload: BenchmarkWorkload,
    selected: list[int],
) -> dict[str, Any]:
    backend = s1_backend_for_engine(dataset_slug, engine)
    sql = s1_classify_query_sql(
        engine,
        table_ref,
        workload,
        selected,
        classifier=backend.classifier,
    )
    started = time.perf_counter()
    rows = query(sql)
    elapsed = time.perf_counter() - started
    scored = metrics_from_s1_rows(workload, rows)
    description = _S1_DESCRIPTIONS.get(
        backend.classifier,
        f"In-warehouse S1 classifier {backend.classifier} on the same row_id sample as S0.",
    )
    return {
        "olap_strategy": "s1",
        "s1_backend": backend.key,
        "s1_classifier": backend.classifier,
        "s1_in_sql": backend.in_sql,
        "description": description,
        "semantic_query_seconds": elapsed,
        "semantic_sql": sql,
        "rows_returned": len(rows),
        "total_seconds": elapsed,
        **scored,
    }
