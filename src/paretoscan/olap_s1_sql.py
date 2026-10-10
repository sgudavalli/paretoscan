"""S1 SQL: each engine's best native in-SQL classification path (same row_ids as S0)."""

from __future__ import annotations

import json
import os
from typing import Any

from paretoscan.benchmark_olap_common import row_id_in_literals
from paretoscan.benchmark_workloads import BenchmarkWorkload
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

# Classifier ids must match ``olap_test_catalog.json`` → ``s1.backends.*.classifier``.
CLASSIFIER_SNOWFLAKE_AI_CLASSIFY = "snowflake_ai_classify"
CLASSIFIER_DATABRICKS_AI_CLASSIFY = "databricks_ai_classify"
CLASSIFIER_BIGQUERY_AI_CLASSIFY = "bigquery_ai_classify"
CLASSIFIER_CLICKHOUSE_AI_CLASSIFY = "clickhouse_ai_classify"
CLASSIFIER_REDSHIFT_COMPREHEND_SENTIMENT = "redshift_comprehend_sentiment"

_ENV_BIGQUERY_AI_ENDPOINT = "BIGQUERY_S1_AI_ENDPOINT"
_ENV_CLICKHOUSE_AI_CREDENTIALS = "CLICKHOUSE_S1_AI_CREDENTIALS"
_ENV_REDSHIFT_COMPREHEND = "REDSHIFT_S1_COMPREHEND_FUNC"


def resolve_redshift_comprehend_func() -> str:
    load_repo_dotenv()
    name = os.environ.get(_ENV_REDSHIFT_COMPREHEND, "").strip()
    if not name:
        raise ValueError(
            f"S1 on Redshift uses Comprehend via a SQL function. Set {_ENV_REDSHIFT_COMPREHEND} "
            f"to the deployed sentiment function name (Lambda UDF). "
            f"See experiments/OLAP_SEMANTIC_SQL.md."
        )
    return name


def _sql_string_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def state_text_expression(engine: str, workload: BenchmarkWorkload) -> str:
    if workload.slug == "amazon_polarity":
        if engine == "bigquery":
            return r"CONCAT(title, '\n', content)"
        if engine in ("snowflake", "redshift"):
            return "title || CHAR(10) || content"
        return "concat(title, '\\n', content)"
    if workload.slug == "banking77":
        return "text"
    raise ValueError(f"No S1 state_text SQL for workload {workload.slug!r}")


def _format_table_ref(engine: str, table_ref: str) -> str:
    if engine == "bigquery":
        return table_ref if table_ref.startswith("`") else f"`{table_ref}`"
    return table_ref


def _row_id_filter(row_ids: list[int]) -> str:
    return f"row_id IN ({row_id_in_literals(row_ids)})"


def _s1_classify_text_column(engine: str, workload: BenchmarkWorkload) -> str:
    """Snowflake / BigQuery / Databricks / ClickHouse local: ``content`` only."""
    if workload.slug == "amazon_polarity" and engine in (
        "snowflake",
        "bigquery",
        "databricks",
        "clickhouse_local",
    ):
        return "content"
    return state_text_expression(engine, workload)


def _category_literals_array(workload: BenchmarkWorkload) -> str:
    return ", ".join(_sql_string_literal(name) for name in workload.criteria)


def _bigquery_ai_classify_extra_args() -> str:
    load_repo_dotenv()
    endpoint = os.environ.get(_ENV_BIGQUERY_AI_ENDPOINT, "").strip()
    if not endpoint:
        return ""
    return f", endpoint => {_sql_string_literal(endpoint)}"


def _bigquery_ai_classify_prediction(workload: BenchmarkWorkload) -> str:
    text = _s1_classify_text_column("bigquery", workload)
    categories = _category_literals_array(workload)
    extra = _bigquery_ai_classify_extra_args()
    return f"AI.CLASSIFY({text}, categories => [{categories}]{extra})"


def _clickhouse_ai_classify_prediction(workload: BenchmarkWorkload) -> str:
    text = _s1_classify_text_column("clickhouse_local", workload)
    categories = _category_literals_array(workload)
    load_repo_dotenv()
    creds = os.environ.get(_ENV_CLICKHOUSE_AI_CREDENTIALS, "").strip()
    call = f"aiClassify({text}, [{categories}]"
    if creds:
        call += f", map('credentials', {_sql_string_literal(creds)})"
    call += ")"
    return call


def _snowflake_ai_classify_prediction(workload: BenchmarkWorkload) -> str:
    labels = _category_literals_array(workload)
    text = _s1_classify_text_column("snowflake", workload)
    return f"AI_CLASSIFY({text}, [{labels}]):labels[0]::STRING"


def _databricks_ai_classify_prediction(workload: BenchmarkWorkload) -> str:
    """Databricks ``ai_classify`` v2.1 — see language manual."""
    text = _s1_classify_text_column("databricks", workload)
    labels_json = json.dumps(workload.criteria, ensure_ascii=False)
    instr = _sql_string_literal(workload.instructions)
    return (
        f"ai_classify({text}, {_sql_string_literal(labels_json)}, "
        f"MAP('version', '2.1', 'instructions', {instr}))"
        f":response[0].value::STRING"
    )


def _redshift_comprehend_prediction(state: str) -> str:
    func = resolve_redshift_comprehend_func()
    return (
        f"CASE UPPER(TRIM({func}({state})))\n"
        f"  WHEN 'POSITIVE' THEN 'good'\n"
        f"  WHEN 'NEGATIVE' THEN 'bad'\n"
        f"  ELSE NULL\n"
        f"END"
    )


def s1_classify_query_sql(
    engine: str,
    table_ref: str,
    workload: BenchmarkWorkload,
    row_ids: list[int],
    *,
    classifier: str,
) -> str:
    """One in-warehouse statement classifying each ``row_id`` (same sample as S0)."""
    if not row_ids:
        raise ValueError("S1 requires a non-empty row_id sample")

    table = _format_table_ref(engine, table_ref)
    state = state_text_expression(engine, workload)
    where = _row_id_filter(row_ids)

    if classifier == CLASSIFIER_BIGQUERY_AI_CLASSIFY:
        if engine != "bigquery":
            raise ValueError(f"{classifier} is only valid for bigquery, got {engine!r}")
        pred = _bigquery_ai_classify_prediction(workload)
        return f"SELECT row_id, label, {pred} AS prediction FROM {table} WHERE {where}"

    if classifier == CLASSIFIER_SNOWFLAKE_AI_CLASSIFY:
        pred = _snowflake_ai_classify_prediction(workload)
        return f"SELECT row_id, label, {pred} AS prediction FROM {table} WHERE {where}"

    if classifier == CLASSIFIER_DATABRICKS_AI_CLASSIFY:
        pred = _databricks_ai_classify_prediction(workload)
        return f"SELECT row_id, label, {pred} AS prediction FROM {table} WHERE {where}"

    if classifier == CLASSIFIER_REDSHIFT_COMPREHEND_SENTIMENT:
        pred = _redshift_comprehend_prediction(state)
        return f"SELECT row_id, label, {pred} AS prediction FROM {table} WHERE {where}"

    if classifier == CLASSIFIER_CLICKHOUSE_AI_CLASSIFY:
        if engine != "clickhouse_local":
            raise ValueError(f"{classifier} is only valid for clickhouse_local, got {engine!r}")
        pred = _clickhouse_ai_classify_prediction(workload)
        return (
            f"SELECT row_id, label, {pred} AS prediction FROM {table} WHERE {where} "
            f"SETTINGS allow_experimental_ai_functions = 1"
        )

    raise ValueError(
        f"Unknown S1 classifier {classifier!r} for engine {engine!r}. "
        f"See src/paretoscan/olap_test_catalog.json."
    )


def normalize_s1_prediction(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if not raw:
            return None
        return normalize_s1_prediction(raw[0])
    text = str(raw).strip()
    if not text:
        return None
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed:
                return str(parsed[0]).strip()
        except json.JSONDecodeError:
            pass
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            labels = parsed.get("labels")
            if isinstance(labels, list) and labels:
                return str(labels[0]).strip()
            response = parsed.get("response")
            if isinstance(response, list) and response:
                first = response[0]
                if isinstance(first, dict) and "value" in first:
                    return str(first["value"]).strip()
                return str(first).strip()
        except json.JSONDecodeError:
            pass
    return text


def metrics_from_s1_rows(
    workload: BenchmarkWorkload,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    from paretoscan.benchmark_workloads import classification_metrics

    truth: list[int] = []
    predictions: list[int] = []
    for row in rows:
        label = int(row["label"])
        pred_raw = row.get("prediction")
        normalized = normalize_s1_prediction(pred_raw)
        if normalized is None:
            continue
        truth.append(label)
        predictions.append(workload.label_id_for_prediction(normalized))
    scored = classification_metrics(workload, truth, predictions)
    return scored
