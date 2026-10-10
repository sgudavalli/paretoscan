"""S1 native SQL builders."""

import pytest

from paretoscan.benchmark_workloads import workload_for_slug
from paretoscan.olap_s1_sql import (
    CLASSIFIER_SNOWFLAKE_AI_CLASSIFY,
    normalize_s1_prediction,
    s1_classify_query_sql,
)
from paretoscan.olap_test_catalog import s1_backend_for_engine


def test_snowflake_s1_uses_ai_classify() -> None:
    workload = workload_for_slug("amazon_polarity")
    backend = s1_backend_for_engine("amazon_polarity", "snowflake")
    assert backend.classifier == CLASSIFIER_SNOWFLAKE_AI_CLASSIFY
    sql = s1_classify_query_sql(
        "snowflake",
        "paretoscan.proxy_benchmark.amazon_polarity",
        workload,
        [13112, 53736],
        classifier=backend.classifier,
    )
    assert "row_id IN (13112, 53736)" in sql
    assert "AI_CLASSIFY(content, ['good', 'bad'])" in sql
    assert ":labels[0]::STRING AS prediction" in sql


def test_bigquery_s1_uses_ai_classify() -> None:
    workload = workload_for_slug("amazon_polarity")
    backend = s1_backend_for_engine("amazon_polarity", "bigquery")
    assert backend.classifier == "bigquery_ai_classify"
    sql = s1_classify_query_sql(
        "bigquery",
        "proj.ds.amazon_polarity",
        workload,
        [1, 2],
        classifier=backend.classifier,
    )
    assert "AI.CLASSIFY(content, categories => ['good', 'bad'])" in sql
    assert "`proj.ds.amazon_polarity`" in sql


def test_bigquery_s1_optional_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIGQUERY_S1_AI_ENDPOINT", "gemini-2.5-flash")
    workload = workload_for_slug("amazon_polarity")
    backend = s1_backend_for_engine("amazon_polarity", "bigquery")
    sql = s1_classify_query_sql(
        "bigquery",
        "proj.ds.amazon_polarity",
        workload,
        [1],
        classifier=backend.classifier,
    )
    assert "endpoint => 'gemini-2.5-flash'" in sql


def test_normalize_s1_prediction_json_labels() -> None:
    assert normalize_s1_prediction('{"labels": ["good"]}') == "good"
    assert normalize_s1_prediction('["bad"]') == "bad"


def test_databricks_s1_uses_ai_classify_v21() -> None:
    workload = workload_for_slug("amazon_polarity")
    backend = s1_backend_for_engine("amazon_polarity", "databricks")
    sql = s1_classify_query_sql(
        "databricks",
        "paretoscan_benchmark.proxy_benchmark.amazon_polarity",
        workload,
        [5, 6],
        classifier=backend.classifier,
    )
    assert "ai_classify(content," in sql
    assert "MAP('version', '2.1'" in sql
    assert ":response[0].value::STRING AS prediction" in sql
    assert "Positive review" in sql


def test_clickhouse_cloud_s1_excluded() -> None:
    with pytest.raises(ValueError, match="ClickHouse Cloud"):
        s1_backend_for_engine("amazon_polarity", "clickhouse")


def test_clickhouse_local_s1_uses_ai_classify() -> None:
    workload = workload_for_slug("amazon_polarity")
    backend = s1_backend_for_engine("amazon_polarity", "clickhouse_local")
    assert backend.classifier == "clickhouse_ai_classify"
    sql = s1_classify_query_sql(
        "clickhouse_local",
        "proxy_benchmark.amazon_polarity",
        workload,
        [7, 8],
        classifier=backend.classifier,
    )
    assert "aiClassify(content, ['good', 'bad'])" in sql
    assert "allow_experimental_ai_functions = 1" in sql
