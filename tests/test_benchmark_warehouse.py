import pytest

from paretoscan.benchmark_warehouse import (
    _is_snowflake_org_account_identifier,
    _normalize_row_keys,
    _normalize_snowflake_account,
    _redshift_iam_auth_enabled,
    _resolve_snowflake_account,
    resolve_warehouse_target,
)


def test_normalize_row_keys_lowercases() -> None:
    assert _normalize_row_keys({"N": 1, "MIN_R": 0}) == {"n": 1, "min_r": 0}


def test_normalize_snowflake_account_region() -> None:
    assert _normalize_snowflake_account("gm14104.aws_us_east_2") == "gm14104.us-east-2"
    assert _normalize_snowflake_account("gm14104.us-east-2") == "gm14104.us-east-2"


def test_org_account_identifier() -> None:
    assert _is_snowflake_org_account_identifier("TVEKSOJ-VQ66197") is True
    assert _is_snowflake_org_account_identifier("gm14104.us-east-2") is False


def test_resolve_snowflake_account_prefers_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT", "GM14104.AWS_US_EAST_2")
    monkeypatch.setenv("SNOWFLAKE_ACCOUNT_IDENTIFIER", "TVEKSOJ-VQ66197")
    assert _resolve_snowflake_account() == "TVEKSOJ-VQ66197"


def test_resolve_snowflake_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SNOWFLAKE_DATABASE", "paretoscan")
    monkeypatch.setenv("SNOWFLAKE_SCHEMA", "proxy_benchmark")
    ref = resolve_warehouse_target("snowflake", "amazon_polarity")
    assert ref.table_sql == "paretoscan.proxy_benchmark.amazon_polarity"


def test_redshift_iam_auth_opt_in_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDSHIFT_IAM_AUTH", raising=False)
    assert _redshift_iam_auth_enabled() is False
    monkeypatch.setenv("REDSHIFT_IAM_AUTH", "true")
    assert _redshift_iam_auth_enabled() is True


def test_resolve_databricks_target(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABRICKS_CATALOG", "paretoscan_benchmark")
    monkeypatch.setenv("DATABRICKS_SCHEMA", "proxy_benchmark")
    ref = resolve_warehouse_target("databricks", "banking77")
    assert ref.table_sql == "paretoscan_benchmark.proxy_benchmark.banking77"
