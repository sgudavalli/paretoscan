"""SQL warehouse connectors for OLAP benchmarks (Snowflake, Redshift, Databricks, ClickHouse, …)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from paretoscan.benchmark_bigquery import read_columns_for_table_slug
from paretoscan.benchmark_olap_common import (
    compare_spot_rows_to_parquet,
    select_by_row_ids_sql_literals,
    validate_count_row_id_range,
)
from paretoscan.olap_reads import select_columns_sql
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

QueryFn = Callable[[str], list[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class WarehouseTarget:
    engine: str
    table_sql: str
    display_name: str


def _env(name: str, *, required: bool = True, default: str = "") -> str:
    load_repo_dotenv()
    value = os.environ.get(name, default).strip()
    if required and not value:
        raise ValueError(
            f"Set {name} in .env (see .env.example and scripts/olap/AUTH_PROGRAMMATIC.md)"
        )
    return value


def resolve_warehouse_target(engine: str, dataset_slug: str) -> WarehouseTarget:
    load_repo_dotenv()
    env_key = f"{engine.upper()}_TABLE_{dataset_slug.upper()}".replace("-", "_")
    override = os.environ.get(env_key, "").strip()
    if override:
        return WarehouseTarget(engine, override, override)

    if engine == "snowflake":
        db = _env("SNOWFLAKE_DATABASE", default="paretoscan")
        schema = _env("SNOWFLAKE_SCHEMA", default="proxy_benchmark")
        table_sql = f"{db}.{schema}.{dataset_slug}"
    elif engine == "redshift":
        schema = _env("REDSHIFT_SCHEMA", default="proxy_benchmark")
        table_sql = f"{schema}.{dataset_slug}"
    elif engine == "databricks":
        catalog = _env("DATABRICKS_CATALOG", default="paretoscan_benchmark")
        schema = _env("DATABRICKS_SCHEMA", default="proxy_benchmark")
        table_sql = f"{catalog}.{schema}.{dataset_slug}"
    elif engine == "clickhouse":
        database = _env("CLICKHOUSE_DATABASE", default="proxy_benchmark")
        table_sql = f"{database}.{dataset_slug}"
    elif engine == "clickhouse_local":
        database = _env("CLICKHOUSE_LOCAL_DATABASE", default="proxy_benchmark")
        table_sql = f"{database}.{dataset_slug}"
    else:
        raise ValueError(f"Unknown warehouse engine {engine!r}")

    return WarehouseTarget(engine, table_sql, table_sql)


def connect_query_fn(engine: str) -> QueryFn:
    """Return a function that runs read-only SQL and yields list of column-name dicts."""
    load_repo_dotenv()
    if engine == "snowflake":
        return _snowflake_query_fn()
    if engine == "redshift":
        return _redshift_query_fn()
    if engine == "databricks":
        return _databricks_query_fn()
    if engine in ("clickhouse", "clickhouse_local"):
        return _clickhouse_query_fn(engine)
    raise ValueError(f"Unknown warehouse engine {engine!r}")


def _normalize_row_keys(record: dict[str, Any]) -> dict[str, Any]:
    """Snowflake (and some drivers) return uppercase column names."""
    return {str(key).lower(): value for key, value in record.items()}


def _rows_from_cursor(columns: list[str], rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    return [_normalize_row_keys(dict(zip(columns, row, strict=True))) for row in rows]


def _normalize_snowflake_account(account: str) -> str:
    """Map UI region ids (e.g. AWS_US_EAST_2) to connector form (us-east-2)."""
    if "." not in account:
        return account
    locator, region_part = account.split(".", 1)
    lower = region_part.lower()
    if lower.startswith("aws_"):
        cloud_region = lower.removeprefix("aws_").replace("_", "-")
        return f"{locator}.{cloud_region}"
    return account


def _is_snowflake_org_account_identifier(account: str) -> bool:
    """Snowsight *Account identifier* form, e.g. TVEKSOJ-VQ66197."""
    return "-" in account and "." not in account


def _resolve_snowflake_account() -> str:
    """Prefer org account identifier; legacy locator.region is error-prone."""
    load_repo_dotenv()
    for key in ("SNOWFLAKE_ACCOUNT_IDENTIFIER", "SNOWFLAKE_ACCOUNT"):
        raw = os.environ.get(key, "").strip()
        if not raw:
            continue
        if _is_snowflake_org_account_identifier(raw):
            return raw
        normalized = _normalize_snowflake_account(raw)
        print(
            "WARN: SNOWFLAKE_ACCOUNT looks like legacy locator.region "
            f"({raw!r}). Prefer Snowsight *Account identifier* "
            "(e.g. TVEKSOJ-VQ66197) as SNOWFLAKE_ACCOUNT_IDENTIFIER."
        )
        if normalized != raw:
            print(f"      normalized to {normalized!r}")
        return normalized
    raise ValueError(
        "Set SNOWFLAKE_ACCOUNT_IDENTIFIER (recommended, from Snowsight Account Details) "
        "or SNOWFLAKE_ACCOUNT in .env"
    )


def _snowflake_query_fn() -> QueryFn:
    import snowflake.connector

    account = _resolve_snowflake_account()
    pat = os.environ.get("SNOWFLAKE_PROGRAMMATIC_ACCESS_TOKEN", "").strip()
    password = os.environ.get("SNOWFLAKE_PASSWORD", "").strip()
    authenticator = os.environ.get("SNOWFLAKE_AUTHENTICATOR", "").strip()

    kwargs: dict[str, Any] = {
        "account": account,
        "user": _env("SNOWFLAKE_USER"),
        "warehouse": _env("SNOWFLAKE_WAREHOUSE"),
        "database": _env("SNOWFLAKE_DATABASE", default="paretoscan"),
        "schema": _env("SNOWFLAKE_SCHEMA", default="proxy_benchmark"),
    }

    if pat:
        kwargs["authenticator"] = "PROGRAMMATIC_ACCESS_TOKEN"
        kwargs["token"] = pat
    elif password:
        kwargs["password"] = password
        if authenticator:
            kwargs["authenticator"] = authenticator
    else:
        if not authenticator:
            authenticator = "externalbrowser"
        kwargs["authenticator"] = authenticator
        # Custom host can break SAML audience matching; omit unless explicitly required.
        host = os.environ.get("SNOWFLAKE_HOST", "").strip()
        if host:
            print(
                "WARN: SNOWFLAKE_HOST is set with externalbrowser SSO; "
                "remove it if you see SAML IdP errors (390190)."
            )
            host = host.removeprefix("https://").removeprefix("http://").rstrip("/")
            kwargs["host"] = host

    conn = snowflake.connector.connect(**kwargs)

    def run(sql: str) -> list[dict[str, Any]]:
        cur = conn.cursor()
        try:
            cur.execute(sql)
            cols = [str(d[0]) for d in cur.description or []]
            fetched = cur.fetchall()
            return _rows_from_cursor(cols, fetched)
        finally:
            cur.close()

    return run


def _redshift_iam_auth_enabled() -> bool:
    """IAM only when explicitly enabled (programmatic runner role or laptop SSO)."""
    flag = os.environ.get("REDSHIFT_IAM_AUTH", "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def _verify_aws_sso_session(*, profile: str, region: str) -> None:
    """Fail fast with a clear message when SSO credentials are missing or expired."""
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError

    try:
        session = boto3.Session(profile_name=profile or None, region_name=region)
        session.client("sts").get_caller_identity()
    except NoCredentialsError as exc:
        raise ValueError(
            "No AWS credentials. Run: aws sso login --profile "
            f"{profile or '<your-profile>'}  (set AWS_PROFILE in .env)"
        ) from exc
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("ForbiddenException", "UnauthorizedException", "ExpiredToken"):
            raise ValueError(
                "AWS SSO session invalid or expired. Run:\n"
                f"  aws sso login --profile {profile or 'YOUR_PROFILE'}\n"
                "Then: aws sts get-caller-identity\n"
                "Or use native Redshift auth: REDSHIFT_IAM_AUTH=false and REDSHIFT_PASSWORD "
                "(see scripts/olap/AUTH_PROGRAMMATIC.md — Redshift password path)."
            ) from exc
        raise


def _redshift_query_fn() -> QueryFn:
    import redshift_connector

    load_repo_dotenv()
    host = _env("REDSHIFT_HOST")
    port = int(_env("REDSHIFT_PORT", default="5439", required=False) or "5439")
    database = _env("REDSHIFT_DATABASE")
    region = (
        os.environ.get("AWS_REGION", "").strip()
        or os.environ.get("AWS_DEFAULT_REGION", "").strip()
        or "us-east-2"
    )
    profile = os.environ.get("AWS_PROFILE", "").strip()
    password = os.environ.get("REDSHIFT_PASSWORD", "").strip()
    db_user = os.environ.get("REDSHIFT_USER", "").strip()

    connect_kwargs: dict[str, Any] = {
        "host": host,
        "port": port,
        "database": database,
        "region": region,
    }
    if profile:
        connect_kwargs["profile"] = profile

    if _redshift_iam_auth_enabled():
        _verify_aws_sso_session(profile=profile, region=region)
        connect_kwargs["iam"] = True
        if db_user:
            connect_kwargs["user"] = db_user
    elif password:
        if not db_user:
            raise ValueError("Set REDSHIFT_USER when using REDSHIFT_PASSWORD")
        connect_kwargs["user"] = db_user
        connect_kwargs["password"] = password
    else:
        raise ValueError(
            "Set REDSHIFT_PASSWORD for native auth, or REDSHIFT_IAM_AUTH=true after "
            "use REDSHIFT_PASSWORD with REDSHIFT_IAM_AUTH=false (AUTH_PROGRAMMATIC.md)"
        )

    conn = redshift_connector.connect(**connect_kwargs)

    def run(sql: str) -> list[dict[str, Any]]:
        cur = conn.cursor()
        try:
            cur.execute(sql)
            cols = [d[0] for d in cur.description or []]
            fetched = cur.fetchall()
            return _rows_from_cursor(cols, fetched)
        finally:
            cur.close()

    return run


def _databricks_query_fn() -> QueryFn:
    from databricks import sql as dbsql

    host = _env("DATABRICKS_HOST").removeprefix("https://").removeprefix("http://")
    http_path = _env("DATABRICKS_HTTP_PATH")
    token = os.environ.get("DATABRICKS_TOKEN", "").strip()

    connect_kwargs: dict[str, Any] = {
        "server_hostname": host,
        "http_path": http_path,
    }
    if token:
        connect_kwargs["access_token"] = token
    else:
        connect_kwargs["auth_type"] = "databricks-oauth"

    conn = dbsql.connect(**connect_kwargs)

    def run(sql: str) -> list[dict[str, Any]]:
        cur = conn.cursor()
        try:
            cur.execute(sql)
            cols = [d[0] for d in cur.description or []]
            fetched = cur.fetchall()
            return _rows_from_cursor(cols, fetched)
        finally:
            cur.close()

    return run


def _clickhouse_query_fn(engine: str) -> QueryFn:
    import clickhouse_connect

    if engine == "clickhouse_local":
        host = _env("CLICKHOUSE_LOCAL_HOST")
        port = int(_env("CLICKHOUSE_LOCAL_PORT", default="8123", required=False) or "8123")
        username = _env("CLICKHOUSE_LOCAL_USER", default="default", required=False) or "default"
        password = _env("CLICKHOUSE_LOCAL_PASSWORD", required=False, default="")
        secure_flag = (_env("CLICKHOUSE_LOCAL_SECURE", default="0", required=False) or "0").lower()
        secure = secure_flag in ("1", "true", "yes")
    else:
        host = _env("CLICKHOUSE_HOST")
        port = int(_env("CLICKHOUSE_PORT", default="8443", required=False) or "8443")
        username = _env("CLICKHOUSE_USER", default="default", required=False) or "default"
        password = _env("CLICKHOUSE_PASSWORD")
        secure = True

    client = clickhouse_connect.get_client(
        host=host,
        port=port,
        username=username,
        password=password,
        secure=secure,
    )

    def run(sql: str) -> list[dict[str, Any]]:
        result = client.query(sql)
        names = list(result.column_names)
        return [
            _normalize_row_keys(dict(zip(names, row, strict=True))) for row in result.result_rows
        ]

    return run


def check_warehouse_table(
    query: QueryFn,
    engine: str,
    dataset_slug: str,
    *,
    spot_row_ids: tuple[int, ...] = (0, 1, 42),
) -> list[str]:
    target = resolve_warehouse_target(engine, dataset_slug)
    print(f"Table: {target.display_name}")

    try:
        stats = query(
            f"SELECT COUNT(*) AS n, MIN(row_id) AS min_r, MAX(row_id) AS max_r "
            f"FROM {target.table_sql}"
        )
    except Exception as exc:
        return [f"Query failed: {exc}"]

    if not stats:
        return ["COUNT query returned no rows"]
    row = stats[0]
    n = int(row["n"])
    min_r, max_r = row.get("min_r"), row.get("max_r")
    print(f"  rows={n}  min(row_id)={min_r}  max(row_id)={max_r}")

    errors = validate_count_row_id_range(dataset_slug, n, min_r, max_r)

    try:
        has_row = query(f"SELECT 1 AS ok FROM {target.table_sql} WHERE row_id IS NOT NULL LIMIT 1")
        if not has_row:
            errors.append("no non-null row_id (required for sampled reads)")
    except Exception as exc:
        errors.append(f"row_id probe failed: {exc}")

    if not spot_row_ids or n == 0:
        return errors

    try:
        columns = read_columns_for_table_slug(dataset_slug)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    ids_sql = select_by_row_ids_sql_literals(target.table_sql, columns, list(spot_row_ids))
    try:
        rows = query(ids_sql)
        remote = {int(r["row_id"]): r for r in rows}
    except Exception as exc:
        errors.append(f"spot-id fetch failed: {exc}")
        return errors

    errors.extend(
        compare_spot_rows_to_parquet(
            engine, dataset_slug, remote, spot_row_ids=spot_row_ids, table_rows=n
        )
    )
    return errors


def fetch_warehouse_rows_by_row_id(
    query: QueryFn,
    target: WarehouseTarget,
    columns: tuple[str, ...],
    row_ids: list[int],
) -> dict[int, dict[str, Any]]:
    if not row_ids:
        return {}
    sql = select_by_row_ids_sql_literals(target.table_sql, columns, row_ids)
    rows = query(sql)
    found: dict[int, dict[str, Any]] = {}
    for row in rows:
        rid = int(row["row_id"])
        found[rid] = {col: row[col] for col in columns}
    missing = set(row_ids) - found.keys()
    if missing:
        raise RuntimeError(
            f"{target.engine} missing row_id values (first 5): {sorted(missing)[:5]}"
        )
    return found


def run_s0_benchmark(
    query: QueryFn,
    engine: str,
    dataset_slug: str,
    *,
    row_count: int,
    selected: list[int],
    parquet_columns: tuple[str, ...],
) -> dict[str, Any]:
    target = resolve_warehouse_target(engine, dataset_slug)

    count_sql = f"SELECT COUNT(*) AS n FROM {target.table_sql}"
    started = time.perf_counter()
    count_row = query(count_sql)[0]
    count_elapsed = time.perf_counter() - started

    if selected:
        sample_sql = select_by_row_ids_sql_literals(target.table_sql, parquet_columns, selected)
    else:
        sample_sql = select_columns_sql(target.table_sql, parquet_columns)

    started = time.perf_counter()
    query(sample_sql)
    sample_elapsed = time.perf_counter() - started

    return {
        "olap_strategy": "s0",
        "description": f"{engine} read baseline (no semantic function)",
        "row_count_reported": row_count,
        "sample_size": len(selected) if selected else row_count,
        "count_query_seconds": count_elapsed,
        "sample_query_seconds": sample_elapsed,
        "count_query_n": int(count_row["n"]),
    }
