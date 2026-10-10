from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from paretoscan.benchmark_bigquery import (
    BigQueryTableRef,
    impersonate_service_account_email,
    pull_julia_table_slugs,
    read_columns_for_table_slug,
    resolve_table_ref,
)
from paretoscan.proxy_benchmark_datasets import olap_warehouse_table_slugs


def test_impersonate_service_account_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "paretoscan.benchmark_bigquery.load_repo_dotenv",
        lambda: None,
    )
    monkeypatch.delenv("GOOGLE_IMPERSONATE_SERVICE_ACCOUNT", raising=False)
    monkeypatch.delenv("BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT", raising=False)
    assert impersonate_service_account_email() is None
    monkeypatch.setenv(
        "BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT",
        "runner@proj.iam.gserviceaccount.com",
    )
    assert impersonate_service_account_email() == "runner@proj.iam.gserviceaccount.com"
    monkeypatch.setenv("GOOGLE_IMPERSONATE_SERVICE_ACCOUNT", "other@proj.iam.gserviceaccount.com")
    assert impersonate_service_account_email() == "runner@proj.iam.gserviceaccount.com"


def test_resolve_table_ref_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BIGQUERY_TABLE_AMAZON_POLARITY", raising=False)
    monkeypatch.setenv("BIGQUERY_PROJECT_ID", "my-proj")
    monkeypatch.setenv("BIGQUERY_DATASET", "paretoscan_proxy")
    ref = resolve_table_ref("amazon_polarity")
    assert ref == BigQueryTableRef("my-proj", "paretoscan_proxy", "amazon_polarity")
    assert ref.fqn == "my-proj.paretoscan_proxy.amazon_polarity"


def test_resolve_table_ref_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "BIGQUERY_TABLE_BANKING77",
        "other-proj.ds.banking77",
    )
    ref = resolve_table_ref("banking77")
    assert ref.fqn == "other-proj.ds.banking77"


def test_olap_warehouse_table_slugs_includes_spam_variants() -> None:
    slugs = olap_warehouse_table_slugs()
    assert "amazon_polarity" in slugs
    assert "spam_email_test_1115" in slugs


def test_pull_julia_table_slugs_is_s1_catalog() -> None:
    assert "amazon_polarity" in pull_julia_table_slugs()
    assert "banking77" not in pull_julia_table_slugs()


def test_read_columns_from_parquet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    slug = "fake_slug"
    root = tmp_path / "proxy_benchmark" / slug
    root.mkdir(parents=True)
    table = pa.table(
        {
            "row_id": [0, 1],
            "label": [0, 1],
            "text": ["a", "b"],
        }
    )
    pq.write_table(table, root / "data.parquet")
    monkeypatch.setattr("paretoscan.benchmark_bigquery.DATA_ROOT", tmp_path / "proxy_benchmark")
    monkeypatch.setattr(
        "paretoscan.benchmark_bigquery.parquet_path_for_olap_slug",
        lambda s: tmp_path / "proxy_benchmark" / s / "data.parquet",
    )
    assert read_columns_for_table_slug(slug) == ("label", "text")
