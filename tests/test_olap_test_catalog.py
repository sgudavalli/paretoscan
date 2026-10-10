"""OLAP test catalog (S0/S1 per dataset)."""

import pytest

from paretoscan.olap_test_catalog import (
    dataset_supports_test,
    dataset_tests,
    require_dataset_test,
    s1_backend_for_engine,
    s1_dataset_slugs,
    s1_workload,
)


def test_amazon_polarity_has_s0_and_s1() -> None:
    profile = dataset_tests("amazon_polarity")
    assert profile.tests == ("s0", "s1")
    assert dataset_supports_test("amazon_polarity", "s1")
    workload = s1_workload("amazon_polarity")
    assert workload.slug == "amazon_polarity"
    assert "good" in workload.criteria


def test_banking77_s0_only() -> None:
    profile = dataset_tests("banking77")
    assert profile.tests == ("s0",)
    assert not dataset_supports_test("banking77", "s1")
    with pytest.raises(ValueError, match="S1 not defined"):
        require_dataset_test("banking77", "s1")


def test_s1_dataset_slugs() -> None:
    assert "amazon_polarity" in s1_dataset_slugs()
    assert "banking77" not in s1_dataset_slugs()


def test_s1_engine_backends_amazon_polarity() -> None:
    snow = s1_backend_for_engine("amazon_polarity", "snowflake")
    assert snow.classifier == "snowflake_ai_classify"
    dbx = s1_backend_for_engine("amazon_polarity", "databricks")
    assert dbx.classifier == "databricks_ai_classify"
