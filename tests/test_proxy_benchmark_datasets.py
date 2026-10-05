"""Registry metadata for proxy-benchmark dataset mirrors."""

from pathlib import Path

import pyarrow as pa

from paretoscan.proxy_benchmark_datasets import (
    REGISTRY,
    TAG_PROXY_APPROXIMATION_PAPER,
    WORKLOAD_SPEC_ID,
    _table_with_row_id,
    attach_olap_row_id_metadata,
    known_dataset_tags,
    list_datasets,
    write_proxy_benchmark_metadata,
)


def test_table_with_row_id_prepends_zero_based_index() -> None:
    table = pa.table({"label": [1, 0], "text": ["a", "b"]})
    out = _table_with_row_id(table)
    assert out.column_names[0] == "row_id"
    assert out.column_names[1:] == ["label", "text"]
    assert out["row_id"].to_pylist() == [0, 1]


def test_all_registry_datasets_tagged_proxy_approximation_paper() -> None:
    assert len(REGISTRY) >= 1
    for spec in REGISTRY.values():
        assert TAG_PROXY_APPROXIMATION_PAPER in spec.tags


def test_list_datasets_by_tag() -> None:
    tagged = list_datasets(tag=TAG_PROXY_APPROXIMATION_PAPER)
    assert len(tagged) == len(REGISTRY)
    assert TAG_PROXY_APPROXIMATION_PAPER in known_dataset_tags()


def test_attach_olap_row_id_metadata(tmp_path: Path) -> None:
    from paretoscan.proxy_benchmark_datasets import _write_parquet

    out = tmp_path / "banking77"
    out.mkdir()
    _write_parquet([{"text": "hi", "label": 0}], out / "data.parquet")
    meta = attach_olap_row_id_metadata({"slug": "banking77"}, out)
    assert meta["workload_spec"] == WORKLOAD_SPEC_ID
    assert meta["row_id"]["column"] == "row_id"
    assert meta["parquet_artifacts"][0]["row_id"]["in_parquet"] is True


def test_write_proxy_benchmark_metadata(tmp_path: Path, monkeypatch) -> None:
    import json

    import paretoscan.proxy_benchmark_datasets as pbd

    monkeypatch.setattr(pbd, "DATA_ROOT", tmp_path)
    path = write_proxy_benchmark_metadata(
        [
            {
                "slug": "banking77",
                "rows": 2,
                "workload_spec": WORKLOAD_SPEC_ID,
                "row_id": {"column": "row_id"},
                "parquet_artifacts": [],
                "warehouse_table": "banking77",
            }
        ]
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["workload_spec"] == WORKLOAD_SPEC_ID
    assert data["datasets"]["banking77"]["warehouse_table"] == "banking77"
