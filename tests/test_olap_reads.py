from paretoscan.olap_reads import (
    seeded_row_ids,
    select_by_row_ids_sql,
    select_columns_sql,
    slice_sample_positions,
)


def test_seeded_row_ids_stable() -> None:
    a = seeded_row_ids(row_count=100, sample_size=20, seed=42)
    b = seeded_row_ids(row_count=100, sample_size=20, seed=42)
    assert a == b
    assert len(a) == 20
    assert a == sorted(a)


def test_slice_sample_positions_one_based() -> None:
    ids = list(range(100))
    assert slice_sample_positions(ids, first=1, last=10) == list(range(10))


def test_select_by_row_ids_no_order_by() -> None:
    sql = select_by_row_ids_sql("`t`", ("text",), engine="bigquery")
    assert "ORDER BY" not in sql
    assert "UNNEST(@row_ids)" in sql


def test_select_columns_no_order_by() -> None:
    sql = select_columns_sql("`t`", ("label",))
    assert "ORDER BY" not in sql
