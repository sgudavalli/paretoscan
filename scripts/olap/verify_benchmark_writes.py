"""Verify proxy_benchmark parquets (and optional BigQuery) have persisted row_id.

Run after download + S3 sync + warehouse load to confirm writes match paretoscan-olap-v1.

Examples:
  uv run python scripts/olap/verify_benchmark_writes.py
  uv run python scripts/olap/verify_benchmark_writes.py --slug amazon_polarity --spot-ids 0,1,42
  uv run --group olap python scripts/olap/verify_benchmark_writes.py --check-bigquery
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paretoscan.benchmark_workloads import workload_for_slug
from paretoscan.proxy_benchmark_datasets import DATA_ROOT, load_repo_dotenv

DEFAULT_SPOT_IDS = (0, 1, 42)
PRIMARY_SLUGS = ("amazon_polarity", "banking77")


def _parquet_path(slug: str) -> Path:
    if slug == "spam_email_test_1115":
        return DATA_ROOT / "spam_email" / "test_1115.parquet"
    if slug == "spam_email_full":
        return DATA_ROOT / "spam_email" / "full.parquet"
    if slug == "spam_email_replicated_100k":
        return DATA_ROOT / "spam_email" / "replicated_100k.parquet"
    return DATA_ROOT / slug / "data.parquet"


def _row_fingerprint(record: dict[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _load_row_by_id(path: Path, row_id: int, columns: tuple[str, ...]) -> dict[str, Any]:
    need_cols = ["row_id", *columns]
    found: dict[str, Any] | None = None
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=need_cols):
        for i in range(batch.num_rows):
            if offset + i == row_id:
                row = batch.slice(i, 1).to_pylist()[0]
                found = {c: row[c] for c in columns}
                return found
        offset += batch.num_rows
    raise KeyError(f"row_id {row_id} not in {path}")


def verify_parquet_slug(slug: str, spot_ids: tuple[int, ...]) -> list[str]:
    errors: list[str] = []
    path = _parquet_path(slug)
    if not path.is_file():
        return [f"{slug}: missing {path}"]

    schema = pq.read_schema(path)
    if not schema.names or schema.names[0] != "row_id":
        errors.append(f"{slug}: first column must be row_id, got {schema.names[:3]}")

    n = pq.ParquetFile(path).metadata.num_rows
    if n == 0:
        errors.append(f"{slug}: empty parquet")
        return errors

    try:
        workload = workload_for_slug(slug)
        cols = workload.parquet_columns
    except ValueError:
        cols = tuple(c for c in schema.names if c != "row_id")

    table = pq.read_table(path, columns=["row_id"])
    row_id_col = table.column("row_id").to_pylist()
    if len(set(row_id_col)) != n:
        errors.append(f"{slug}: duplicate row_id values")
    if min(row_id_col) != 0 or max(row_id_col) != n - 1:
        errors.append(
            f"{slug}: row_id range expected 0..{n - 1}, "
            f"got min={min(row_id_col)} max={max(row_id_col)}"
        )

    print(f"\n=== {slug} (local parquet) ===")
    print(f"  path: {path}")
    print(f"  rows: {n}")
    for rid in spot_ids:
        if rid >= n:
            errors.append(f"{slug}: spot row_id {rid} >= n={n}")
            continue
        record = _load_row_by_id(path, rid, cols)
        preview = repr(record)
        if len(preview) > 100:
            preview = preview[:97] + "..."
        print(f"  row_id={rid}  fp={_row_fingerprint(record)}  {preview}")

    return errors


def verify_bigquery(slug: str, spot_ids: tuple[int, ...]) -> list[str]:
    errors: list[str] = []
    load_repo_dotenv()
    try:
        from google.cloud import bigquery

        from paretoscan.benchmark_bigquery import create_bigquery_client, resolve_table_ref
    except ImportError:
        return ["BigQuery: install uv sync --group olap"]

    table = resolve_table_ref(slug)
    workload = workload_for_slug(slug)
    client = create_bigquery_client(table.project_id)
    cols = ", ".join(workload.parquet_columns)

    fqn = table.backtick_fqn()
    count_sql = f"SELECT COUNT(*) AS n, MIN(row_id) AS min_r, MAX(row_id) AS max_r FROM {fqn}"
    row = list(client.query(count_sql).result())[0]
    n = int(row["n"])
    print(f"\n=== {slug} (BigQuery {table.fqn}) ===")
    print(f"  count={n}  min(row_id)={row['min_r']}  max(row_id)={row['max_r']}")

    manifest = DATA_ROOT / slug / "manifest.json"
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8")).get("rows")
        if expected is not None and int(expected) != n:
            errors.append(f"{slug}: BQ count {n} != manifest rows {expected}")

    ids_sql = f"""
        SELECT row_id, {cols}
        FROM {table.backtick_fqn()}
        WHERE row_id IN UNNEST(@row_ids)
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ArrayQueryParameter("row_ids", "INT64", list(spot_ids)),
        ]
    )
    bq_rows = {int(r["row_id"]): r for r in client.query(ids_sql, job_config=job_config).result()}
    path = _parquet_path(slug)
    for rid in spot_ids:
        if rid not in bq_rows:
            errors.append(f"{slug}: BQ missing row_id {rid}")
            continue
        local = _load_row_by_id(path, rid, workload.parquet_columns)
        remote = {c: bq_rows[rid][c] for c in workload.parquet_columns}
        lf, rf = _row_fingerprint(local), _row_fingerprint(remote)
        match = "OK" if lf == rf else "MISMATCH"
        print(f"  row_id={rid}  local_fp={lf}  bq_fp={rf}  {match}")
        if lf != rf:
            errors.append(f"{slug}: row_id {rid} payload differs BQ vs local parquet")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slug",
        action="append",
        dest="slugs",
        help=f"Dataset slug (default: {', '.join(PRIMARY_SLUGS)})",
    )
    parser.add_argument(
        "--spot-ids",
        default=",".join(str(i) for i in DEFAULT_SPOT_IDS),
        help="Comma-separated row_id values to spot-check",
    )
    parser.add_argument(
        "--check-bigquery",
        metavar="SLUG",
        nargs="*",
        help="Also compare spot rows to BigQuery (needs ADC / credentials)",
    )
    parser.add_argument(
        "--all-slugs",
        action="store_true",
        help="Every slug in data/proxy_benchmark/metadata.json",
    )
    args = parser.parse_args()

    spot_ids = tuple(int(x.strip()) for x in args.spot_ids.split(",") if x.strip())

    if args.all_slugs:
        meta_path = DATA_ROOT / "metadata.json"
        if not meta_path.is_file():
            print("ERROR: --all-slugs requires metadata.json", file=sys.stderr)
            sys.exit(2)
        slugs = list(json.loads(meta_path.read_text(encoding="utf-8")).get("datasets", {}))
    else:
        slugs = args.slugs or list(PRIMARY_SLUGS)

    errors: list[str] = []
    meta = DATA_ROOT / "metadata.json"
    if meta.is_file():
        print(f"OLAP index: {meta}")
    else:
        print("WARN: missing data/proxy_benchmark/metadata.json (run --refresh-metadata)")

    for slug in slugs:
        if slug == "spam_email":
            for warehouse_slug in (
                "spam_email_test_1115",
                "spam_email_full",
                "spam_email_replicated_100k",
            ):
                errors.extend(verify_parquet_slug(warehouse_slug, spot_ids))
            continue
        errors.extend(verify_parquet_slug(slug, spot_ids))

    if args.check_bigquery is not None:
        bq_slugs = args.check_bigquery if args.check_bigquery else list(PRIMARY_SLUGS)
        for slug in bq_slugs:
            errors.extend(verify_bigquery(slug, spot_ids))

    print("\n--- Cross-engine checklist (run same spot row_ids on each loaded engine) ---")
    print("  SELECT row_id, <data cols> FROM <table> WHERE row_id IN (0, 1, 42);")
    print("  Fingerprints above (local) must match every engine for the same slug.")

    if errors:
        print("\nFAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    print("\nOK: local parquet row_id checks passed.")


if __name__ == "__main__":
    main()
