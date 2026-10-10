"""BigQuery OLAP benchmarks for proxy_benchmark tables (paretoscan-olap-v1).

Prerequisites:
  - Tables loaded in BigQuery with the same columns as local parquet.
  - For S1: BigQuery ``AI.CLASSIFY`` (managed AI); optional ``BIGQUERY_S1_AI_ENDPOINT``.
  - Auth: ADC + ``BIGQUERY_IMPERSONATE_SERVICE_ACCOUNT`` (``scripts/olap/AUTH_PROGRAMMATIC.md``).

Examples:
  # One-time: .env with GOOGLE_APPLICATION_CREDENTIALS, BIGQUERY_PROJECT_ID, BIGQUERY_DATASET
  uv run --group olap python scripts/olap/benchmark_bigquery.py --list-datasets
  uv run --group olap python scripts/olap/benchmark_bigquery.py \\
    --dataset amazon_polarity --setup-check

  # Phase A — smoke (10 rows)
  uv run --group olap python scripts/olap/benchmark_bigquery.py \\
    --dataset amazon_polarity --strategy s0 --samples 10 --seed 42

  # Pilot scan baseline
  uv run --group olap python scripts/olap/benchmark_bigquery.py \\
    --dataset amazon_polarity --strategy s0 --samples 500 --seed 42

  # S1 native AI.CLASSIFY (same 10 row_ids as S0)
  uv run --group olap python scripts/olap/benchmark_bigquery.py \\
    --dataset amazon_polarity --strategy s1 --samples 10 --seed 42

Artifacts: ``data/benchmark_runs/olap-bigquery/runs/<run_id>/``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from paretoscan.benchmark_bigquery import (
    check_bigquery_table,
    create_bigquery_client,
    local_manifest_row_count,
    read_columns_for_table_slug,
    resolve_table_ref,
    run_query_timed,
    table_has_row_id,
    try_workload_for_table_slug,
)
from paretoscan.benchmark_workloads import selected_row_ids
from paretoscan.experiment_runs import (
    JuliaZeroShotRunSpec,
    finalize_run,
    prepare_run_directory,
    refresh_strategy_index,
    write_run_manifest,
)
from paretoscan.olap_reads import select_by_row_ids_sql, select_columns_sql
from paretoscan.olap_s1_native import run_s1_native
from paretoscan.olap_test_catalog import (
    list_catalog_lines,
    normalize_strategy_name,
    require_dataset_test,
    s1_workload,
    workload_spec_id,
)
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv, olap_warehouse_table_slugs

STRATEGY = "olap-bigquery"
SUPPORTED_STRATEGIES = ("s0", "s1")


def _require_bigquery(dataset_slug: str) -> Any:
    try:
        import google.cloud.bigquery  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Install OLAP deps: uv sync --group olap  (google-cloud-bigquery)"
        ) from exc
    ref = resolve_table_ref(dataset_slug)
    return create_bigquery_client(ref.project_id)


def _run_s0(
    client: Any,
    table_fqn: str,
    parquet_columns: tuple[str, ...],
    *,
    row_count: int,
    selected: list[int],
) -> dict[str, Any]:
    count_sql = f"SELECT COUNT(*) AS n FROM `{table_fqn}`"
    _, count_elapsed, count_stats = run_query_timed(client, count_sql)

    if selected:
        from google.cloud import bigquery

        sql = select_by_row_ids_sql(f"`{table_fqn}`", parquet_columns, engine="bigquery")
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ArrayQueryParameter("row_ids", "INT64", selected),
            ]
        )
        _, sample_elapsed, sample_stats = run_query_timed(client, sql, job_config=job_config)
    else:
        sql = select_columns_sql(f"`{table_fqn}`", parquet_columns)
        _, sample_elapsed, sample_stats = run_query_timed(client, sql)

    return {
        "olap_strategy": "s0",
        "description": "BigQuery read baseline (no semantic function)",
        "row_count_reported": row_count,
        "sample_size": len(selected) if selected else row_count,
        "count_query_seconds": count_elapsed,
        "sample_query_seconds": sample_elapsed,
        "count_query_stats": count_stats,
        "sample_query_stats": sample_stats,
        "total_bytes_billed": (count_stats.get("total_bytes_billed") or 0)
        + (sample_stats.get("total_bytes_billed") or 0),
    }


def _validate_dataset_slug(parser: argparse.ArgumentParser, slug: str, strategy: str) -> None:
    known = olap_warehouse_table_slugs()
    if slug not in known:
        parser.error(f"Unknown table slug {slug!r}. Known warehouse slugs: {', '.join(known)}")
    test_id = normalize_strategy_name(strategy)
    try:
        require_dataset_test(slug, test_id)
    except ValueError as exc:
        parser.error(str(exc))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default=None,
        help="Warehouse table id (registry slug or spam_email_* variant); see --list-datasets",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print warehouse table slugs and exit",
    )
    parser.add_argument(
        "--list-tests",
        action="store_true",
        help="Print OLAP test catalog (S0/S1 per dataset) and exit",
    )
    parser.add_argument(
        "--setup-check",
        action="store_true",
        help="Verify BigQuery table vs local parquet (no benchmark run)",
    )
    parser.add_argument(
        "--strategy",
        choices=SUPPORTED_STRATEGIES,
        default=None,
        help="s0=read baseline; s1=native engine AI SQL on same row_ids",
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-count-check",
        action="store_true",
        help="Do not compare COUNT(*) to local manifest.json",
    )
    args = parser.parse_args()
    load_repo_dotenv()

    if args.list_tests or args.list_datasets:
        for line in list_catalog_lines():
            print(line)
        return

    if not args.dataset:
        parser.error("--dataset is required (or use --list-datasets)")

    if args.setup_check:
        _validate_dataset_slug(parser, args.dataset, "s0")
        client = _require_bigquery(args.dataset)
        errors = check_bigquery_table(client, args.dataset)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        print("OK: BigQuery table matches local expectations.")
        return

    if not args.strategy:
        parser.error("--strategy is required for benchmark runs")

    test_id = normalize_strategy_name(args.strategy)
    _validate_dataset_slug(parser, args.dataset, args.strategy)

    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if test_id == "s1" and args.samples == 0:
        parser.error("s1 requires --samples > 0")

    workload = try_workload_for_table_slug(args.dataset)
    parquet_columns = read_columns_for_table_slug(args.dataset)
    if test_id == "s1":
        workload = s1_workload(args.dataset)

    table = resolve_table_ref(args.dataset)
    client = _require_bigquery(args.dataset)

    count_sql = f"SELECT COUNT(*) AS n FROM {table.backtick_fqn()}"
    count_rows = list(client.query(count_sql).result())
    row_count = int(count_rows[0]["n"])
    expected = local_manifest_row_count(args.dataset)
    if expected is not None and row_count != expected and not args.skip_count_check:
        parser.error(
            f"BigQuery row count {row_count} != local manifest {expected}. "
            "Fix load or pass --skip-count-check."
        )

    selected: list[int] = []
    if args.samples:
        if args.samples > row_count:
            parser.error(f"--samples {args.samples} > table rows {row_count}")
        selected = selected_row_ids(row_count=row_count, sample_size=args.samples, seed=args.seed)

    if test_id == "s1" and not table_has_row_id(client, table):
        parser.error(
            "s1 requires column row_id (0-based parquet order). "
            "Rebuild the table with row_id or use --strategy s0 for now."
        )

    if test_id == "s0" and selected and not table_has_row_id(client, table):
        parser.error(
            "s0 with --samples requires row_id to fetch the same ids as other engines. "
            "Use --samples 0 for full-table read only, or add row_id."
        )

    variant = f"olap_{test_id.replace('-', '_')}"
    spec = JuliaZeroShotRunSpec(
        dataset_slug=args.dataset,
        sample_size=len(selected) if selected else row_count,
        seed=args.seed,
        variant=variant,
        tag=args.tag,
    )
    run_id = spec.run_id()
    try:
        output = prepare_run_directory(STRATEGY, run_id, overwrite=args.overwrite)
    except FileExistsError as exc:
        parser.error(str(exc))

    if workload is not None:
        instructions = workload.instructions
        criteria = workload.criteria
        input_format = workload.input_format
    else:
        instructions = "n/a (s0 read baseline)"
        criteria = {}
        input_format = "columns: " + ", ".join(parquet_columns)

    write_run_manifest(
        output,
        run_id=run_id,
        strategy=STRATEGY,
        spec=spec,
        model_id="n/a",
        model_revision="n/a",
        data_source=Path(table.fqn),
        split="test",
        instructions=instructions,
        criteria=criteria,
        input_format=input_format,
        save_predictions=False,
        integration="bigquery_sql",
        engine="bigquery",
    )

    started = time.perf_counter()
    if test_id == "s0":
        metrics = _run_s0(
            client,
            table.fqn,
            parquet_columns,
            row_count=row_count,
            selected=selected,
        )
    else:

        def _bq_rows(sql: str) -> list[dict]:
            return [dict(row) for row in client.query(sql).result()]

        metrics = run_s1_native(
            _bq_rows,
            "bigquery",
            args.dataset,
            table.fqn,
            workload,
            selected,
        )
    elapsed = time.perf_counter() - started

    metrics.update(
        {
            "workload_spec_id": workload_spec_id(),
            "dataset_slug": args.dataset,
            "engine": "bigquery",
            "table_fqn": table.fqn,
            "sample_size": len(selected) if selected else row_count,
            "seed": args.seed,
            "total_seconds": elapsed,
        }
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    finalize_run(
        output,
        total_seconds=elapsed,
        olap_strategy=test_id,
        workload_spec_id=workload_spec_id(),
    )
    refresh_strategy_index(STRATEGY)
    print(f"Run id: {run_id}")
    print(f"Artifacts: {output}")
    if "accuracy" in metrics:
        print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
