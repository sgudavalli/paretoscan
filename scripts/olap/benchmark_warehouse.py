"""OLAP benchmarks for Snowflake, Redshift, Databricks, ClickHouse Cloud/local (paretoscan-olap-v1).

Auth: ``scripts/olap/AUTH_PROGRAMMATIC.md``.

Examples:
  uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake \\
    --dataset amazon_polarity --setup-check
  uv run --group olap python scripts/olap/benchmark_warehouse.py redshift \\
    --dataset amazon_polarity --strategy s0 --samples 10 --seed 42
  uv run --group olap python scripts/olap/benchmark_warehouse.py snowflake \\
    --dataset amazon_polarity --strategy s1 --samples 10 --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from paretoscan.benchmark_bigquery import (
    local_manifest_row_count,
    read_columns_for_table_slug,
    try_workload_for_table_slug,
)
from paretoscan.benchmark_warehouse import (
    check_warehouse_table,
    connect_query_fn,
    resolve_warehouse_target,
    run_s0_benchmark,
)
from paretoscan.benchmark_workloads import selected_row_ids
from paretoscan.experiment_runs import (
    JuliaZeroShotRunSpec,
    finalize_run,
    prepare_run_directory,
    refresh_strategy_index,
    write_run_manifest,
)
from paretoscan.olap_s1_native import run_s1_native
from paretoscan.olap_test_catalog import (
    list_catalog_lines,
    normalize_strategy_name,
    require_dataset_test,
    s1_workload,
    workload_spec_id,
)
from paretoscan.proxy_benchmark_datasets import load_repo_dotenv, olap_warehouse_table_slugs

WAREHOUSE_ENGINES = (
    "snowflake",
    "redshift",
    "databricks",
    "clickhouse",
    "clickhouse_local",
)


def strategy_key(engine: str) -> str:
    return f"olap-{engine}"


def _validate_dataset_slug(parser: argparse.ArgumentParser, slug: str, strategy: str) -> None:
    known = olap_warehouse_table_slugs()
    if slug not in known:
        parser.error(f"Unknown table slug {slug!r}. Known warehouse slugs: {', '.join(known)}")
    test_id = normalize_strategy_name(strategy)
    try:
        require_dataset_test(slug, test_id)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "engine",
        choices=WAREHOUSE_ENGINES,
        help="Warehouse engine",
    )
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--list-tests", action="store_true")
    parser.add_argument("--setup-check", action="store_true")
    parser.add_argument("--strategy", choices=("s0", "s1"), default=None)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-count-check", action="store_true")
    args = parser.parse_args(argv)
    load_repo_dotenv()
    engine = args.engine

    if args.list_tests or args.list_datasets:
        for line in list_catalog_lines():
            print(line)
        return

    if not args.dataset:
        parser.error("--dataset is required (or use --list-datasets)")

    if args.setup_check:
        _validate_dataset_slug(parser, args.dataset, "s0")
        query = connect_query_fn(engine)
        errors = check_warehouse_table(query, engine, args.dataset)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            raise SystemExit(1)
        print(f"OK: {engine} table matches local expectations.")
        return

    if not args.strategy:
        parser.error("--strategy is required for benchmark runs")

    test_id = normalize_strategy_name(args.strategy)
    _validate_dataset_slug(parser, args.dataset, args.strategy)
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if test_id == "s1" and args.samples == 0:
        parser.error("s1 requires --samples > 0")

    query = connect_query_fn(engine)
    target = resolve_warehouse_target(engine, args.dataset)
    workload = try_workload_for_table_slug(args.dataset)
    if test_id == "s1":
        workload = s1_workload(args.dataset)
    parquet_columns = read_columns_for_table_slug(args.dataset)

    count_row = query(f"SELECT COUNT(*) AS n FROM {target.table_sql}")[0]
    row_count = int(count_row["n"])
    expected = local_manifest_row_count(args.dataset)
    if expected is not None and row_count != expected and not args.skip_count_check:
        parser.error(
            f"{engine} row count {row_count} != local expected {expected}. "
            "Fix load or pass --skip-count-check."
        )

    selected: list[int] = []
    if args.samples:
        if args.samples > row_count:
            parser.error(f"--samples {args.samples} > table rows {row_count}")
        selected = selected_row_ids(row_count=row_count, sample_size=args.samples, seed=args.seed)

    variant = f"olap_{test_id.replace('-', '_')}"
    spec = JuliaZeroShotRunSpec(
        dataset_slug=args.dataset,
        sample_size=len(selected) if selected else row_count,
        seed=args.seed,
        variant=variant,
        tag=args.tag,
    )
    run_id = spec.run_id()
    strat = strategy_key(engine)
    try:
        output = prepare_run_directory(strat, run_id, overwrite=args.overwrite)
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
        strategy=strat,
        spec=spec,
        model_id="n/a",
        model_revision="n/a",
        data_source=Path(target.display_name),
        split="test",
        instructions=instructions,
        criteria=criteria,
        input_format=input_format,
        save_predictions=False,
        integration=f"{engine}_sql",
        engine=engine,
    )

    started = time.perf_counter()
    if test_id == "s0":
        metrics = run_s0_benchmark(
            query,
            engine,
            args.dataset,
            row_count=row_count,
            selected=selected,
            parquet_columns=parquet_columns,
        )
    else:
        metrics = run_s1_native(
            query,
            engine,
            args.dataset,
            target.table_sql,
            workload,
            selected,
        )
    elapsed = time.perf_counter() - started

    metrics.update(
        {
            "workload_spec_id": workload_spec_id(),
            "dataset_slug": args.dataset,
            "engine": engine,
            "table_ref": target.display_name,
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
    refresh_strategy_index(strat)
    print(f"Run id: {run_id}")
    print(f"Artifacts: {output}")
    if "accuracy" in metrics:
        print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
