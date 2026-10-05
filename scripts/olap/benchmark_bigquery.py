"""BigQuery OLAP benchmarks for proxy_benchmark tables (paretoscan-olap-v1).

Prerequisites:
  - Tables loaded in BigQuery with the same columns as local parquet.
  - For semantic pulls (strategy pull-julia): integer ``row_id`` (0-based parquet order).
  - Auth: ``gcloud auth application-default login`` (no ``GOOGLE_APPLICATION_CREDENTIALS`` on laptop); see ``scripts/olap/README.md``.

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

  # Pull labeled rows from BQ + Julia sem_filter (needs row_id column)
  uv run --group olap python scripts/olap/benchmark_bigquery.py \\
    --dataset amazon_polarity --strategy pull-julia --samples 500 --seed 42

Artifacts: ``data/benchmark_runs/olap-bigquery/runs/<run_id>/``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from paretoscan.benchmark_bigquery import (
    check_bigquery_table,
    fetch_rows_by_row_id,
    local_manifest_row_count,
    pull_julia_table_slugs,
    read_columns_for_table_slug,
    resolve_table_ref,
    run_query_timed,
    table_has_row_id,
    try_workload_for_table_slug,
)
from paretoscan.benchmark_workloads import classification_metrics, selected_row_ids
from paretoscan.experiment_runs import (
    JuliaZeroShotRunSpec,
    finalize_run,
    prepare_run_directory,
    refresh_strategy_index,
    write_run_manifest,
)
from paretoscan.julia_filter import MODEL_ID, REVISION, sem_filter
from paretoscan.olap_reads import select_by_row_ids_sql, select_columns_sql
from paretoscan.proxy_benchmark_datasets import (
    WORKLOAD_SPEC_ID,
    load_repo_dotenv,
    olap_warehouse_table_slugs,
)

STRATEGY = "olap-bigquery"
SUPPORTED_STRATEGIES = ("s0", "pull-julia")


def _require_bigquery(dataset_slug: str) -> Any:
    try:
        from google.cloud import bigquery
    except ImportError as exc:
        raise SystemExit(
            "Install OLAP deps: uv sync --group olap  (google-cloud-bigquery)"
        ) from exc
    load_repo_dotenv()
    return bigquery.Client(project=resolve_table_ref(dataset_slug).project_id)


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


def _run_pull_julia(
    client: Any,
    table: Any,
    workload: Any,
    selected: list[int],
    *,
    save_predictions: bool,
    output: Path,
) -> dict[str, Any]:
    support = workload.strategy_supports("julia-1")
    if support:
        raise ValueError(support)

    fetch_started = time.perf_counter()
    rows = fetch_rows_by_row_id(client, table, workload, selected)
    fetch_elapsed = time.perf_counter() - fetch_started

    truth: list[int] = []
    predictions: list[int] = []
    inference_seconds = 0.0
    prediction_file = output / "predictions.csv" if save_predictions else None
    csv_context = open(prediction_file, "w", newline="") if prediction_file else nullcontext()
    with csv_context as file:
        writer = csv.writer(file) if file else None
        if writer:
            writer.writerow(
                ["row_id", "true_label", "predicted_label", "prediction", "correct", "seconds"]
            )
        for row_id in selected:
            record = rows[row_id]
            label = workload.label_id(record)
            text = workload.state_text(record)
            row_started = time.perf_counter()
            prediction = sem_filter(text, workload.instructions, workload.criteria)
            row_elapsed = time.perf_counter() - row_started
            inference_seconds += row_elapsed
            predicted_label = workload.label_id_for_prediction(prediction)
            truth.append(label)
            predictions.append(predicted_label)
            if writer:
                writer.writerow(
                    [
                        row_id,
                        label,
                        predicted_label,
                        prediction,
                        int(predicted_label == label),
                        f"{row_elapsed:.6f}",
                    ]
                )

    scored = classification_metrics(workload, truth, predictions)
    return {
        "olap_strategy": "pull-julia",
        "description": "Fetch rows from BigQuery + local Julia sem_filter (not in-SQL UDF)",
        "bigquery_fetch_seconds": fetch_elapsed,
        "inference_seconds": inference_seconds,
        "total_seconds": fetch_elapsed + inference_seconds,
        **scored,
    }


def _validate_dataset_slug(parser: argparse.ArgumentParser, slug: str, strategy: str) -> None:
    known = olap_warehouse_table_slugs()
    if slug not in known:
        parser.error(f"Unknown table slug {slug!r}. Known warehouse slugs: {', '.join(known)}")
    if strategy == "pull-julia" and slug not in pull_julia_table_slugs():
        parser.error(
            f"pull-julia supports {', '.join(pull_julia_table_slugs())} only "
            f"(Julia ≤20 classes + registered workload)."
        )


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
        "--setup-check",
        action="store_true",
        help="Verify BigQuery table vs local parquet (no benchmark run)",
    )
    parser.add_argument(
        "--strategy",
        choices=SUPPORTED_STRATEGIES,
        default=None,
        help="s0 = scan/read baseline; pull-julia = BQ fetch + Julia classify",
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip predictions.csv (pull-julia only)",
    )
    parser.add_argument(
        "--skip-count-check",
        action="store_true",
        help="Do not compare COUNT(*) to local manifest.json",
    )
    args = parser.parse_args()
    load_repo_dotenv()

    if args.list_datasets:
        for slug in olap_warehouse_table_slugs():
            flags = []
            if slug in pull_julia_table_slugs():
                flags.append("pull-julia")
            flags.append("s0")
            print(f"{slug}  ({', '.join(flags)})")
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

    _validate_dataset_slug(parser, args.dataset, args.strategy)

    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    if args.strategy == "pull-julia" and args.samples == 0:
        parser.error("pull-julia requires --samples > 0")

    workload = try_workload_for_table_slug(args.dataset)
    parquet_columns = read_columns_for_table_slug(args.dataset)
    if args.strategy == "pull-julia" and workload is None:
        parser.error(f"pull-julia requires a registered workload for {args.dataset!r}")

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

    if args.strategy == "pull-julia" and workload is not None:
        support = workload.strategy_supports("julia-1")
        if support:
            parser.error(f"pull-julia: {support}")

    if args.strategy == "pull-julia" and not table_has_row_id(client, table):
        parser.error(
            "pull-julia requires column row_id (0-based parquet order). "
            "Rebuild the table with row_id or use --strategy s0 for now."
        )

    if args.strategy == "s0" and selected and not table_has_row_id(client, table):
        parser.error(
            "s0 with --samples requires row_id to fetch the same ids as other engines. "
            "Use --samples 0 for full-table read only, or add row_id."
        )

    variant = f"olap_{args.strategy.replace('-', '_')}"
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
        model_id=MODEL_ID if args.strategy == "pull-julia" else "n/a",
        model_revision=REVISION if args.strategy == "pull-julia" else "n/a",
        data_source=Path(table.fqn),
        split="test",
        instructions=instructions,
        criteria=criteria,
        input_format=input_format,
        save_predictions=args.strategy == "pull-julia" and not args.no_predictions,
        integration="bigquery_sql",
        engine="bigquery",
    )

    started = time.perf_counter()
    if args.strategy == "s0":
        metrics = _run_s0(
            client,
            table.fqn,
            parquet_columns,
            row_count=row_count,
            selected=selected,
        )
    else:
        assert workload is not None
        metrics = _run_pull_julia(
            client,
            table,
            workload,
            selected,
            save_predictions=not args.no_predictions,
            output=output,
        )
    elapsed = time.perf_counter() - started

    metrics.update(
        {
            "workload_spec_id": WORKLOAD_SPEC_ID,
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
        olap_strategy=args.strategy,
        workload_spec_id=WORKLOAD_SPEC_ID,
    )
    refresh_strategy_index(STRATEGY)
    print(f"Run id: {run_id}")
    print(f"Artifacts: {output}")
    if "accuracy" in metrics:
        print(f"Accuracy: {metrics['accuracy']:.4f}")


if __name__ == "__main__":
    main()
