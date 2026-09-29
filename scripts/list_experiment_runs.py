"""List, refresh, and export experiment catalogs under data/benchmark_runs/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paretoscan.experiment_runs import (
    export_catalog_csv,
    list_strategies,
    load_master_catalog,
    load_strategy_index,
    refresh_master_catalog,
    refresh_strategy_index,
    reports_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy",
        default=None,
        help="Strategy family (default: print all strategies from catalog).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Rescan run directories and rewrite index.json (+ catalog.json).",
    )
    parser.add_argument(
        "--refresh-all",
        action="store_true",
        help="Refresh every strategy directory, then catalog.json.",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default=None,
        metavar="PATH",
        help="Write catalog.csv (default: data/benchmark_runs/reports/catalog.csv).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON after the summary table.",
    )
    args = parser.parse_args()

    if args.refresh_all:
        for name in list_strategies():
            path = refresh_strategy_index(name)
            print(f"Wrote {path}", flush=True)
        catalog_path = refresh_master_catalog()
        print(f"Wrote {catalog_path}", flush=True)
    elif args.refresh:
        strategy = args.strategy or "julia-1"
        path = refresh_strategy_index(strategy)
        print(f"Wrote {path}", flush=True)

    if args.export_csv:
        csv_path = reports_dir() / "catalog.csv"
        if args.export_csv != "default":
            csv_path = Path(args.export_csv)
        out = export_catalog_csv(csv_path)
        print(f"Wrote {out}", flush=True)

    if args.strategy:
        index = load_strategy_index(args.strategy)
        runs = index.get("runs") or []
        print(f"Strategy: {args.strategy} ({len(runs)} runs)", flush=True)
        for row in runs:
            _print_row(row)
        if args.json:
            print(json.dumps(index, indent=2), flush=True)
        return

    catalog = load_master_catalog()
    if not catalog.get("runs"):
        refresh_master_catalog()
        catalog = load_master_catalog()
    print(
        f"Catalog: {catalog.get('total_runs', 0)} runs across "
        f"{len(catalog.get('strategies') or [])} strategies",
        flush=True,
    )
    for row in catalog.get("runs") or []:
        _print_row(row, include_strategy=True)
    if args.json:
        print(json.dumps(catalog, indent=2), flush=True)


def _print_row(row: dict, *, include_strategy: bool = False) -> None:
    acc = row.get("accuracy")
    f1 = row.get("macro_f1")
    acc_s = f"{acc:.4f}" if acc is not None else "n/a"
    f1_s = f"{f1:.4f}" if f1 is not None else "n/a"
    prefix = f"[{row.get('strategy')}] " if include_strategy else ""
    family = row.get("model_family") or "?"
    product = row.get("model_product") or "?"
    status = row.get("status") or "?"
    print(
        f"  {prefix}{row.get('run_id')}: status={status} "
        f"family={family} product={product} n={row.get('sample_size')} "
        f"seed={row.get('seed')} acc={acc_s} macro_f1={f1_s}",
        flush=True,
    )


if __name__ == "__main__":
    main()
