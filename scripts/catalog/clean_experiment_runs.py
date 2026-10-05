"""Remove recorded experiment runs under data/benchmark_runs/ (not datasets or models).

Run:
  uv run python scripts/catalog/clean_experiment_runs.py --dry-run --all
  uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1
  uv run python scripts/catalog/clean_experiment_runs.py --yes --strategy julia-1 \\
      --run-id amazon_polarity_zero_shot_n200_seed42

Does not delete data/proxy_benchmark/, data/Julia-1/, or other data/ inputs.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from paretoscan.experiment_runs import (
    BENCHMARK_RUNS_ROOT,
    REPO_ROOT,
    list_strategies,
    refresh_master_catalog,
    refresh_strategy_index,
    run_directory,
    strategy_dir,
)

LEGACY_JULIA_EVALUATIONS = REPO_ROOT / "data" / "julia_evaluations"


def _confirm(message: str, *, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    try:
        answer = input(f"{message} [y/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _remove_path(path: Path, *, dry_run: bool) -> None:
    if not path.exists():
        return
    if dry_run:
        print(f"would remove {path}", flush=True)
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def clean_run(strategy: str, run_id: str, *, dry_run: bool) -> None:
    target = run_directory(strategy, run_id)
    if not target.is_dir():
        legacy = strategy_dir(strategy) / run_id
        target = legacy if legacy.is_dir() else target
    if not target.is_dir():
        raise SystemExit(f"Run not found: {strategy}/{run_id} ({target})")
    _remove_path(target, dry_run=dry_run)
    if not dry_run:
        refresh_strategy_index(strategy)


def clean_strategy(strategy: str, *, dry_run: bool) -> None:
    root = strategy_dir(strategy)
    if not root.is_dir():
        print(f"No strategy directory: {root}", flush=True)
        return
    _remove_path(root, dry_run=dry_run)
    if not dry_run and BENCHMARK_RUNS_ROOT.is_dir():
        refresh_master_catalog()


def clean_all(*, dry_run: bool) -> None:
    _remove_path(BENCHMARK_RUNS_ROOT, dry_run=dry_run)
    _remove_path(LEGACY_JULIA_EVALUATIONS, dry_run=dry_run)
    if not dry_run:
        BENCHMARK_RUNS_ROOT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="Delete all of data/benchmark_runs/.")
    scope.add_argument(
        "--strategy",
        metavar="NAME",
        help="Delete one strategy tree (e.g. julia-1).",
    )
    parser.add_argument(
        "--run-id",
        metavar="ID",
        help="Delete a single run (requires --strategy).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be deleted without removing files.",
    )
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt.")
    args = parser.parse_args()

    if args.run_id and not args.strategy:
        parser.error("--run-id requires --strategy")

    if args.all:
        strategies = list_strategies()
        summary = f"ALL benchmark runs ({BENCHMARK_RUNS_ROOT})"
        if strategies:
            summary += f" — strategies: {', '.join(strategies)}"
        if not _confirm(f"Delete {summary}?", assume_yes=args.yes or args.dry_run):
            print("Cancelled.", flush=True)
            sys.exit(1)
        clean_all(dry_run=args.dry_run)
        print(
            f"{'Would clean' if args.dry_run else 'Cleaned'} all experiment runs.",
            flush=True,
        )
        return

    assert args.strategy
    if args.run_id:
        target = run_directory(args.strategy, args.run_id)
        if not _confirm(
            f"Delete run {args.strategy}/{args.run_id} ({target})?",
            assume_yes=args.yes or args.dry_run,
        ):
            print("Cancelled.", flush=True)
            sys.exit(1)
        clean_run(args.strategy, args.run_id, dry_run=args.dry_run)
        print(
            f"{'Would clean' if args.dry_run else 'Cleaned'} run {args.run_id}.",
            flush=True,
        )
        return

    if not _confirm(
        f"Delete entire strategy {args.strategy} ({strategy_dir(args.strategy)})?",
        assume_yes=args.yes or args.dry_run,
    ):
        print("Cancelled.", flush=True)
        sys.exit(1)
    clean_strategy(args.strategy, dry_run=args.dry_run)
    print(
        f"{'Would clean' if args.dry_run else 'Cleaned'} strategy {args.strategy}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
