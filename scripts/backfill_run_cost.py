"""Add ``cost`` blocks to existing run metrics.json (no re-inference).

Derives API $ from ``typesafe_usage`` and compute $ from wall seconds when ``cost`` is absent.
Then refreshes strategy indexes and catalog.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paretoscan.benchmark_cost import run_cost_block
from paretoscan.experiment_runs import (
    iter_run_directories,
    list_strategies,
    patch_run_manifest,
    refresh_master_catalog,
    refresh_strategy_index,
)


def backfill_run(directory: Path) -> bool:
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        return False
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if isinstance(metrics.get("cost"), dict) and metrics["cost"].get("total_cost_usd") is not None:
        return False
    usage = metrics.get("typesafe_usage") or {}
    seconds = float(metrics.get("total_seconds_including_model_load") or 0)
    sample_size = int(metrics.get("sample_size") or 0)
    cost = run_cost_block(
        wall_seconds=seconds,
        sample_size=sample_size,
        api_input_tokens=int(usage.get("input_tokens") or 0),
    )
    metrics["cost"] = cost
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if (directory / "run.json").is_file():
        patch_run_manifest(directory, cost=cost)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=None)
    args = parser.parse_args()
    strategies = [args.strategy] if args.strategy else list_strategies()
    updated = 0
    for name in strategies:
        for directory in iter_run_directories(name):
            if backfill_run(directory):
                updated += 1
                print(f"Updated {directory.name} ({name})", flush=True)
        refresh_strategy_index(name)
    refresh_master_catalog()
    print(f"Backfilled {updated} run(s).", flush=True)


if __name__ == "__main__":
    main()
