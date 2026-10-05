"""Bar charts from experiment catalogs (one strategy or entire catalog).

Run:
  uv run python scripts/catalog/plot_julia_experiments.py
  uv run python scripts/catalog/plot_julia_experiments.py --strategy julia-1
Writes PNG under data/benchmark_runs/reports/.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt

from paretoscan.experiment_runs import (
    load_master_catalog,
    load_strategy_index,
    refresh_master_catalog,
    reports_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=None, help="Plot one strategy (default: all).")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.strategy:
        index = load_strategy_index(args.strategy)
        runs = [row for row in (index.get("runs") or []) if row.get("accuracy") is not None]
        title = f"Strategy: {args.strategy}"
        stem = args.strategy.replace("/", "-")
    else:
        refresh_master_catalog()
        catalog = load_master_catalog()
        runs = [row for row in (catalog.get("runs") or []) if row.get("accuracy") is not None]
        title = "All strategies"
        stem = "catalog"

    if not runs:
        raise SystemExit("No completed runs with accuracy to plot.")

    if args.output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        args.output = reports_dir() / f"{stem}_accuracy_{stamp}.png"

    labels = [
        (
            f"{row.get('run_id', '')[:28]}\n(n={row.get('sample_size')})"
            if args.strategy
            else f"{row.get('strategy')}/{row.get('run_id', '')[:20]}"
        )
        for row in runs
    ]
    accuracy = [row["accuracy"] for row in runs]
    macro_f1 = [row.get("macro_f1") or 0.0 for row in runs]

    figure, axes = plt.subplots(1, 2, figsize=(max(8, len(runs) * 0.45), 4))
    x = range(len(runs))
    axes[0].bar(x, accuracy, color="steelblue")
    axes[0].set_xticks(list(x), labels, rotation=35, ha="right", fontsize=7)
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Accuracy")
    axes[1].bar(x, macro_f1, color="darkorange")
    axes[1].set_xticks(list(x), labels, rotation=35, ha="right", fontsize=7)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Macro F1")
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
