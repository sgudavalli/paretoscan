"""Side-by-side cost and quality charts for matched benchmark runs."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt

from paretoscan.experiment_runs import (
    load_master_catalog,
    refresh_master_catalog,
    reports_dir,
)

DEFAULT_STRATEGIES = ("julia-1", "typesafe-ai")
STRATEGY_COLORS = {
    "julia-1": "#2e6da4",
    "typesafe-ai": "#7b4f9e",
    "contrastive-lm": "#c45c26",
    "proxy-lr": "#3a8a5b",
    "lm-studio-qwen": "#5c6bc0",
}


def _rows_by_run_id(strategy: str, runs: list[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in runs:
        if row.get("strategy") != strategy:
            continue
        if row.get("accuracy") is None:
            continue
        run_id = row.get("run_id")
        if run_id:
            out[str(run_id)] = row
    return out


def _workload_label(row: dict) -> str:
    n = row.get("sample_size")
    seed = row.get("seed")
    slug = row.get("dataset_slug") or "dataset"
    if n == 0 or n is None:
        size = "full"
    else:
        size = f"n={n}"
    return f"{slug}\n{size}, seed {seed}"


def _grouped_bars(
    ax: plt.Axes,
    *,
    strategies: list[str],
    by_strategy: dict[str, dict[str, dict]],
    common_ids: list[str],
    metric_key: str,
    labels: list[str],
    title: str,
    ylabel: str,
    value_fmt: str,
    ylim_top: float | None = None,
) -> None:
    n_groups = len(common_ids)
    n_strategies = len(strategies)
    bar_width = 0.8 / n_strategies
    x_centers = list(range(n_groups))

    for strat_idx, strategy in enumerate(strategies):
        offset = (strat_idx - (n_strategies - 1) / 2) * bar_width
        positions = [x + offset for x in x_centers]
        values = []
        for run_id in common_ids:
            row = by_strategy[strategy][run_id]
            value = row.get(metric_key)
            if value is None and metric_key == "macro_f1":
                value = 0.0
            values.append(float(value) if value is not None else 0.0)
        color = STRATEGY_COLORS.get(strategy, f"C{strat_idx}")
        bars = ax.bar(
            positions,
            values,
            width=bar_width * 0.95,
            label=strategy,
            color=color,
        )
        ax.bar_label(bars, fmt=value_fmt, fontsize=7, padding=2)

    ax.set_xticks(x_centers, labels, fontsize=8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim_top is not None:
        ax.set_ylim(0, ylim_top)
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(DEFAULT_STRATEGIES),
        help="Strategies to compare (default: julia-1 typesafe-ai).",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    strategies = args.strategies
    if len(strategies) < 2:
        raise SystemExit("Need at least two --strategies to compare.")

    refresh_master_catalog()
    catalog = load_master_catalog()
    all_runs = catalog.get("runs") or []

    by_strategy = {name: _rows_by_run_id(name, all_runs) for name in strategies}
    common_ids = sorted(
        set.intersection(*[set(by_strategy[s].keys()) for s in strategies])
    )
    if not common_ids:
        missing = {s: len(by_strategy[s]) for s in strategies}
        raise SystemExit(
            "No runs share the same run_id across all strategies. "
            f"Runs per strategy: {missing}. "
            "Run the same --samples and --seed on each eval script first."
        )

    if args.output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        slug = "_vs_".join(s.replace("/", "-") for s in strategies)
        args.output = reports_dir() / f"compare_{slug}_{stamp}.png"

    workload_labels = [
        _workload_label(by_strategy[strategies[0]][run_id]) for run_id in common_ids
    ]

    figure, axes = plt.subplots(2, 2, figsize=(max(9, len(common_ids) * 2.4), 7))
    panels = [
        (axes[0, 0], "accuracy", "Accuracy", "Accuracy", "%.3f", 1.05),
        (axes[0, 1], "macro_f1", "Macro F1", "Macro F1", "%.3f", 1.05),
        (axes[1, 0], "api_cost_usd", "USD", "API cost (USD)", "$%.4f", None),
        (axes[1, 1], "total_cost_usd", "USD", "Total cost (USD)", "$%.4f", None),
    ]
    for ax, metric_key, ylabel, title, fmt, ylim in panels:
        _grouped_bars(
            ax,
            strategies=strategies,
            by_strategy=by_strategy,
            common_ids=common_ids,
            metric_key=metric_key,
            labels=workload_labels,
            title=title,
            ylabel=ylabel,
            value_fmt=fmt,
            ylim_top=ylim,
        )

    short_ids = ", ".join(common_ids[:3]) + ("…" if len(common_ids) > 3 else "")
    figure.suptitle(
        "Matched workloads: "
        + " vs ".join(strategies)
        + f"\n(run_id: {short_ids}; total = API + imputed local compute)",
        fontsize=10,
    )
    axes[0, 0].legend(loc="upper right", fontsize=8)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print(f"Compared {len(common_ids)} workload(s): {', '.join(common_ids)}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
