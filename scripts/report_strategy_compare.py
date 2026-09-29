"""Markdown summary + 2×2 compare chart for matched runs across strategies.

Run:
  uv run python scripts/report_strategy_compare.py \\
    --strategies julia-1 typesafe-ai contrastive-lm
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from paretoscan.experiment_runs import (
    REPO_ROOT,
    load_master_catalog,
    refresh_master_catalog,
    reports_dir,
    run_directory,
)

DEFAULT_STRATEGIES = ("julia-1", "typesafe-ai", "contrastive-lm")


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


def _load_metrics(strategy: str, run_id: str) -> dict:
    path = run_directory(strategy, run_id) / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_usd(value: float | None) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.6f}"
    return f"${value:.4f}"


def _write_markdown(
    path: Path,
    *,
    strategies: list[str],
    run_id: str,
    rows: dict[str, dict],
    metrics_by_strategy: dict[str, dict],
) -> None:
    first = rows[strategies[0]]
    n = first.get("sample_size")
    seed = first.get("seed")
    slug = first.get("dataset_slug") or "dataset"
    lines = [
        "# Strategy compare report",
        "",
        f"**Workload:** `{run_id}` ({slug}, n={n}, seed={seed})",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "",
        "## Summary",
        "",
        "| Strategy | Family | Product | Accuracy | Macro F1 | Wall (s) | API $ | Total $ |",
        "|----------|--------|---------|----------|----------|----------|-------|---------|",
    ]
    for strategy in strategies:
        cat = rows[strategy]
        metrics = metrics_by_strategy[strategy]
        cost = metrics.get("cost") or {}
        macro = metrics.get("classification_report", {}).get("macro avg", {}).get("f1-score")
        wall = metrics.get("total_seconds_including_model_load")
        family = cat.get("model_family") or (metrics.get("model_taxonomy") or {}).get("family")
        product = cat.get("model_product") or (metrics.get("model_taxonomy") or {}).get("product")
        lines.append(
            f"| `{strategy}` | {family} | {product} | "
            f"{cat.get('accuracy', 0):.4f} | {float(macro or 0):.4f} | "
            f"{float(wall or 0):.1f} | {_fmt_usd(cost.get('api_cost_usd'))} | "
            f"{_fmt_usd(cost.get('total_cost_usd'))} |"
        )
    lines.extend(["", "## Per-class F1", ""])
    for strategy in strategies:
        report = metrics_by_strategy[strategy].get("classification_report") or {}
        lines.append(f"### `{strategy}`")
        lines.append("")
        for label in ("bad", "good"):
            block = report.get(label) or {}
            lines.append(
                f"- **{label}:** F1={block.get('f1-score', 0):.4f}, "
                f"precision={block.get('precision', 0):.4f}, recall={block.get('recall', 0):.4f}"
            )
        matrix = metrics_by_strategy[strategy].get("confusion_matrix")
        order = metrics_by_strategy[strategy].get("confusion_matrix_order") or ["bad", "good"]
        if matrix:
            lines.append(f"- Confusion matrix (rows=actual {order}, cols=predicted): `{matrix}`")
        lines.append("")
    lines.extend(
        [
            "## Notes",
            "",
            "- **Julia-1:** local decision model; API cost imputed as $0.",
            "- **TypeSafe (Jev):** cloud System One; API cost from input tokens × "
            "`TYPESAFE_INPUT_USD_PER_MTOK`.",
            "- **Contrastive-LM:** local `clm-serve` + Qwen3-8B encoder; API cost $0; "
            "compute imputed from wall time × `COMPUTE_USD_PER_HOUR`.",
            "- Prompt (all strategies): instructions *Is the customer review good or bad?*; "
            "criteria good/bad with positive/negative review descriptions; state = "
            "`title + newline + review_body`.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=list(DEFAULT_STRATEGIES),
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Report this run_id only (must exist for every strategy).",
    )
    parser.add_argument("--skip-chart", action="store_true")
    args = parser.parse_args()
    strategies = args.strategies
    if len(strategies) < 2:
        raise SystemExit("Need at least two --strategies.")

    refresh_master_catalog()
    catalog = load_master_catalog()
    all_runs = catalog.get("runs") or []
    by_strategy = {name: _rows_by_run_id(name, all_runs) for name in strategies}
    common_ids = sorted(
        set.intersection(*[set(by_strategy[s].keys()) for s in strategies])
    )
    if not common_ids:
        raise SystemExit(
            "No shared run_id across strategies. Run each eval with the same --samples and --seed."
        )
    if args.run_id:
        if args.run_id not in common_ids:
            raise SystemExit(f"run_id {args.run_id!r} not in common set: {common_ids}")
        common_ids = [args.run_id]

    report_stem = f"compare_{'_vs_'.join(strategies)}_{common_ids[0]}"
    md_path = reports_dir() / f"{report_stem}.md"
    png_path = reports_dir() / f"{report_stem}.png"

    for run_id in common_ids:
        metrics_by = {s: _load_metrics(s, run_id) for s in strategies}
        cat_rows = {s: by_strategy[s][run_id] for s in strategies}
        out_md = md_path if len(common_ids) == 1 else reports_dir() / f"{report_stem}_{run_id}.md"
        _write_markdown(
            out_md,
            strategies=strategies,
            run_id=run_id,
            rows=cat_rows,
            metrics_by_strategy=metrics_by,
        )
        print(f"Wrote {out_md.relative_to(REPO_ROOT)}")

    if not args.skip_chart:
        plot_script = Path(__file__).resolve().parent / "plot_strategy_compare.py"
        cmd = [
            sys.executable,
            str(plot_script),
            "--strategies",
            *strategies,
            "--output",
            str(png_path if len(common_ids) == 1 else reports_dir() / f"{report_stem}.png"),
        ]
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)


if __name__ == "__main__":
    main()
