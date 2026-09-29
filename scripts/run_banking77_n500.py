"""Run n=500 seed=42 banking77 pilots for strategies that support 77-way labels.

Julia-1 and CLM engine cap at 20 choice labels; this script runs TypeSafe, proxy-lr,
LM Studio, and contrastive-lm (CLM accepts 77 in practice when criteria limit is raised).

  uv run python scripts/run_banking77_n500.py
  uv run python scripts/run_banking77_n500.py --skip-train
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARQUET = REPO / "data/proxy_benchmark/banking77/data.parquet"
SAMPLES = 500
SEED = 42


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-typesafe", action="store_true")
    parser.add_argument("--skip-proxy", action="store_true")
    parser.add_argument("--skip-clm", action="store_true")
    parser.add_argument("--skip-lm", action="store_true")
    args = parser.parse_args()
    if not PARQUET.is_file():
        _run(
            [
                "uv",
                "run",
                "python",
                "scripts/download_proxy_benchmark_datasets.py",
                "--only",
                "banking77",
            ]
        )
    if not args.skip_train:
        _run(
            [
                "uv",
                "run",
                "python",
                "scripts/train_proxy_lr.py",
                "--parquet",
                str(PARQUET),
                "--train-samples",
                "10000",
                "--train-seed",
                "123",
                "--eval-samples",
                str(SAMPLES),
                "--eval-seed",
                str(SEED),
                "--overwrite",
            ]
        )
    if not args.skip_typesafe:
        _run(
            [
                "uv",
                "run",
                "python",
                "scripts/evaluate_typesafe.py",
                "--parquet",
                str(PARQUET),
                "--samples",
                str(SAMPLES),
                "--seed",
                str(SEED),
                "--overwrite",
            ]
        )
    if not args.skip_proxy:
        _run(
            [
                "uv",
                "run",
                "python",
                "scripts/evaluate_proxy_lr.py",
                "--parquet",
                str(PARQUET),
                "--samples",
                str(SAMPLES),
                "--seed",
                str(SEED),
                "--overwrite",
            ]
        )
    if not args.skip_clm:
        _run(
            [
                "uv",
                "run",
                "--with",
                "contrastive-lm",
                "python",
                "scripts/evaluate_clm.py",
                "--parquet",
                str(PARQUET),
                "--samples",
                str(SAMPLES),
                "--seed",
                str(SEED),
                "--overwrite",
            ]
        )
    if not args.skip_lm:
        _run(
            [
                "uv",
                "run",
                "python",
                "scripts/evaluate_lm_studio.py",
                "--parquet",
                str(PARQUET),
                "--samples",
                str(SAMPLES),
                "--seed",
                str(SEED),
                "--overwrite",
            ]
        )
    _run(
        [
            "uv",
            "run",
            "python",
            "scripts/report_strategy_compare.py",
            "--strategies",
            "typesafe-ai",
            "contrastive-lm",
            "proxy-lr",
            "lm-studio-qwen",
            "--run-id",
            f"banking77_zero_shot_n{SAMPLES}_seed{SEED}",
        ]
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc
