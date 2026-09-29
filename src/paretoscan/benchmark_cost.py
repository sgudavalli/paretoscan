"""Reproducible API and imputed compute cost for benchmark runs."""

from __future__ import annotations

import os
from typing import Any

from paretoscan.proxy_benchmark_datasets import load_repo_dotenv

# TypeSafe direct API list price (input only); verify at https://docs.typesafe.ai/models
DEFAULT_TYPESAFE_INPUT_USD_PER_MTOK = 0.042
# Imputed local machine cost while the eval script runs (override for your hardware/cloud).
DEFAULT_COMPUTE_USD_PER_HOUR = 0.05


def typesafe_input_usd_per_mtok() -> float:
    load_repo_dotenv()
    raw = os.environ.get("TYPESAFE_INPUT_USD_PER_MTOK", "").strip()
    if raw:
        return float(raw)
    return DEFAULT_TYPESAFE_INPUT_USD_PER_MTOK


def compute_usd_per_hour() -> float:
    load_repo_dotenv()
    raw = os.environ.get("COMPUTE_USD_PER_HOUR", "").strip()
    if raw:
        return float(raw)
    return DEFAULT_COMPUTE_USD_PER_HOUR


def jev_api_cost_usd(input_tokens: int) -> float:
    if input_tokens <= 0:
        return 0.0
    rate = typesafe_input_usd_per_mtok()
    return input_tokens * rate / 1_000_000


def imputed_compute_cost_usd(wall_seconds: float, *, usd_per_hour: float | None = None) -> float:
    if wall_seconds <= 0:
        return 0.0
    rate = compute_usd_per_hour() if usd_per_hour is None else usd_per_hour
    return wall_seconds * rate / 3600


def run_cost_block(
    *,
    wall_seconds: float,
    sample_size: int,
    api_input_tokens: int = 0,
) -> dict[str, Any]:
    """Build the ``cost`` object stored in metrics.json."""
    api = jev_api_cost_usd(api_input_tokens)
    compute = imputed_compute_cost_usd(wall_seconds)
    total = api + compute
    rows = sample_size if sample_size > 0 else 1
    return {
        "api_cost_usd": round(api, 8),
        "compute_cost_usd": round(compute, 8),
        "total_cost_usd": round(total, 8),
        "api_cost_usd_per_row": round(api / rows, 10),
        "total_cost_usd_per_row": round(total / rows, 10),
        "pricing": {
            "typesafe_input_usd_per_mtok": typesafe_input_usd_per_mtok(),
            "typesafe_input_tokens_billed": api_input_tokens,
            "compute_usd_per_hour": compute_usd_per_hour(),
            "wall_seconds": wall_seconds,
            "notes": (
                "api_cost_usd is $0 for local Julia-1; Jev uses input tokens only "
                "(output tokens are not billed on the direct API). "
                "compute_cost_usd imputes local wall time × compute_usd_per_hour."
            ),
        },
    }


def cost_summary_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Extract or derive cost columns for catalog rows."""
    block = metrics.get("cost")
    if isinstance(block, dict) and block.get("total_cost_usd") is not None:
        return {
            "api_cost_usd": block.get("api_cost_usd"),
            "compute_cost_usd": block.get("compute_cost_usd"),
            "total_cost_usd": block.get("total_cost_usd"),
            "api_cost_usd_per_row": block.get("api_cost_usd_per_row"),
            "total_cost_usd_per_row": block.get("total_cost_usd_per_row"),
        }
    usage = metrics.get("typesafe_usage") or {}
    seconds = metrics.get("total_seconds_including_model_load")
    sample_size = int(metrics.get("sample_size") or 0)
    if seconds is None and not usage.get("input_tokens"):
        return {}
    derived = run_cost_block(
        wall_seconds=float(seconds or 0),
        sample_size=sample_size,
        api_input_tokens=int(usage.get("input_tokens") or 0),
    )
    return {
        "api_cost_usd": derived["api_cost_usd"],
        "compute_cost_usd": derived["compute_cost_usd"],
        "total_cost_usd": derived["total_cost_usd"],
        "api_cost_usd_per_row": derived["api_cost_usd_per_row"],
        "total_cost_usd_per_row": derived["total_cost_usd_per_row"],
    }
