"""Cost helpers for benchmark metrics."""

from paretoscan.benchmark_cost import (
    imputed_compute_cost_usd,
    jev_api_cost_usd,
    run_cost_block,
)


def test_jev_api_cost() -> None:
    assert jev_api_cost_usd(0) == 0.0
    assert jev_api_cost_usd(1_000_000) == 0.042


def test_run_cost_block_julia_shape() -> None:
    block = run_cost_block(wall_seconds=3600.0, sample_size=100, api_input_tokens=0)
    assert block["api_cost_usd"] == 0.0
    assert block["compute_cost_usd"] == 0.05
    assert block["total_cost_usd"] == 0.05
    assert block["api_cost_usd_per_row"] == 0.0
    assert block["total_cost_usd_per_row"] == 0.0005


def test_run_cost_block_jev_includes_api() -> None:
    block = run_cost_block(wall_seconds=10.0, sample_size=200, api_input_tokens=82766)
    assert block["api_cost_usd"] > 0
    assert block["compute_cost_usd"] > 0
    assert abs(
        block["total_cost_usd"] - (block["api_cost_usd"] + block["compute_cost_usd"])
    ) < 1e-6


def test_imputed_compute_zero_seconds() -> None:
    assert imputed_compute_cost_usd(0.0, usd_per_hour=10.0) == 0.0
