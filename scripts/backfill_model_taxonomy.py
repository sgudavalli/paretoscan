"""Add ``model_taxonomy`` to existing run.json and metrics.json from the strategy registry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paretoscan.experiment_runs import (
    iter_run_directories,
    list_strategies,
    patch_run_manifest,
    refresh_master_catalog,
    refresh_strategy_index,
)
from paretoscan.strategy_registry import get_strategy


def _taxonomy_for_run(strategy: str, metrics: dict, manifest: dict) -> dict:
    defn = get_strategy(strategy)
    model_id = manifest.get("model_id") or metrics.get("model")
    model_revision = manifest.get("model_revision") or metrics.get("model_revision")
    resolved = manifest.get("resolved_model") or metrics.get("resolved_model")
    return defn.taxonomy_payload(
        model_id=str(model_id) if model_id else None,
        model_revision=str(model_revision) if model_revision else None,
        resolved_model=str(resolved) if resolved else None,
    )


def backfill_run(directory: Path, strategy: str) -> bool:
    metrics_path = directory / "metrics.json"
    run_path = directory / "run.json"
    if not metrics_path.is_file():
        return False
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = (
        json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    )
    taxonomy = _taxonomy_for_run(strategy, metrics, manifest)
    existing = metrics.get("model_taxonomy") or {}
    same_product = (
        existing.get("family") == taxonomy["family"]
        and existing.get("product") == taxonomy["product"]
    )
    if same_product and run_path.is_file() and manifest.get("model_taxonomy") == taxonomy:
        return False
    metrics["model_taxonomy"] = taxonomy
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if run_path.is_file():
        patch_run_manifest(directory, model_taxonomy=taxonomy)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default=None)
    args = parser.parse_args()
    names = [args.strategy] if args.strategy else list_strategies()
    updated = 0
    for name in names:
        try:
            get_strategy(name)
        except KeyError as exc:
            print(f"Skip {name}: {exc}", flush=True)
            continue
        for directory in iter_run_directories(name):
            if backfill_run(directory, name):
                updated += 1
                print(f"Updated {directory.name} ({name})", flush=True)
        refresh_strategy_index(name)
    refresh_master_catalog()
    print(f"Backfilled taxonomy on {updated} run(s).", flush=True)


if __name__ == "__main__":
    main()
