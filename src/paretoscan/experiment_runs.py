"""Layout and registry for local benchmark experiment runs (Julia-1, TypeSafe AI, …)."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from paretoscan.strategy_registry import get_strategy

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_RUNS_ROOT = REPO_ROOT / "data" / "benchmark_runs"
RUNS_SUBDIR = "runs"
RESERVED_STRATEGY_ENTRIES = frozenset({RUNS_SUBDIR, "index.json"})


@dataclass(frozen=True, slots=True)
class JuliaZeroShotRunSpec:
    dataset_slug: str
    sample_size: int
    seed: int
    variant: str = "zero_shot"
    tag: str | None = None

    def run_id(self) -> str:
        size = "full" if self.sample_size == 0 else f"n{self.sample_size}"
        base = f"{self.dataset_slug}_{self.variant}_{size}_seed{self.seed}"
        if self.tag:
            return f"{base}_{slugify_tag(self.tag)}"
        return base


@dataclass(frozen=True, slots=True)
class JuliaCompareRunSpec:
    dataset_slug: str
    sample_size: int
    seed: int
    example_seed: int
    variant: str = "zero_vs_few_shot"
    tag: str | None = None

    def run_id(self) -> str:
        size = "full" if self.sample_size == 0 else f"n{self.sample_size}"
        base = f"{self.dataset_slug}_{self.variant}_{size}_seed{self.seed}_ex{self.example_seed}"
        if self.tag:
            return f"{base}_{slugify_tag(self.tag)}"
        return base


def slugify_tag(tag: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag.strip())
    return cleaned[:48] or "tag"


def strategy_dir(strategy: str) -> Path:
    return BENCHMARK_RUNS_ROOT / strategy


def runs_root(strategy: str) -> Path:
    return strategy_dir(strategy) / RUNS_SUBDIR


def run_directory(strategy: str, run_id: str) -> Path:
    return runs_root(strategy) / run_id


def reports_dir() -> Path:
    return BENCHMARK_RUNS_ROOT / "reports"


def logs_dir() -> Path:
    return BENCHMARK_RUNS_ROOT / "logs"


def rel_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def macro_f1_from_metrics(metrics: dict[str, Any]) -> float | None:
    if "julia_zero_shot" in metrics:
        value = metrics["julia_zero_shot"].get("f1_macro")
        return float(value) if value is not None else None
    report = metrics.get("classification_report") or {}
    macro = report.get("macro avg") or {}
    value = macro.get("f1-score")
    return float(value) if value is not None else None


def metrics_summary_row(
    metrics: dict[str, Any], manifest: dict[str, Any]
) -> dict[str, Any]:
    from paretoscan.benchmark_cost import cost_summary_from_metrics

    cost = cost_summary_from_metrics(metrics)
    base: dict[str, Any]
    if "julia_zero_shot" in metrics:
        zero = metrics["julia_zero_shot"]
        base = {
            "sample_size": manifest.get("sample_size"),
            "seed": manifest.get("seed"),
            "accuracy": zero.get("accuracy"),
            "macro_f1": zero.get("f1_macro"),
            "total_seconds": manifest.get("total_seconds"),
            "status": manifest.get("status"),
        }
    else:
        base = {
            "sample_size": metrics.get("sample_size"),
            "seed": metrics.get("seed"),
            "accuracy": metrics.get("accuracy"),
            "macro_f1": macro_f1_from_metrics(metrics),
            "total_seconds": metrics.get("total_seconds_including_model_load"),
            "status": manifest.get("status"),
        }
    base.update(cost)
    taxonomy = manifest.get("model_taxonomy") or metrics.get("model_taxonomy") or {}
    if taxonomy:
        base["model_family"] = taxonomy.get("family")
        base["model_product"] = taxonomy.get("product")
        base["model_vendor"] = taxonomy.get("vendor")
    return base


def _base_manifest(
    *,
    run_id: str,
    strategy: str,
    variant: str,
    dataset_slug: str,
    sample_size: int,
    seed: int,
    model_id: str,
    model_revision: str,
    data_source: Path,
    split: str,
    input_format: str,
    artifacts: dict[str, str],
    status: str = "running",
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    return {
        "run_id": run_id,
        "strategy": strategy,
        "variant": variant,
        "status": status,
        "engine": "local_cpu",
        "dataset_slug": dataset_slug,
        "split": split,
        "sample_size": sample_size,
        "seed": seed,
        "model_id": model_id,
        "model_revision": model_revision,
        "data_source": rel_repo_path(data_source),
        "input_format": input_format,
        "artifacts": artifacts,
        "started_at": now,
        "finished_at": None,
    }


def write_run_manifest(
    directory: Path,
    *,
    run_id: str,
    strategy: str,
    spec: JuliaZeroShotRunSpec,
    model_id: str,
    model_revision: str,
    data_source: Path,
    split: str,
    instructions: str,
    criteria: dict[str, str],
    input_format: str,
    save_predictions: bool = True,
    integration: str = "python_sem_filter",
    engine: str = "local_cpu",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = {"metrics": "metrics.json"}
    if save_predictions:
        artifacts["predictions"] = "predictions.csv"
    manifest = _base_manifest(
        run_id=run_id,
        strategy=strategy,
        variant=spec.variant,
        dataset_slug=spec.dataset_slug,
        sample_size=spec.sample_size,
        seed=spec.seed,
        model_id=model_id,
        model_revision=model_revision,
        data_source=data_source,
        split=split,
        input_format=input_format,
        artifacts=artifacts,
    )
    manifest["engine"] = engine
    manifest["integration"] = integration
    manifest["model_taxonomy"] = get_strategy(strategy).taxonomy_payload(
        model_id=model_id,
        model_revision=model_revision,
    )
    manifest["prompt"] = {"instructions": instructions, "criteria": criteria}
    if spec.tag:
        manifest["tag"] = spec.tag
    path = directory / "run.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def write_compare_run_manifest(
    directory: Path,
    *,
    run_id: str,
    strategy: str,
    spec: JuliaCompareRunSpec,
    model_id: str,
    model_revision: str,
    data_source: Path,
    split: str,
    instructions: str,
    criteria: dict[str, str],
    input_format: str,
    examples: list[dict[str, Any]],
    few_shot_instruction_suffix: str,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    manifest = _base_manifest(
        run_id=run_id,
        strategy=strategy,
        variant=spec.variant,
        dataset_slug=spec.dataset_slug,
        sample_size=spec.sample_size,
        seed=spec.seed,
        model_id=model_id,
        model_revision=model_revision,
        data_source=data_source,
        split=split,
        input_format=input_format,
        artifacts={
            "metrics": "metrics.json",
            "predictions": "predictions.csv",
            "comparison": "comparison.csv",
        },
    )
    manifest["integration"] = "python_sem_filter"
    manifest["example_seed"] = spec.example_seed
    manifest["prompt"] = {"instructions": instructions, "criteria": criteria}
    manifest["few_shot_instruction_suffix"] = few_shot_instruction_suffix
    manifest["few_shot_examples"] = examples
    if spec.tag:
        manifest["tag"] = spec.tag
    path = directory / "run.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def patch_run_manifest(directory: Path, **fields: Any) -> None:
    path = directory / "run.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(fields)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def finalize_run(directory: Path, *, status: str = "completed", **fields: Any) -> None:
    patch_run_manifest(
        directory,
        status=status,
        finished_at=datetime.now(UTC).isoformat(),
        **fields,
    )


def prepare_run_directory(
    strategy: str,
    run_id: str,
    *,
    overwrite: bool = False,
) -> Path:
    runs_root(strategy).mkdir(parents=True, exist_ok=True)
    directory = run_directory(strategy, run_id)
    if directory.exists() and any(directory.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Run already exists: {directory}. Pass overwrite=True or use --tag."
            )
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def iter_run_directories(strategy: str) -> list[Path]:
    root = runs_root(strategy)
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )


def migrate_flat_runs_into_subdir(strategy: str) -> list[str]:
    """Move legacy <strategy>/<run_id>/ dirs into <strategy>/runs/<run_id>/."""
    moved: list[str] = []
    root = strategy_dir(strategy)
    if not root.is_dir():
        return moved
    destination_root = runs_root(strategy)
    destination_root.mkdir(parents=True, exist_ok=True)
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in RESERVED_STRATEGY_ENTRIES:
            continue
        if child.name.startswith("_"):
            continue
        if not (child / "metrics.json").is_file() and not (child / "run.json").is_file():
            continue
        target = destination_root / child.name
        if target.exists():
            continue
        shutil.move(str(child), str(target))
        moved.append(child.name)
    return moved


def refresh_strategy_index(strategy: str) -> Path:
    migrate_flat_runs_into_subdir(strategy)
    entries: list[dict[str, Any]] = []
    for child in iter_run_directories(strategy):
        run_json = child / "run.json"
        metrics_json = child / "metrics.json"
        if not metrics_json.is_file():
            continue
        metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
        manifest = (
            json.loads(run_json.read_text(encoding="utf-8")) if run_json.is_file() else {}
        )
        summary = metrics_summary_row(metrics, manifest)
        entries.append(
            {
                "run_id": manifest.get("run_id", child.name),
                "path": rel_repo_path(child),
                "dataset_slug": manifest.get("dataset_slug"),
                "variant": manifest.get("variant"),
                "tag": manifest.get("tag"),
                **summary,
            }
        )
    index = {
        "strategy": strategy,
        "runs_root": rel_repo_path(runs_root(strategy)),
        "updated_at": datetime.now(UTC).isoformat(),
        "run_count": len(entries),
        "runs": entries,
    }
    index_path = strategy_dir(strategy) / "index.json"
    strategy_dir(strategy).mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    refresh_master_catalog()
    return index_path


def list_strategies() -> list[str]:
    if not BENCHMARK_RUNS_ROOT.is_dir():
        return []
    return sorted(
        path.name
        for path in BENCHMARK_RUNS_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith("_") and path.name not in {"reports", "logs"}
    )


def refresh_master_catalog() -> Path:
    BENCHMARK_RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    reports_dir().mkdir(parents=True, exist_ok=True)
    logs_dir().mkdir(parents=True, exist_ok=True)
    strategies: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    for name in list_strategies():
        index = load_strategy_index(name)
        runs = index.get("runs") or []
        strategies.append({"strategy": name, "run_count": len(runs)})
        for row in runs:
            all_runs.append({"strategy": name, **row})
    catalog = {
        "updated_at": datetime.now(UTC).isoformat(),
        "root": rel_repo_path(BENCHMARK_RUNS_ROOT),
        "strategies": strategies,
        "total_runs": len(all_runs),
        "runs": all_runs,
    }
    path = BENCHMARK_RUNS_ROOT / "catalog.json"
    path.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    return path


def export_catalog_csv(path: Path) -> Path:
    catalog_path = BENCHMARK_RUNS_ROOT / "catalog.json"
    if not catalog_path.is_file():
        refresh_master_catalog()
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    rows = catalog.get("runs") or []
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "strategy",
        "run_id",
        "model_family",
        "model_product",
        "model_vendor",
        "dataset_slug",
        "variant",
        "tag",
        "status",
        "sample_size",
        "seed",
        "accuracy",
        "macro_f1",
        "total_seconds",
        "api_cost_usd",
        "compute_cost_usd",
        "total_cost_usd",
        "api_cost_usd_per_row",
        "total_cost_usd_per_row",
        "path",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def load_strategy_index(strategy: str) -> dict[str, Any]:
    path = strategy_dir(strategy) / "index.json"
    if not path.is_file():
        return {"strategy": strategy, "runs": []}
    return json.loads(path.read_text(encoding="utf-8"))


def load_master_catalog() -> dict[str, Any]:
    path = BENCHMARK_RUNS_ROOT / "catalog.json"
    if not path.is_file():
        return {"strategies": [], "runs": [], "total_runs": 0}
    return json.loads(path.read_text(encoding="utf-8"))


def spec_from_eval_args(
    *,
    parquet_path: Path | None,
    sample_size: int,
    seed: int,
    tag: str | None = None,
) -> JuliaZeroShotRunSpec:
    if parquet_path is not None:
        slug = spec_from_parquet_path(parquet_path)
    else:
        slug = "amazon_polarity"
    return JuliaZeroShotRunSpec(
        dataset_slug=slug, sample_size=sample_size, seed=seed, tag=tag
    )


def spec_from_parquet_path(parquet_path: Path) -> str:
    manifest_path = parquet_path.parent / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "slug", "amazon_polarity"
        )
    return parquet_path.parent.name
