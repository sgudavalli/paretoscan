"""OLAP test catalog (S0, S1, …) per dataset — paretoscan-olap-v1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from paretoscan.benchmark_workloads import BenchmarkWorkload, workload_for_slug
from paretoscan.proxy_benchmark_datasets import WORKLOAD_SPEC_ID, olap_warehouse_table_slugs

_CATALOG_PATH = Path(__file__).with_name("olap_test_catalog.json")


@dataclass(frozen=True, slots=True)
class OlapTestDefinition:
    test_id: str
    title: str
    description: str
    uses_semantic_predicate: bool


@dataclass(frozen=True, slots=True)
class OlapS1Backend:
    key: str
    engines: tuple[str, ...]
    in_sql: bool
    classifier: str


@dataclass(frozen=True, slots=True)
class OlapDatasetTests:
    slug: str
    tests: tuple[str, ...]
    s1_unavailable_reason: str | None = None
    s1_backends: tuple[OlapS1Backend, ...] = ()


@lru_cache(maxsize=1)
def _catalog_raw() -> dict[str, Any]:
    return json.loads(_CATALOG_PATH.read_text(encoding="utf-8"))


def workload_spec_id() -> str:
    raw = _catalog_raw()
    return str(raw.get("workload_spec_id", WORKLOAD_SPEC_ID))


def normalize_strategy_name(cli_strategy: str) -> str:
    return cli_strategy


def test_definition(test_id: str) -> OlapTestDefinition:
    block = _catalog_raw()["tests"].get(test_id)
    if not block:
        raise KeyError(f"Unknown OLAP test id {test_id!r}")
    return OlapTestDefinition(
        test_id=test_id,
        title=str(block["title"]),
        description=str(block["description"]),
        uses_semantic_predicate=bool(block.get("uses_semantic_predicate", False)),
    )


def dataset_tests(slug: str) -> OlapDatasetTests:
    if slug not in olap_warehouse_table_slugs():
        raise KeyError(f"Unknown warehouse dataset slug {slug!r}")

    raw = _catalog_raw()
    defaults = raw.get("dataset_defaults", {})
    default_tests = tuple(str(t) for t in defaults.get("tests", ("s0",)))

    entry = raw.get("datasets", {}).get(slug, {})
    tests = tuple(str(t) for t in entry.get("tests", default_tests))

    s1_reason = entry.get("s1_unavailable_reason")
    backends: list[OlapS1Backend] = []
    s1_block = entry.get("s1") or {}
    for key, spec in (s1_block.get("backends") or {}).items():
        engines = tuple(str(e) for e in spec.get("engines", ()))
        backends.append(
            OlapS1Backend(
                key=str(key),
                engines=engines,
                in_sql=bool(spec.get("in_sql", False)),
                classifier=str(spec.get("classifier", "")),
            )
        )

    return OlapDatasetTests(
        slug=slug,
        tests=tests,
        s1_unavailable_reason=str(s1_reason) if s1_reason else None,
        s1_backends=tuple(backends),
    )


def dataset_supports_test(slug: str, test_id: str) -> bool:
    return test_id in dataset_tests(slug).tests


def require_dataset_test(slug: str, test_id: str) -> None:
    profile = dataset_tests(slug)
    if test_id not in profile.tests:
        if test_id == "s1" and profile.s1_unavailable_reason:
            raise ValueError(f"S1 not defined for {slug!r}: {profile.s1_unavailable_reason}")
        raise ValueError(
            f"Test {test_id!r} not enabled for dataset {slug!r}. "
            f"Enabled: {', '.join(profile.tests)}"
        )


def semantic_workload(slug: str, test_id: str) -> BenchmarkWorkload:
    require_dataset_test(slug, test_id)
    entry = _catalog_raw()["datasets"].get(slug, {})
    block = entry.get(test_id) or entry.get("s1") or {}
    workload_slug = str(block.get("workload_slug", slug))
    return workload_for_slug(workload_slug)


def s1_workload(slug: str) -> BenchmarkWorkload:
    return semantic_workload(slug, "s1")


def s1_engine_exclusion_reason(slug: str, engine: str) -> str | None:
    entry = _catalog_raw().get("datasets", {}).get(slug, {})
    s1_block = entry.get("s1") or {}
    exclusions = s1_block.get("s1_engine_exclusions") or {}
    raw = exclusions.get(engine)
    return str(raw) if raw else None


def s1_backend_for_engine(slug: str, engine: str) -> OlapS1Backend:
    excluded = s1_engine_exclusion_reason(slug, engine)
    if excluded:
        raise ValueError(f"S1 not available on {engine!r} for {slug!r}: {excluded}")
    profile = dataset_tests(slug)
    for backend in profile.s1_backends:
        if engine in backend.engines:
            return backend
    raise ValueError(
        f"No S1 backend for engine {engine!r} on dataset {slug!r}. "
        f"Configured: {[b.key for b in profile.s1_backends]}"
    )


def list_catalog_lines() -> list[str]:
    lines: list[str] = []
    for slug in olap_warehouse_table_slugs():
        profile = dataset_tests(slug)
        flags = list(profile.tests)
        if profile.s1_unavailable_reason and "s1" not in profile.tests:
            flags.append(f"(s1: {profile.s1_unavailable_reason})")
        lines.append(f"{slug}  tests={','.join(profile.tests)}")
    return lines


def s1_dataset_slugs() -> tuple[str, ...]:
    """Warehouse slugs with catalog S1 (native in-engine AI SQL)."""
    return tuple(s for s in olap_warehouse_table_slugs() if dataset_supports_test(s, "s1"))
