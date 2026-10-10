"""Benchmark strategy registry: model family, product, and vendor per run folder.

Add a row here when you introduce a new strategy under ``data/benchmark_runs/<key>/``.
Eval scripts should use ``get_strategy(key)`` so ``run.json`` and ``metrics.json`` record taxonomy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

ModelFamily = Literal["system_one", "decision_model"]

MODEL_FAMILY_LABELS: dict[ModelFamily, str] = {
    "system_one": "System One model",
    "decision_model": "Decision model",
}


@dataclass(frozen=True, slots=True)
class StrategyDefinition:
    """One entry in the benchmark strategy catalog."""

    key: str
    model_family: ModelFamily
    product: str
    vendor: str
    default_model_id: str
    default_model_revision: str
    description: str = ""

    def taxonomy_payload(
        self,
        *,
        model_id: str | None = None,
        model_revision: str | None = None,
        resolved_model: str | None = None,
    ) -> dict[str, Any]:
        block: dict[str, Any] = {
            "strategy_key": self.key,
            "family": self.model_family,
            "family_label": MODEL_FAMILY_LABELS[self.model_family],
            "product": self.product,
            "vendor": self.vendor,
            "model_id": model_id or self.default_model_id,
            "model_revision": model_revision or self.default_model_revision,
        }
        if resolved_model:
            block["resolved_model"] = resolved_model
        return block


STRATEGY_REGISTRY: dict[str, StrategyDefinition] = {
    "julia-1": StrategyDefinition(
        key="julia-1",
        model_family="decision_model",
        product="Julia-1",
        vendor="SupersonicLabs",
        default_model_id="SupersonicLabs/Julia-1",
        default_model_revision="a85b127321d580d65176c89ced8273f305745d85",
        description="Local CPU discrete-choice classifier (HF weights).",
    ),
    "typesafe-ai": StrategyDefinition(
        key="typesafe-ai",
        model_family="system_one",
        product="Jev",
        vendor="TypeSafe AI",
        default_model_id="jev-latest",
        default_model_revision="api",
        description="TypeSafe System One API (Choice/Noul/Score via typesafe-sdk).",
    ),
    "contrastive-lm": StrategyDefinition(
        key="contrastive-lm",
        model_family="system_one",
        product="CLM-v0.1-8B",
        vendor="Contrastive-LM",
        default_model_id="CLM_v0.1-8B",
        default_model_revision="v0.1",
        description="Local CLM heads via clm-serve + Qwen3-8B encoder (4096-d embeddings).",
    ),
    "proxy-lr": StrategyDefinition(
        key="proxy-lr",
        model_family="decision_model",
        product="LR on embeddings",
        vendor="ParetoScan local",
        default_model_id="sentence-transformers/all-MiniLM-L6-v2",
        default_model_revision="logistic_regression",
        description="Proxy approximation: sentence embeddings + sklearn logistic regression.",
    ),
    "lm-studio-qwen": StrategyDefinition(
        key="lm-studio-qwen",
        model_family="decision_model",
        product="Qwen (chat)",
        vendor="LM Studio",
        default_model_id="qwen/qwen3-8b",
        default_model_revision="chat_zero_shot",
        description="Naive per-row LLM via LM Studio OpenAI chat/completions API.",
    ),
    "olap-bigquery": StrategyDefinition(
        key="olap-bigquery",
        model_family="decision_model",
        product="BigQuery",
        vendor="Google",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP benchmarks against existing BigQuery tables (paretoscan-olap-v1).",
    ),
    "olap-snowflake": StrategyDefinition(
        key="olap-snowflake",
        model_family="decision_model",
        product="Snowflake",
        vendor="Snowflake",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP S0 benchmarks against existing Snowflake tables (paretoscan-olap-v1).",
    ),
    "olap-redshift": StrategyDefinition(
        key="olap-redshift",
        model_family="decision_model",
        product="Redshift",
        vendor="AWS",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP S0 benchmarks against existing Redshift tables (paretoscan-olap-v1).",
    ),
    "olap-databricks": StrategyDefinition(
        key="olap-databricks",
        model_family="decision_model",
        product="Databricks SQL",
        vendor="Databricks",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP S0 benchmarks against existing Databricks tables (paretoscan-olap-v1).",
    ),
    "olap-clickhouse": StrategyDefinition(
        key="olap-clickhouse",
        model_family="decision_model",
        product="ClickHouse",
        vendor="ClickHouse",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP S0 benchmarks against ClickHouse Cloud tables (paretoscan-olap-v1).",
    ),
    "olap-clickhouse-local": StrategyDefinition(
        key="olap-clickhouse-local",
        model_family="decision_model",
        product="ClickHouse (local)",
        vendor="ClickHouse",
        default_model_id="n/a",
        default_model_revision="olap",
        description="OLAP benchmarks against self-hosted ClickHouse (e.g. Mac Studio).",
    ),
}


def get_strategy(key: str) -> StrategyDefinition:
    try:
        return STRATEGY_REGISTRY[key]
    except KeyError as exc:
        known = ", ".join(sorted(STRATEGY_REGISTRY))
        raise KeyError(
            f"Unknown strategy {key!r}. Register it in strategy_registry.py. Known: {known}"
        ) from exc


def list_registered_strategies() -> list[str]:
    return sorted(STRATEGY_REGISTRY)
