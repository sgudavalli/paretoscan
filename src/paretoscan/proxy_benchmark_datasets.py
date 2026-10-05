"""Download helpers for SIGMOD-style AI.IF classification benchmarks (Chung et al.).

Sources are public Hugging Face datasets or Kaggle API zip downloads (no Kaggle CLI
required for the mirrors we use). Artifacts land under ``data/proxy_benchmark/<slug>/``.
"""

from __future__ import annotations

import csv
import io
import json
import os
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets, load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data" / "proxy_benchmark"

# OLAP benchmark row identity (parquet + warehouse tables).
WORKLOAD_SPEC_ID = "paretoscan-olap-v1"

_SPAM_EMAIL_WAREHOUSE_TABLES = (
    {"warehouse_table": "spam_email_test_1115", "parquet": "test_1115.parquet"},
    {"warehouse_table": "spam_email_full", "parquet": "full.parquet"},
    {"warehouse_table": "spam_email_replicated_100k", "parquet": "replicated_100k.parquet"},
)

# Provenance tags for ``DatasetSpec.tags`` (benchmark suites, papers, etc.).
TAG_PROXY_APPROXIMATION_PAPER = "proxy_approximation_paper"
_PROXY_APPROXIMATION_PAPER_TAGS = (TAG_PROXY_APPROXIMATION_PAPER,)

KAGGLE_DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/{ref}"

_dotenv_loaded = False


def load_repo_dotenv() -> None:
    """Load ``.env`` from the repo root into ``os.environ`` (existing vars win)."""
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ[key] = value


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    slug: str
    title: str
    paper_rows: int | None
    source: str
    download: Callable[[Path], dict[str, Any]]
    tags: tuple[str, ...] = ()


def _table_with_row_id(table: pa.Table) -> pa.Table:
    """First column ``row_id``: 0..num_rows-1 in table order (paretoscan-olap-v1)."""
    n = table.num_rows
    row_id = pa.array(range(n), type=pa.int64())
    if "row_id" in table.column_names:
        without = table.drop(["row_id"])
        return without.add_column(0, pa.field("row_id", pa.int64()), row_id)
    return table.add_column(0, pa.field("row_id", pa.int64()), row_id)


def _write_parquet(rows: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = _table_with_row_id(pa.Table.from_pylist(list(rows)))
    pq.write_table(table, path)
    return table.num_rows


def _hf_dataset_to_arrow_table(dataset: Dataset) -> pa.Table:
    """Arrow table from a materialized Hugging Face ``Dataset`` (datasets 5.x)."""
    to_arrow = getattr(dataset, "to_arrow", None)
    if callable(to_arrow):
        return to_arrow()
    data = getattr(dataset, "data", None)
    if data is not None and hasattr(data, "table"):
        return data.table
    raise TypeError(
        f"Cannot export {type(dataset).__name__} to Arrow (use a non-streaming Dataset)"
    )


def _save_hf_dataset(
    dataset: Dataset,
    out_dir: Path,
    *,
    filename: str = "data.parquet",
) -> dict[str, Any]:
    path = out_dir / filename
    out_dir.mkdir(parents=True, exist_ok=True)
    table = _table_with_row_id(_hf_dataset_to_arrow_table(dataset))
    pq.write_table(table, path)
    return {"path": str(path), "rows": table.num_rows}


def _kaggle_zip_bytes(ref: str) -> bytes:
    url = KAGGLE_DATASET_URL.format(ref=ref)
    request = urllib.request.Request(url, headers={"User-Agent": "paretoscan/0.1"})
    with urllib.request.urlopen(request, timeout=600) as response:
        payload = response.read()
    if payload[:1] == b"{":
        body = json.loads(payload.decode("utf-8", errors="replace"))
        message = body.get("message", payload[:200])
        raise RuntimeError(f"Kaggle download failed for {ref}: {message}")
    return payload


def _download_kaggle_csv(ref: str, member_suffix: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(io.BytesIO(_kaggle_zip_bytes(ref))) as archive:
        member = next(name for name in archive.namelist() if name.endswith(member_suffix))
        text = io.TextIOWrapper(archive.open(member), encoding="utf-8", errors="replace")
        return list(csv.DictReader(text))


def _hf_token() -> str | None:
    load_repo_dotenv()
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def download_spam_email(out_dir: Path) -> dict[str, Any]:
    """Kaggle jackksoncsie spam emails; paper evaluates on a 1,115-row test split."""
    rows = _download_kaggle_csv("jackksoncsie/spam-email-dataset", "emails.csv")
    full_path = out_dir / "full.parquet"
    count = _write_parquet(
        [{"text": row["text"], "label": int(row["spam"])} for row in rows],
        full_path,
    )
    test_size = 1115
    if count < test_size:
        raise RuntimeError(f"Expected at least {test_size} spam emails, got {count}")
    test_rows = rows[-test_size:]
    test_path = out_dir / "test_1115.parquet"
    _write_parquet(
        [{"text": row["text"], "label": int(row["spam"])} for row in test_rows],
        test_path,
    )
    replicated = []
    target = 100_000
    idx = 0
    while len(replicated) < target:
        row = test_rows[idx % len(test_rows)]
        replicated.append(
            {
                "text": row["text"],
                "label": int(row["spam"]),
                "replicate_id": len(replicated),
                "source_row": idx % len(test_rows),
            }
        )
        idx += 1
    rep_path = out_dir / "replicated_100k.parquet"
    _write_parquet(replicated, rep_path)
    return {
        "full_rows": count,
        "test_1115": str(test_path),
        "replicated_100k": str(rep_path),
        "note": "Paper Table 2 uses the 1,115-email test split; 100K is cyclic replication.",
    }


def download_amazon_reviews_10k(out_dir: Path) -> dict[str, Any]:
    dataset = load_dataset("vectroid-ai/amazon-reviews-10K", split="train")
    return _save_hf_dataset(dataset, out_dir)


def download_bbc_news(out_dir: Path) -> dict[str, Any]:
    dataset = concatenate_datasets(
        [
            load_dataset("SetFit/bbc-news", split="train"),
            load_dataset("SetFit/bbc-news", split="test"),
        ]
    )
    return _save_hf_dataset(dataset, out_dir)


def download_imdb(out_dir: Path) -> dict[str, Any]:
    dataset = concatenate_datasets(
        [
            load_dataset("stanfordnlp/imdb", split="train"),
            load_dataset("stanfordnlp/imdb", split="test"),
            load_dataset("stanfordnlp/imdb", split="unsupervised"),
        ]
    )
    return _save_hf_dataset(dataset, out_dir)


def download_amazon_polarity(out_dir: Path) -> dict[str, Any]:
    dataset = load_dataset("fancyzhx/amazon_polarity", split="test")
    return _save_hf_dataset(dataset, out_dir)


def download_mental_health(out_dir: Path) -> dict[str, Any]:
    token = _hf_token()
    if not token:
        raise RuntimeError(
            "AIMH/SWMH is gated on Hugging Face. Set HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) "
            "and accept the dataset terms at https://huggingface.co/datasets/AIMH/SWMH"
        )
    dataset = load_dataset("AIMH/SWMH", token=token, split="train")
    return _save_hf_dataset(dataset, out_dir)


def download_tweet_sentiment(out_dir: Path) -> dict[str, Any]:
    dataset = concatenate_datasets(
        [
            load_dataset("mteb/tweet_sentiment_extraction", split="train"),
            load_dataset("mteb/tweet_sentiment_extraction", split="test"),
        ]
    )
    return _save_hf_dataset(dataset, out_dir)


def download_emotion(out_dir: Path) -> dict[str, Any]:
    dataset = load_dataset("dair-ai/emotion", split="train")
    return _save_hf_dataset(dataset, out_dir)


def download_banking77(out_dir: Path) -> dict[str, Any]:
    train = load_dataset("gtfintechlab/banking77", split="train")
    dataset = concatenate_datasets([train, load_dataset("gtfintechlab/banking77", split="test")])
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(train.features["label"].names)
    (out_dir / "labels.json").write_text(json.dumps(names, indent=2) + "\n", encoding="utf-8")
    return _save_hf_dataset(dataset, out_dir)


def download_toxic_conversations(out_dir: Path) -> dict[str, Any]:
    dataset = load_dataset("SetFit/toxic_conversations", split="train[:52138]")
    return _save_hf_dataset(dataset, out_dir)


def download_fever(out_dir: Path) -> dict[str, Any]:
    raw = load_dataset("lucadiliello/fever", split="dev")

    def to_row(example: dict[str, Any]) -> dict[str, Any]:
        evidence = example.get("evidence") or []
        if isinstance(evidence, list):
            evidence_text = "\n".join(evidence)
        else:
            evidence_text = str(evidence)
        label = int(example["label"])
        return {
            "claim": example["claim"],
            "evidence": evidence_text,
            "label": label,
            "supported": label == 0,
        }

    filtered = raw.filter(lambda row: row["label"] in (0, 1))
    mapped = filtered.map(to_row, remove_columns=filtered.column_names)
    return _save_hf_dataset(mapped, out_dir)


REGISTRY: dict[str, DatasetSpec] = {
    spec.slug: spec
    for spec in (
        DatasetSpec(
            "spam_email",
            "Kaggle SPAM email (jackksoncsie)",
            1115,
            "https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset",
            download_spam_email,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "amazon_reviews_10k",
            "Amazon Reviews 10k (binary)",
            10_000,
            "https://huggingface.co/datasets/vectroid-ai/amazon-reviews-10K",
            download_amazon_reviews_10k,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "bbc_news",
            "BBC News (5 categories)",
            2_225,
            "https://huggingface.co/datasets/SetFit/bbc-news",
            download_bbc_news,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "imdb",
            "IMDB Movie Reviews",
            99_000,
            "https://huggingface.co/datasets/stanfordnlp/imdb",
            download_imdb,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "amazon_polarity",
            "Amazon Polarity (test split)",
            400_000,
            "https://huggingface.co/datasets/fancyzhx/amazon_polarity",
            download_amazon_polarity,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "mental_health",
            "Mental Health / SWMH (Ji et al.)",
            51_600,
            "https://huggingface.co/datasets/AIMH/SWMH",
            download_mental_health,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "tweet_sentiment",
            "Tweet Sentiment (~31K)",
            31_000,
            "https://huggingface.co/datasets/mteb/tweet_sentiment_extraction",
            download_tweet_sentiment,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "emotion",
            "Emotion / CARER-style 6-way (dair-ai/emotion train)",
            16_000,
            "https://huggingface.co/datasets/dair-ai/emotion",
            download_emotion,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "banking77",
            "Banking77 intents",
            13_083,
            "https://huggingface.co/datasets/gtfintechlab/banking77",
            download_banking77,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "toxic_conversations",
            "Toxic Conversations (52K-row slice)",
            52_000,
            "https://huggingface.co/datasets/SetFit/toxic_conversations",
            download_toxic_conversations,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
        DatasetSpec(
            "fever",
            "FEVER claim support (SUPPORTS vs REFUTES)",
            6_600,
            "https://huggingface.co/datasets/lucadiliello/fever",
            download_fever,
            _PROXY_APPROXIMATION_PAPER_TAGS,
        ),
    )
}


def _parquet_artifacts_in_dir(out_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for path in sorted(out_dir.glob("*.parquet")):
        file_meta = pq.ParquetFile(path).metadata
        names = list(pq.read_schema(path).names)
        rows = file_meta.num_rows
        artifacts.append(
            {
                "relative_path": path.name,
                "rows": rows,
                "columns": names,
                "row_id": {
                    "column": "row_id",
                    "in_parquet": bool(names and names[0] == "row_id"),
                    "min": 0 if rows else None,
                    "max": rows - 1 if rows else None,
                },
            }
        )
    return artifacts


def attach_olap_row_id_metadata(meta: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Add workload_spec, row_id contract, and parquet_artifacts to a dataset manifest."""
    artifacts = _parquet_artifacts_in_dir(out_dir)
    slug = meta.get("slug", out_dir.name)
    meta["workload_spec"] = WORKLOAD_SPEC_ID
    meta["warehouse_table"] = slug
    from paretoscan.olap_reads import read_contract_metadata

    meta["row_id"] = {
        "column": "row_id",
        "dtype": "int64",
        "in_parquet": True,
        "semantics": (
            "Zero-based index in single-file parquet read order; "
            "OLAP loads must preserve values (no ROW_NUMBER in warehouse SQL)."
        ),
    }
    meta["olap_read_contract"] = read_contract_metadata()
    meta["parquet_artifacts"] = artifacts
    if slug == "spam_email":
        meta["warehouse_tables"] = list(_SPAM_EMAIL_WAREHOUSE_TABLES)
        meta.pop("warehouse_table", None)
    primary = next((a for a in artifacts if a["relative_path"] == "data.parquet"), None)
    if primary is not None:
        meta.setdefault("rows", primary["rows"])
    redshift_variant = out_dir / "data_redshift.parquet"
    if redshift_variant.is_file():
        rs_meta = pq.ParquetFile(redshift_variant).metadata
        rs_names = list(pq.read_schema(redshift_variant).names)
        meta["redshift_parquet"] = {
            "relative_path": "data_redshift.parquet",
            "rows": rs_meta.num_rows,
            "columns": rs_names,
            "row_id": {
                "column": "row_id",
                "in_parquet": bool(rs_names and rs_names[0] == "row_id"),
            },
            "note": "Redshift COPY for amazon_reviews_10k only; same row_id as data.parquet.",
        }
    return meta


def write_proxy_benchmark_metadata(downloaded: list[dict[str, Any]]) -> Path:
    """Repo-wide OLAP feed index: ``data/proxy_benchmark/metadata.json``."""
    path = DATA_ROOT / "metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets: dict[str, Any] = {}
    for meta in downloaded:
        slug = meta["slug"]
        entry: dict[str, Any] = {
            "manifest": f"{slug}/manifest.json",
            "workload_spec": meta.get("workload_spec", WORKLOAD_SPEC_ID),
            "row_id": meta.get("row_id"),
            "parquet_artifacts": meta.get("parquet_artifacts"),
        }
        if meta.get("warehouse_tables"):
            entry["warehouse_tables"] = meta["warehouse_tables"]
        else:
            entry["warehouse_table"] = meta.get("warehouse_table", slug)
        if meta.get("redshift_parquet"):
            entry["redshift_parquet"] = meta["redshift_parquet"]
        entry["rows"] = meta.get("rows") or meta.get("full_rows")
        datasets[slug] = entry
    payload = {
        "workload_spec": WORKLOAD_SPEC_ID,
        "s3_prefix": "paretoscan/proxy_benchmark/",
        "row_id": {
            "column": "row_id",
            "dtype": "int64",
            "in_parquet": True,
            "warehouse": "First column on every loaded OLAP table; values copied from parquet.",
        },
        "datasets": datasets,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def refresh_olap_metadata(slugs: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Rewrite manifest.json (+ repo metadata.json) from on-disk parquets (no HF re-download)."""
    targets = list(slugs) if slugs is not None else list(REGISTRY)
    refreshed: list[dict[str, Any]] = []
    for slug in targets:
        if slug not in REGISTRY:
            raise KeyError(f"Unknown dataset slug: {slug}")
        spec = REGISTRY[slug]
        out_dir = DATA_ROOT / slug
        manifest_path = out_dir / "manifest.json"
        if manifest_path.is_file():
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            meta = {
                "slug": slug,
                "title": spec.title,
                "paper_rows": spec.paper_rows,
                "source": spec.source,
                "tags": list(spec.tags),
                "output_dir": str(out_dir),
            }
        meta["slug"] = slug
        meta = attach_olap_row_id_metadata(meta, out_dir)
        manifest_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        refreshed.append(meta)
    if refreshed:
        write_proxy_benchmark_metadata(refreshed)
    return refreshed


def download_one(slug: str, base_dir: Path | None = None) -> dict[str, Any]:
    if slug not in REGISTRY:
        raise KeyError(f"Unknown dataset slug: {slug}")
    spec = REGISTRY[slug]
    out_dir = (base_dir or DATA_ROOT) / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = spec.download(out_dir)
    meta.update(
        {
            "slug": slug,
            "title": spec.title,
            "paper_rows": spec.paper_rows,
            "source": spec.source,
            "tags": list(spec.tags),
            "output_dir": str(out_dir),
        }
    )
    meta = attach_olap_row_id_metadata(meta, out_dir)
    manifest = out_dir / "manifest.json"
    manifest.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def olap_warehouse_table_slugs() -> tuple[str, ...]:
    """BQ/warehouse table ids: registry slugs plus spam_email variant tables."""
    slugs = set(REGISTRY)
    for entry in _SPAM_EMAIL_WAREHOUSE_TABLES:
        slugs.add(entry["warehouse_table"])
    return tuple(sorted(slugs))


def parquet_path_for_olap_slug(slug: str) -> Path:
    for entry in _SPAM_EMAIL_WAREHOUSE_TABLES:
        if entry["warehouse_table"] == slug:
            return DATA_ROOT / "spam_email" / entry["parquet"]
    return DATA_ROOT / slug / "data.parquet"


def list_datasets(*, tag: str | None = None) -> list[DatasetSpec]:
    specs = list(REGISTRY.values())
    if tag is None:
        return specs
    return [spec for spec in specs if tag in spec.tags]


def known_dataset_tags() -> tuple[str, ...]:
    tags: set[str] = set()
    for spec in REGISTRY.values():
        tags.update(spec.tags)
    return tuple(sorted(tags))
