"""Download SIGMOD proxy-benchmark classification datasets (Chung et al., Table 3).

Run:
  uv run python scripts/data/download_proxy_benchmark_datasets.py --list
  uv run python scripts/data/download_proxy_benchmark_datasets.py --all
  uv run python scripts/data/download_proxy_benchmark_datasets.py --only spam_email,bbc_news

Artifacts: data/proxy_benchmark/<slug>/ (git-ignored). Mental health (SWMH) needs HF_TOKEN
in the environment or in a git-ignored ``.env`` at the repo root.
"""

from __future__ import annotations

import argparse
import json
import sys

from paretoscan.proxy_benchmark_datasets import (
    REGISTRY,
    TAG_PROXY_APPROXIMATION_PAPER,
    download_one,
    known_dataset_tags,
    list_datasets,
    load_repo_dotenv,
    refresh_olap_metadata,
    write_proxy_benchmark_metadata,
)


def main() -> None:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print registry and exit.")
    parser.add_argument(
        "--list-tags",
        action="store_true",
        help="Print known dataset tags and exit.",
    )
    parser.add_argument(
        "--tag",
        metavar="TAG",
        help=(f"With --list, only datasets with this tag (e.g. {TAG_PROXY_APPROXIMATION_PAPER})."),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download every dataset in the registry.",
    )
    parser.add_argument(
        "--only",
        metavar="SLUGS",
        help="Comma-separated slugs (see --list).",
    )
    parser.add_argument(
        "--skip",
        metavar="SLUGS",
        default="mental_health",
        help="Comma-separated slugs to skip with --all (default: mental_health).",
    )
    parser.add_argument(
        "--refresh-metadata",
        action="store_true",
        help="Rewrite manifest.json + data/proxy_benchmark/metadata.json from existing parquets.",
    )
    args = parser.parse_args()

    if args.refresh_metadata:
        if args.all:
            skip = {x.strip() for x in args.skip.split(",") if x.strip()}
            slugs = [s for s in REGISTRY if s not in skip]
        elif args.only:
            slugs = [s.strip() for s in args.only.split(",") if s.strip()]
        else:
            slugs = list(REGISTRY)
        unknown = [s for s in slugs if s not in REGISTRY]
        if unknown:
            parser.error(f"Unknown slug(s): {', '.join(unknown)}")
        refreshed = refresh_olap_metadata(slugs)
        print(f"Refreshed {len(refreshed)} dataset manifest(s).", flush=True)
        return

    if args.list_tags:
        for tag in known_dataset_tags():
            count = len(list_datasets(tag=tag))
            print(f"{tag} ({count} datasets)")
        return

    if args.list:
        for spec in list_datasets(tag=args.tag):
            tag_str = ",".join(spec.tags) if spec.tags else "-"
            print(f"{spec.slug:22} ~{spec.paper_rows or '?':>7} rows  [{tag_str}]  {spec.title}")
        return

    if args.all:
        skip = {x.strip() for x in args.skip.split(",") if x.strip()}
        slugs = [s for s in REGISTRY if s not in skip]
    elif args.only:
        slugs = [s.strip() for s in args.only.split(",") if s.strip()]
    else:
        parser.error("Pass --list, --all, or --only <slugs>")

    unknown = [s for s in slugs if s not in REGISTRY]
    if unknown:
        parser.error(f"Unknown slug(s): {', '.join(unknown)}")

    results: list[dict] = []
    failures: list[tuple[str, str]] = []
    for slug in slugs:
        print(f"=== {slug} ===", flush=True)
        try:
            meta = download_one(slug)
            rows = meta.get("rows") or meta.get("full_rows")
            print(json.dumps(meta, indent=2), flush=True)
            print(f"OK {slug}: rows={rows}", flush=True)
            results.append(meta)
        except Exception as exc:
            print(f"FAILED {slug}: {exc}", flush=True)
            failures.append((slug, str(exc)))

    print(f"\nDownloaded {len(results)}/{len(slugs)} datasets.", flush=True)
    if results:
        index_path = write_proxy_benchmark_metadata(results)
        print(f"Wrote OLAP index {index_path}", flush=True)
    if failures:
        for slug, message in failures:
            print(f"  - {slug}: {message}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
