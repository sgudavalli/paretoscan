"""Registry metadata for proxy-benchmark dataset mirrors."""

from paretoscan.proxy_benchmark_datasets import (
    REGISTRY,
    TAG_PROXY_APPROXIMATION_PAPER,
    known_dataset_tags,
    list_datasets,
)


def test_all_registry_datasets_tagged_proxy_approximation_paper() -> None:
    assert len(REGISTRY) >= 1
    for spec in REGISTRY.values():
        assert TAG_PROXY_APPROXIMATION_PAPER in spec.tags


def test_list_datasets_by_tag() -> None:
    tagged = list_datasets(tag=TAG_PROXY_APPROXIMATION_PAPER)
    assert len(tagged) == len(REGISTRY)
    assert TAG_PROXY_APPROXIMATION_PAPER in known_dataset_tags()
