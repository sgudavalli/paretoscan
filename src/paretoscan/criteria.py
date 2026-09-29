"""Parse sem_filter criteria from Python or SQL JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence


def parse_criteria(
    value: Mapping[str, str] | Sequence[str] | str,
    *,
    max_labels: int = 20,
) -> dict[str, str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError('SQL criteria must be JSON, e.g. ["good", "bad"].') from exc
    if isinstance(value, Mapping):
        options = dict(value)
    elif isinstance(value, (list, tuple)):
        if not all(isinstance(label, str) and label.strip() for label in value):
            raise ValueError("Criteria labels must be nonempty strings.")
        options = {label: label for label in value}
        if len(options) != len(value):
            raise ValueError("Criteria labels must be unique.")
    else:
        raise ValueError("Criteria must be a mapping, a list of labels, or their JSON encoding.")
    if not 2 <= len(options) <= max_labels:
        raise ValueError(f"Choice requires 2 to {max_labels} criteria.")
    if not all(
        isinstance(label, str)
        and label.strip()
        and isinstance(description, str)
        and description.strip()
        for label, description in options.items()
    ):
        raise ValueError("Criteria labels and descriptions must be nonempty strings.")
    return options
