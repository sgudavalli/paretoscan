"""Example-conditioned Julia inference, without changing model weights."""

from collections.abc import Mapping, Sequence

from paretoscan.julia_filter import _criteria, sem_filter


def sem_filter_few_shot(
    state: str | None,
    instructions: str,
    criteria: Mapping[str, str] | Sequence[str] | str,
    examples: Sequence[tuple[str, str]],
) -> str | None:
    """Classify a target using labeled (text, label) examples in the context.

    Examples should come from training data, never the evaluation rows.
    Strict encoding remains enabled; oversized input raises instead of truncating.
    """
    if state is None:
        return None
    if not isinstance(state, str):
        raise TypeError("state must be text or None.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("instructions must be nonempty text.")
    options = _criteria(criteria)
    if not examples:
        raise ValueError("Provide at least one labeled example.")
    sections = ["Labeled examples:"]
    for index, (text, label) in enumerate(examples, 1):
        if not isinstance(text, str) or not text.strip() or label not in options:
            raise ValueError("Each example needs nonempty text and a label from criteria.")
        sections.append(f"Example {index}:\n{text}\nLabel: {label}")
    sections.append(f"Review to classify:\n{state}")
    return sem_filter(
        "\n\n".join(sections),
        instructions + " Use the labeled examples as guidance. Classify only the review "
        "under 'Review to classify', not the examples.",
        options,
    )
