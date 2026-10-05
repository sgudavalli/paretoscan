"""Classify a greeting with Julia-1 on CPU (standalone request; no Kanban task).

Run: uv run python scripts/demos/julia_hello_world.py
Optional input: uv run python scripts/demos/julia_hello_world.py "Goodbye!"
Requires Julia-1 weights in git-ignored data/Julia-1 (see julia_filter.model_dir error text).
Source: https://huggingface.co/SupersonicLabs/Julia-1
"""

import sys

from paretoscan.julia_filter import sem_filter


def main() -> None:
    """Download the checkpoint, classify the input, and print the decision."""
    text = " ".join(sys.argv[1:]) or "Hello, world!"
    decision = sem_filter(
        state=text,
        instructions="What is the intent of this message?",
        criteria={
            "greeting": "Saying hello or greeting someone",
            "farewell": "Saying goodbye or ending a conversation",
            "question": "Asking a question or requesting information",
        },
    )
    print(f"Input: {text}")
    print(f"Decision: {decision}")


if __name__ == "__main__":
    main()
