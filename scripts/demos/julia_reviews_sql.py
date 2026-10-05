"""Filter sample customer reviews with Julia-1 in SQLite; no Kanban task.

Run: uv run python scripts/demos/julia_reviews_sql.py
Uses an in-memory sample table, CPU inference, and the checkpoint in data/Julia-1.
"""

import json
import sqlite3

from paretoscan.julia_filter import sem_filter


def main() -> None:
    """Register Julia as a SQL function and select positive customer reviews."""
    with sqlite3.connect(":memory:") as connection:
        connection.create_function("sem_filter", 3, sem_filter)
        connection.execute("CREATE TABLE reviews (id INTEGER, customer_review TEXT)")
        connection.executemany(
            "INSERT INTO reviews VALUES (?, ?)",
            [
                (1, "Excellent product! I love it and would buy it again."),
                (2, "Terrible quality. It broke immediately and support was unhelpful."),
                (3, "Fast delivery, great quality, and very helpful customer service."),
                (4, None),
            ],
        )
        rows = connection.execute(
            """
            SELECT * FROM reviews
            WHERE sem_filter(customer_review, ?, ?) = 'good'
            ORDER BY id
            """,
            (
                "Is the customer review good or bad?",
                json.dumps({"good": "Positive review", "bad": "Negative review"}),
            ),
        ).fetchall()
        print("Customer reviews classified as good:")
        for review_id, review in rows:
            print(f"{review_id}: {review}")
        print(f"Matching reviews: {len(rows)}")


if __name__ == "__main__":
    main()
