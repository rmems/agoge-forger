"""Replay the completed-orders lesson using only invented rows and SQLite."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

PROTOTYPE = """
SELECT c.customer_id, COUNT(o.order_id)
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.status = 'completed'
GROUP BY c.customer_id
ORDER BY c.customer_id
"""

REPAIRED = """
SELECT c.customer_id, COUNT(o.order_id)
FROM customers AS c
LEFT JOIN orders AS o
    ON o.customer_id = c.customer_id AND o.status = 'completed'
GROUP BY c.customer_id
ORDER BY c.customer_id
"""


def reference(customers, orders):
    """Count completed orders directly from the input records."""
    counts = Counter(customer for _, customer, status in orders if status == "completed")
    return [(customer, counts[customer]) for customer in sorted(customers)]


def check_case(customers, orders, expected):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE customers (customer_id INTEGER PRIMARY KEY);
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                status TEXT NOT NULL
            );
        """)
        db.executemany("INSERT INTO customers VALUES (?)", [(customer,) for customer in customers])
        db.executemany("INSERT INTO orders VALUES (?, ?, ?)", orders)
        prototype = db.execute(PROTOTYPE).fetchall()
        repaired = db.execute(REPAIRED).fetchall()

    oracle = reference(customers, orders)
    if repaired != oracle or oracle != expected:
        raise SystemExit(f"Expected {expected}, got repaired={repaired}, reference={oracle}")
    return {"prototype": prototype, "repaired": repaired, "reference": oracle}


def main():
    orders = [(10, 1, "completed"), (11, 1, "completed"), (12, 1, "canceled")]
    practice = check_case([1, 2], orders, [(1, 2), (2, 0)])
    held_back = check_case([1, 2, 3], [*orders, (13, 3, "canceled")], [(1, 2), (2, 0), (3, 0)])
    print(json.dumps({"practice": practice, "held_back": held_back}))


if __name__ == "__main__":
    main()
