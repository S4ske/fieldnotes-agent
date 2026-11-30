import sqlite3
from contextlib import closing
from pathlib import Path

DB_NAME = "shop.sqlite3"


def seed(workdir: Path) -> None:
    with closing(sqlite3.connect(workdir / DB_NAME)) as db, db:
        db.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL);
            CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT NOT NULL,
                                   category TEXT NOT NULL, stock INTEGER NOT NULL);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers,
                                 created_at TEXT NOT NULL, status TEXT NOT NULL, total_cents INTEGER NOT NULL);
        """)
        db.executemany("INSERT INTO customers VALUES (?, ?, ?)", (
            (i, f"Customer {chr(64 + i)}", f"{chr(96 + i)}@example.test") for i in range(1, 21)
        ))
        db.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", (
            (f"SKU-{i:03}", f"Product {i}", ("Books", "Home", "Toys")[(i - 1) % 3], i + 10)
            for i in range(1, 31)
        ))
        db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", (
            (i, customer_id(i), order_date(i), "paid" if i <= 120 else "shipped", 1250 + i * 40)
            for i in range(1, 151)
        ))


def customer_id(i: int) -> int:
    if i in (1, 2):
        return 1
    if i <= 120:
        return i % 4 + 1
    return i % 16 + 5


def order_date(i: int) -> str:
    if i <= 60:
        day = 31 if i >= 57 else (i - 1) % 30 + 1
        return f"2025-12-{day:02}"
    if i <= 120:
        return f"2025-11-{(i - 61) % 30 + 1:02}"
    return f"2026-01-{i - 120:02}"
