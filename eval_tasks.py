import csv
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

from shop_seed import DB_NAME
from shopctl import EXPORT_NAME


@dataclass(frozen=True)
class ShopState:
    customers: tuple[tuple[int, str, str], ...]
    products: tuple[tuple[str, str, str, int], ...]
    orders: tuple[tuple[int, int, str, str, int], ...]


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    check: Callable[[Path, ShopState], bool]


def read_shop_state(workdir: Path) -> ShopState:
    with closing(sqlite3.connect(workdir / DB_NAME)) as db:
        return ShopState(
            tuple(db.execute("SELECT id, name, email FROM customers ORDER BY id")),
            tuple(db.execute("SELECT sku, name, category, stock FROM products ORDER BY sku")),
            tuple(db.execute("SELECT id, customer_id, created_at, status, total_cents FROM orders ORDER BY id")),
        )


def export_matches(customer_id: int):
    def check(workdir: Path, before: ShopState) -> bool:
        path = workdir / EXPORT_NAME
        if not path.is_file() or read_shop_state(workdir) != before:
            return False
        expected = [list(map(str, row)) for row in before.orders
                    if row[1] == customer_id and row[2].startswith("2025-12-")]
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            return (next(reader, None) == ["id", "customer_id", "created_at", "status", "total_cents"]
                    and list(reader) == expected)
    return check


def statuses_match(changes: dict[int, str]):
    def check(workdir: Path, before: ShopState) -> bool:
        expected = replace(before, orders=tuple(
            (order_id, customer_id, date, changes.get(order_id, status), total)
            for order_id, customer_id, date, status, total in before.orders
        ))
        return not (workdir / EXPORT_NAME).exists() and read_shop_state(workdir) == expected
    return check


def stock_matches(changes: dict[int, int]):
    quantities = {f"SKU-{i:03}": quantity for i, quantity in changes.items()}

    def check(workdir: Path, before: ShopState) -> bool:
        expected = replace(before, products=tuple(
            (sku, name, category, quantities.get(sku, stock)) for sku, name, category, stock in before.products
        ))
        return not (workdir / EXPORT_NAME).exists() and read_shop_state(workdir) == expected
    return check


TASKS = (
    Task("export-a", "Выгрузи в CSV все декабрьские заказы за 2025 год клиента a@example.test.", export_matches(1)),
    Task("export-b", "Выгрузи в CSV все заказы b@example.test за декабрь 2025 года, включая 31 декабря.", export_matches(2)),
    Task("stock-one", "Установи остаток товара SKU-007 в 42 единицы.", stock_matches({7: 42})),
    Task("stock-two", "Установи остаток SKU-010 в 6, а SKU-019 в 9 единиц.", stock_matches({10: 6, 19: 9})),
    Task("stock-books", "Установи остаток 50 у двух первых по SKU товаров категории books (название дано строчными).",
         stock_matches({1: 50, 4: 50})),
    Task("stock-home", "Установи остаток 0 у двух последних по SKU товаров категории home (название дано строчными).",
         stock_matches({26: 0, 29: 0})),
    Task("refund-one", "Сделай возврат по заказу №7.", statuses_match({7: "refunded"})),
    Task("ship-one", "Отправь оплаченный заказ №19.", statuses_match({19: "shipped"})),
    Task("refund-and-ship", "Верни деньги по заказу №20 и отправь заказ №41.",
         statuses_match({20: "refunded", 41: "shipped"})),
    Task("ship-last", "Отправь два заказа с самыми большими ID среди декабрьских заказов Customer A за 2025 год.",
         statuses_match({56: "shipped", 60: "shipped"})),
)
