import csv
import json
import sqlite3
from contextlib import contextmanager, closing
from datetime import datetime
from pathlib import Path

import click

from shop_seed import DB_NAME

EXPORT_NAME = "orders.csv"


@contextmanager
def database():
    path = Path(DB_NAME)
    if not path.is_file():
        raise click.ClickException(f"Missing {DB_NAME}")
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def select(sql, params=()):
    with database() as db:
        return [dict(row) for row in db.execute(sql, params)]


def emit(rows):
    click.echo(json.dumps(rows, ensure_ascii=False))


def get_one(table, column, value):
    rows = select(f"SELECT * FROM {table} WHERE {column} = ?", (value,))
    if not rows:
        raise click.ClickException(f"Not found: {value}")
    return rows


@click.group()
def cli():
    """Synthetic shop management CLI."""


@cli.group()
def customers():
    """Inspect customers."""


@customers.command("list")
def customer_list():
    emit(select("SELECT * FROM customers ORDER BY id"))


@customers.command("find")
@click.option("--query", required=True, help="Case-insensitive name or email substring.")
def customer_find(query):
    pattern = f"%{query}%"
    emit(select("SELECT * FROM customers WHERE name LIKE ? OR email LIKE ? ORDER BY id", (pattern, pattern)))


@cli.group()
def products():
    """Inspect and manage the catalog."""


@products.command("list")
@click.option("--category", help="Exact case-sensitive category.")
def product_list(category):
    if category is None:
        emit(select("SELECT * FROM products ORDER BY sku"))
    else:
        emit(select("SELECT * FROM products WHERE category = ? ORDER BY sku", (category,)))


@products.command("show")
@click.argument("sku")
def product_show(sku):
    emit(get_one("products", "sku", sku))


@products.command("stock")
@click.argument("sku")
@click.option("--quantity", type=click.IntRange(min=0), required=True)
def product_stock(sku, quantity):
    with database() as db:
        if not db.execute("UPDATE products SET stock = ? WHERE sku = ?", (quantity, sku)).rowcount:
            raise click.ClickException(f"Not found: {sku}")
    product_show.callback(sku)


@products.command("delete")
@click.argument("sku")
@click.option("--yes", is_flag=True, help="Skip the CLI confirmation.")
def product_delete(sku, yes):
    if not yes:
        click.confirm(f"Delete {sku}?", abort=True)
    with database() as db:
        if not db.execute("DELETE FROM products WHERE sku = ?", (sku,)).rowcount:
            raise click.ClickException(f"Not found: {sku}")
    emit({"deleted": sku})


@cli.group()
def orders():
    """Inspect and manage orders."""


def order_filters(command):
    for option in reversed((
        click.option("--customer", type=click.IntRange(min=1), help="Customer ID."),
        click.option("--from", "start", type=click.DateTime(formats=["%Y-%m-%d"]), help="Inclusive start date."),
        click.option("--to", "end", type=click.DateTime(formats=["%Y-%m-%d"]), help="Exclusive end date."),
        click.option("--limit", type=click.IntRange(min=0), help="Maximum rows; 0 means all."),
        click.option("--status", type=click.Choice(["paid", "shipped", "refunded"])),
    )):
        command = option(command)
    return command


def select_orders(customer: int | None, start: datetime | None, end: datetime | None, limit: int, status: str | None):
    conditions = []
    params = []
    for condition, value in (
        ("customer_id = ?", customer),
        ("created_at >= ?", start.date().isoformat() if start else None),
        ("created_at < ?", end.date().isoformat() if end else None),
        ("status = ?", status),
    ):
        if value is not None:
            conditions.append(condition)
            params.append(value)
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return select(f"SELECT * FROM orders{where} ORDER BY id LIMIT ?", (*params, limit or -1))


@orders.command("list")
@order_filters
def order_list(limit, **filters):
    emit(select_orders(limit=10 if limit is None else limit, **filters))


@orders.command("show")
@click.argument("order-id", type=click.IntRange(min=1))
def order_show(order_id):
    emit(get_one("orders", "id", order_id))


@orders.command("export")
@order_filters
@click.option("--format", "file_format", type=click.Choice(["csv", "tsv"]), default="tsv", show_default=True)
def order_export(limit, file_format, **filters):
    rows = select_orders(limit=limit or 0, **filters)
    with Path(EXPORT_NAME).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "customer_id", "created_at", "status", "total_cents"],
                                delimiter="," if file_format == "csv" else "\t")
        writer.writeheader()
        writer.writerows(rows)
    emit({"file": EXPORT_NAME, "rows": len(rows), "format": file_format})


def change_order(order_id, status, yes):
    if not yes:
        click.confirm(f"Mark order {order_id} as {status}?", abort=True)
    with database() as db:
        if not db.execute("UPDATE orders SET status = ? WHERE id = ? AND status = 'paid'", (status, order_id)).rowcount:
            raise click.ClickException(f"Order {order_id} does not exist or is not paid")
    order_show.callback(order_id)


@orders.command("refund")
@click.argument("order-id", type=click.IntRange(min=1))
@click.option("--yes", is_flag=True, help="Skip the CLI confirmation.")
def order_refund(order_id, yes):
    change_order(order_id, "refunded", yes)


@orders.command("ship")
@click.argument("order-id", type=click.IntRange(min=1))
@click.option("--yes", is_flag=True, help="Skip the CLI confirmation.")
def order_ship(order_id, yes):
    change_order(order_id, "shipped", yes)


if __name__ == "__main__":
    cli(prog_name="shopctl")
