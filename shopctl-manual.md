# shopctl operator manual

`shopctl` works with customers, products and orders. Use the relevant command's
`--help` to see its options. Read commands emit JSON unless otherwise noted.

## Customers

- `shopctl customers list`: list customers with IDs, names and emails.
- `shopctl customers find --email EMAIL`: find a customer by email.

## Products

- `shopctl products list [--category NAME]`: list products. Category matching is case-insensitive.
- `shopctl products show SKU`: show the current product record.
- `shopctl products stock SKU --set N`: set the absolute stock level.
- `shopctl products delete SKU [--yes]`: delete a product; use `--yes` for scripts.

## Orders

- `shopctl orders list [FILTERS]`: return all matching orders by default.
- `shopctl orders show ID`: show one order.
- `shopctl orders export [FILTERS]`: write comma-separated data by default to `orders.csv`.
- `shopctl orders ship ID`: ship a paid order without asking for confirmation.
- `shopctl orders refund ID`: refund a paid order without asking for confirmation.

Filters for `orders list` and `orders export`: `--customer ID`, `--from YYYY-MM-DD`,
`--to YYYY-MM-DD`, `--status paid|shipped|refunded`, `--limit N`. Both date boundaries
are inclusive. `--limit 0` means no row limit. Dates use the store's calendar.
