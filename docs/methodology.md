# Data construction and leakage controls

## Target

For each item and calendar month, the outcome is the sum of `sales_bottles`
for transactions classified as category `1022200`. Negative lines remain in
the sum. Products are ranked by net bottles, then net dollars and item number
for deterministic ties.

## Identity and panels

`item_no` is the operational product identifier, but names, category, pack and
bottle volume can change. The audit reports each kind of change. The primary
table is an observed item-month table. A second balanced table spans each
item's first through last observed month and marks inserted rows with
`is_observed = false`; those rows are zeros for recorded procurement, not an
assertion that latent consumer demand was zero.

## Price

`sales_dollars / sales_bottles` is evaluated only when bottles are non-zero,
both fields are present, and signs are consistent. It is compared with
`state_bottle_retail`, because sales dollars represent the amount charged to
the retailer. It does **not** recover `state_bottle_cost`. Returns with both
negative bottles and dollars yield a positive unit price and are evaluated
separately. Zero-bottle lines and implausible/non-finite ratios are excluded.

## Forecast-origin features

The November 2026 snapshot uses observations through 2026-10 only. Candidate
items are products ordered at least once in the trailing six months. Features
include lagged net bottles/ranks/shares, rolling volume, price level/change,
store breadth, recency, history length, product attributes and calendar month.
No November 2026 transaction or catalog state first observed after the cutoff
is used.

## Future evaluation

Use rolling-origin validation. Recommended first split: train 2022-01 through
2024-12, validate monthly origins in 2025, test rolling origins in 2026-01
through 2026-10, then refit through October for the November forecast. Compare
against last-month Top-10 and trailing-3-month volume baselines. Report
Precision@10 and NDCG@10; retain rank correlation and Top-10 turnover as
diagnostics.

