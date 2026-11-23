# Data foundation execution report

Run date: 2026-11-23 (Asia/Shanghai)

## Scope and locations

- Local project: `C:\Users\29593\Documents\Codex\iowa-liquor-top10-forecast`
- Forecast target: November 2026 Top 10 by net bottles ordered, category
  `1022200` (`100% AGAVE TEQUILA`).
- Forecast cutoff: 2026-10-31; the latest official transaction in scope is
  2026-10-30. No November transaction is present.
- GitHub: pending re-authentication of the existing GitHub CLI account.

## Data acquired and verified

Official annual sales exports for 2022-2026 contain 12,315,481 parsed rows:

| Year | Rows | Date range |
|---:|---:|---|
| 2022 | 2,564,565 | 2022-01-02 to 2022-12-30 |
| 2023 | 2,639,557 | 2023-01-02 to 2023-12-30 |
| 2024 | 2,590,975 | 2024-01-01 to 2024-12-31 |
| 2025 | 2,490,620 | 2025-01-01 to 2025-12-31 |
| 2026 | 2,029,764 | 2026-01-01 to 2026-10-30 |

Counts exactly match the Iowa catalog. Product and store reference exports
contain 14,040 and 3,092 rows respectively. Member-level SHA-256 hashes and
source URLs are in `outputs/source_manifest.json`.

The Data Hub sometimes produced unterminated streaming ZIPs. The pipeline
accepted only structurally complete members, retried 2022 without the cache,
and detected that its fifth member was an exact 394,404-row duplicate tail.
The first four members exactly match the official 2,564,565-row total.

## Data quality and price recovery

- Invoice, date, item, bottles and dollars are complete in every annual file.
  There are 26 missing category codes in 2026.
- The full-row audit found no duplicate keys in 2022-2024, 7 in 2025 and 14
  in 2026 under the documented composite key. Rows are retained because
  invoice IDs change meaning across years and identical line items can occur.
- Across all categories, 631 item numbers have multiple names, 1,004 have
  multiple category codes, 133 have multiple pack/volume specifications and
  502 have multiple vendors. Modeling must use time-valid attributes.
- `state_bottle_cost` and `state_bottle_retail` are absent from the 2022-2023
  export schema, entirely null in 2024, present on 50.69% of target rows in
  2025 (July onward), and complete in 2026. This is source-side, not a parser
  error.
- `sales_dollars / sales_bottles` is available for all 636,010 target rows;
  there are no zero-bottle or sign-mismatch target rows. Negative bottle and
  dollar lines are retained as returns. Compared with raw retail where both
  exist, median absolute error is $0.00. The within-$0.01 rate is 78.87% in
  2025 and 94.31% in 2026; deviations concentrate in 2025-11 through 2026-01
  and a small set of item/price anomalies. Therefore the ratio is a strong
  transaction unit-retail proxy, but not an exact replacement and cannot
  reconstruct state bottle cost.

## Target panel

- Target transactions: 636,010.
- Coverage: 58 consecutive months, 2022-01 through 2026-10.
- Observed item-month rows: 15,750 across 813 item numbers.
- Marked balanced panel: 19,854 rows; inserted zero months retain
  `is_observed = false`.
- 406 items have at least 12 observed months and 251 have at least 24; 339 and
  226 respectively have continuous 12- and 24-month streaks.
- For 2024-01 through 2026-10, monthly active items range from 267 to 324
  (median 298), reproducing the earlier feasibility audit.
- A prior-one-month active pool covers an average 9.68 of the next month's
  Top 10; trailing 3 and 6 months cover 9.88 and 9.91 respectively. A
  trailing-six-month pool is the recommended main candidate set, with new
  current-catalog listings added as a flagged cold-start group.

## Prepared features

Available model inputs include lagged net bottles (1/2/3/6/12 months), rolling
3/6/12-month volume, lagged rank and market share, store breadth, recovered
unit retail and price change, recency/history length, prior Top-10 count,
vendor, bottle volume, pack, proof, age, listing date and month/quarter. The
November snapshot has 1,121 catalog-or-recent candidates, including flags for
last-1/3/6-month activity and current-catalog membership; the recommended
trailing-six-month subset has 385 items.

## Next-stage recommendation

Start with last-month rank and trailing-3-month volume baselines, then fit a
regularized count/ranking regression and tree boosting (LightGBM/XGBoost or a
ranking objective). Use 2022-2024 for initial training, rolling monthly origins
in 2025 for validation, and 2026-01 through 2026-10 as rolling backtests before
refitting through October. Evaluate Precision@10 and NDCG@10. ANN should wait
until these baselines are stable because the 15,750 observed item-month sample
is modest and the ranking target is sparse.

## Open issues

- Re-authenticate GitHub CLI, create the private repository and push.
- Product IDs and attributes are not fully stable; freeze attributes at each
  historical forecast origin rather than using current catalog values in
  backtests.
- Investigate the 2025-11 to 2026-01 retail-field offset and isolated large
  price discrepancies before treating price as a high-trust causal feature.
- When November data is published, snapshot it separately and evaluate only
  after the forecast is frozen and committed.

