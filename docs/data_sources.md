# Data sources and snapshot rules

All source files are official State of Iowa Data Hub exports licensed CC BY.
Downloads are deliberately excluded from Git because they are large and can
be reproduced from the recorded URLs.

| Asset | Catalog | API export | Expected rows at snapshot |
|---|---|---|---:|
| Iowa Liquor Sales 2022 | `dataset/1259` | `datasets/1259/rows.csv` | 2,564,565 |
| Iowa Liquor Sales 2023 | `dataset/1260` | `datasets/1260/rows.csv` | 2,639,557 |
| Iowa Liquor Sales 2024 | `dataset/1261` | `datasets/1261/rows.csv` | 2,590,975 |
| Iowa Liquor Sales 2025 | `dataset/1262` | `datasets/1262/rows.csv` | 2,490,620 |
| Iowa Liquor Sales 2026 | `dataset/1263` | `datasets/1263/rows.csv` | 2,029,764 |
| Iowa Liquor Products | `dataset/1029` | `datasets/1029/rows.csv` | 14,040 |
| Iowa Liquor Stores | `dataset/1028` | `datasets/1028/rows.csv` | 3,092 |

Catalog base: `https://data.iowa.gov/catalog/`. API base:
`https://idh-be.iowa.gov/api/v1/`.

Snapshot date is 2026-11-23 Asia/Shanghai. The 2026 catalog coverage ends on
2026-10-30 and was published in early November. The prediction cutoff is
2026-10-31; no November transaction is used.

The annual sales exports are preferred over the 2012-current combined export
because they are smaller, independently countable and make year-level schema
changes visible. Download SHA-256, byte count, request time, extraction status
and parsed rows are recorded in `outputs/source_manifest.json`.

