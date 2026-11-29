# Iowa Liquor Top-10 Forecast

Course project data foundation for forecasting the ten products with the
highest **net bottles ordered by Iowa Class E liquor licensees** in the
`100% AGAVE TEQUILA` category (`category_code = 1022200`) for November 2026.
The transaction cutoff is 2026-10-31. The official forecast uses the October
release and records its actual generation time.

## Stage 3

With the existing DuckDB file in place, run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m src.stage3
```

Add `--freeze` once on committed source to generate the official forecast.
The command refuses to overwrite a frozen forecast. See
`docs/stage3.md` for scoring and data availability rules.

## Stage 4

Use the existing Phase 1 database and Phase 3 frozen artifacts. Run the
[reproduction and sensitivity audit](docs/stage4.md) in a new directory.
For release status and post-publication scoring, use
`python -m src.validate_november --check-only` and then
`python -m src.validate_november` once the official snapshot passes the checks.

The outcome is retailer procurement from the State of Iowa, not consumer
sell-through. Negative transaction lines are retained as returns/reversals,
so monthly bottles are net sums.

## Project layout

```text
src/                 download, recovery, database and feature code
data/raw/            official downloads (local only)
data/interim/        verified/extracted source members (local only)
data/processed/      DuckDB and Parquet datasets (local only)
docs/                source, scope and modeling notes
outputs/             generated audit tables and execution summary
tests/               unit tests
logs/                local execution logs
```

## Reproduce

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\build_dataset.py
.\.venv\Scripts\python.exe -m pytest
```

`download_data.py` downloads the annual 2022-2026 exports and the official
product/store reference datasets. The Iowa Data Hub sometimes closes large
streaming ZIP responses without a central directory. The pipeline never
accepts such a file solely because the HTTP request ended: it recovers only
members with complete ZIP data descriptors and verifies parsed row counts
against the official catalog totals.

The build produces:

- `data/processed/iowa_liquor.duckdb`: typed transactions, reference tables,
  target-category transactions, observed item-months and a marked balanced
  panel;
- `data/processed/tequila_item_month.parquet`: observed product-month rows;
- `data/processed/tequila_panel.parquet`: item-month grid between each item's
  first and last observed month, with `is_observed` and explicit zero months;
- `data/processed/features_2026_11.parquet`: legacy snapshot containing
  November catalog fields, superseded by the Stage 3 panel;
- `outputs/`: compact CSV/JSON validation evidence.

See `docs/data_sources.md` and `docs/methodology.md` for provenance and
interpretation rules.

