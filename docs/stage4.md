# Stage 4 reproduction and release validation

Run from the existing project with Python 3.13 and curl on PATH. The audit
expects the archived Stage 3 database, model, both prediction CSVs and
historical backtest files. Preserve the Git history for the input-code
and forecast commits.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-stage4.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.stage4 --output data/processed/stage4/reproduction_01
```

Choose a fresh audit directory for each run. It contains the Stage 3 replay,
checks and sensitivity experiments. The command rebuilds features from the
read-only DuckDB. It compares all reproduced fields with the original backtest
artifacts and replays the frozen model against 385 candidate scores. The
verification record lists the full installed dependency versions, seed,
command, actual score discrepancies, commit IDs and SHA-256 values.

The Stage 4 specification sensitivity excludes products with a package or
volume change known before the fold origin. It also removes such products
from training as of each historical training row and re-ranks the restricted
actual universe. This changes the evaluated universe only for that sensitivity.
The expanding-window comparison holds all other Ridge settings fixed.

## Official November validation

```powershell
.\.venv\Scripts\python.exe -m src.validate_november --check-only
.\.venv\Scripts\python.exe -m src.validate_november
```

The script checks the Iowa catalog's official API. It requires a published
monthly or closed 2026 release with coverage through November 30 and a data
update on or after December 1 in Iowa. It then acquires only the 2026 export
and validates ZIP members, annual row count, endpoints, parseability and
November target records. Metadata is checked again after parsing. A trusted
official export already downloaded can be supplied through `--archive`.
The script returns a status and produces no evaluation files if the release
gate fails. Metadata reconciliation checks the published snapshot. Any
revisions the publisher makes later require a fresh output directory.

The validators read the frozen prediction and the SHA-256 checked prior
baseline panel. Ridge, last month, three-month mean and six-month weighted
baselines all use that candidate cohort. Actuals include every published
November item in category 1022200. Tie-breaking uses net bottles, net dollars
rounded to cents, and item number. Precision@10 uses ten as its denominator.
NDCG uses gains 10 through 1 for the true Top 10 and the global ideal.
Comparison files include overlap, omissions, false positives, rank and bottle
differences, and matched historical and observed procurement, store counts
and same-specification transaction prices for errors.

The default validation output is `outputs/actual_2026_11`. For a later release
revision pass `--output outputs/actual_2026_11_revision_02`. Export bytes and
intermediates are stored under `data/processed/official_actuals`. If network
access is restricted, run with access to the official Iowa host.

[Official Iowa annual catalog](https://data.iowa.gov/catalog/dataset/1263)
