# Stage 3 experiment protocol

The November whole-month forecast uses orders dated through October 31, 2026.
The Iowa annual catalog lists October 30 as the final order date and November 6
as the release date. Historical runs simulate access after the preceding
month's complete batch became available. Historical publication snapshots and
revision vintages are unavailable, so results measure chronological order-month
holdout using the currently archived annual releases.

## Data versions

The original database and Parquet files remain in place. The Stage 3 run opens
the database read-only, rebuilds labels and features from dated order lines,
and writes `data/processed/stage3/panel_v3.parquet`. The older 19,854-row panel
creates an inclusive calendar span from each item's first to last recorded
month. Its inserted rows represent an absence of recorded category orders.
Stage 3 instead builds a candidate cohort at each origin using the prior six
months. Missing monthly observations preserve null lags and observation flags.
Additive aggregations and regression labels use zero recorded flow when a
completed month has no order for that SKU. This records the administrative
outcome. Latent demand and availability are unobserved.

Item number is the official ranking key. A recorded specification change
keeps separate pack/volume groups for price and latest-description derivation.
Bottle totals aggregate for the published item number, even when its case
packaging changes. Different item numbers are never merged. Price features
use the median on positive purchase lines for the latest known specification.
The line audit retains the ratio, comparison with reported retail, return flag
and discrepancies exceeding one cent. Names, supplier, capacity and pack
come from pre-target transactions. There is no historically verified brand
mapping or timestamped listing history. Current catalogs therefore contribute
no features or cold-start candidates.

Actual ranks sort by signed net bottles, then net dollars to the cent, then
item number. All candidates are scored. Prediction ties use prior month rank
then item number. The fixed NDCG gains are 10 for actual rank 1, down to 1
for rank 10, and zero otherwise. Discounts are 1/log2(predicted rank + 1).
The denominator is the global ideal even if a true Top 10 SKU is absent
from the candidate pool. Precision is overlap divided by ten. Coverage
uses the full actual Top 10. Entrants are Top 10 SKUs outside the preceding
month's Top 10, with entrant metrics conditional on candidate inclusion.

## Model fitting

The first labeled training cohort is July 2022 after six months of candidate
history. Twelve-month features use nulls until available. Validation origins
are January through December 2025. Each refit can ingest earlier months'
outcomes. Window choice compares 24, 36, 48 and expanding months on the full
feature variant. Feature ablations are then compared at the chosen window.
The model and recipe are selected by validation mean NDCG, then Precision.
The 2026 test uses frozen choices and monthly refits. The official prediction
uses the selected feature recipe with all legal labeled history as requested.
All learned preprocessing fits inside each fold. Ridge and LightGBM regression
use signed recorded bottle totals. LambdaRank groups labels by month.
The six-month baseline weights increase linearly from 1 to 6.

Compact audit files and results are in `outputs/stage3`. All 2026 test
candidate predictions, the new feature panel, the line-level price flags,
and the fitted official artifact are under `data/processed/stage3`.
The official candidate scores, Top 10 and SHA-256 manifest are in
`outputs/stage3/official_2026_11`.

Sources: [Iowa 2026 sales release](https://data.iowa.gov/catalog/dataset/1263),
[LightGBM ranking parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html).
