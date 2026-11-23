from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DB_PATH = PROCESSED / "iowa_liquor.duckdb"
TARGET_CATEGORY = "1022200"
FORECAST_ORIGIN = "2026-10-31"


@dataclass(frozen=True)
class Source:
    name: str
    dataset_id: int
    expected_rows: int
    kind: str

    @property
    def catalog_url(self) -> str:
        return f"https://data.iowa.gov/catalog/dataset/{self.dataset_id}"

    def api_url(self, fmt: str = "csv") -> str:
        return f"https://idh-be.iowa.gov/api/v1/datasets/{self.dataset_id}/rows.{fmt}"


SALES_SOURCES = {
    2022: Source("iowa_liquor_sales_2022", 1259, 2_564_565, "sales"),
    2023: Source("iowa_liquor_sales_2023", 1260, 2_639_557, "sales"),
    2024: Source("iowa_liquor_sales_2024", 1261, 2_590_975, "sales"),
    2025: Source("iowa_liquor_sales_2025", 1262, 2_490_620, "sales"),
    2026: Source("iowa_liquor_sales_2026", 1263, 2_029_764, "sales"),
}

REFERENCE_SOURCES = {
    "products": Source("iowa_liquor_products", 1029, 14_040, "products"),
    "stores": Source("iowa_liquor_stores", 1028, 3_092, "stores"),
}

