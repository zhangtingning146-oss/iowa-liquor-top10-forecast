"""Build the verified DuckDB database, audit tables and forecast-origin data."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import duckdb

try:
    from .config import DB_PATH, FORECAST_ORIGIN, INTERIM, OUTPUTS, PROCESSED, SALES_SOURCES, TARGET_CATEGORY
except ImportError:  # direct script execution
    from config import DB_PATH, FORECAST_ORIGIN, INTERIM, OUTPUTS, PROCESSED, SALES_SOURCES, TARGET_CATEGORY


def sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def reader_for(directory: Path) -> str:
    json_files = list(directory.glob("*.json"))
    csv_files = list(directory.glob("*.csv"))
    if json_files and csv_files:
        raise ValueError(f"Mixed source formats in {directory}")
    if json_files:
        return f"read_json_auto('{sql_path(directory / '*.json')}', format='newline_delimited', union_by_name=true)"
    if csv_files:
        return f"read_csv('{sql_path(directory / '*.csv')}', header=true, all_varchar=true, union_by_name=true)"
    raise FileNotFoundError(f"No source members in {directory}")


def export_query(con: duckdb.DuckDBPyConnection, name: str, sql: str) -> list[tuple]:
    result = con.execute(sql)
    rows = result.fetchall()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (OUTPUTS / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([column[0] for column in result.description])
        writer.writerows(rows)
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_transactions(con: duckdb.DuckDBPyConnection) -> None:
    selects: list[str] = []
    for year in SALES_SOURCES:
        reader = reader_for(INTERIM / f"sales_{year}")
        available = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {reader}").fetchall()}
        cost = "try_cast(state_bottle_cost AS DOUBLE)" if "state_bottle_cost" in available else "NULL::DOUBLE"
        retail = "try_cast(state_bottle_retail AS DOUBLE)" if "state_bottle_retail" in available else "NULL::DOUBLE"
        selects.append(
            f"""
            SELECT {year}::INTEGER AS source_year,
              invoice_id::VARCHAR AS invoice_id,
              try_cast(ordered_on AS DATE) AS ordered_on,
              store_no::VARCHAR AS store_no, store_name::VARCHAR AS store_name,
              store_address::VARCHAR AS store_address, store_city::VARCHAR AS store_city,
              store_zip_code::VARCHAR AS store_zip_code,
              county_fips_code::VARCHAR AS county_fips_code, county_name::VARCHAR AS county_name,
              category_code::VARCHAR AS category_code, category_name::VARCHAR AS category_name,
              vendor_number::VARCHAR AS vendor_number, vendor_name::VARCHAR AS vendor_name,
              item_no::VARCHAR AS item_no, im_desc::VARCHAR AS item_name,
              try_cast(pack AS BIGINT) AS pack,
              try_cast(bottle_volume_ml AS DOUBLE) AS bottle_volume_ml,
              {cost} AS state_bottle_cost,
              {retail} AS state_bottle_retail,
              try_cast(sales_bottles AS BIGINT) AS sales_bottles,
              try_cast(sales_dollars AS DOUBLE) AS sales_dollars,
              try_cast(sales_liters AS DOUBLE) AS sales_liters,
              try_cast(sales_gallons AS DOUBLE) AS sales_gallons
            FROM {reader}
            """
        )
    con.execute("DROP TABLE IF EXISTS transactions")
    con.execute("CREATE TABLE transactions AS " + " UNION ALL ".join(selects))


def build_references(con: duckdb.DuckDBPyConnection) -> None:
    products = reader_for(INTERIM / "products")
    stores = reader_for(INTERIM / "stores")
    con.execute("DROP TABLE IF EXISTS products")
    con.execute(
        f"""
        CREATE TABLE products AS SELECT
          item_no::VARCHAR AS item_no, category_name::VARCHAR AS category_name,
          im_desc::VARCHAR AS item_name, vendor_no::VARCHAR AS vendor_number,
          vendor_name::VARCHAR AS vendor_name,
          try_cast(bottle_volume_ml AS DOUBLE) AS bottle_volume_ml,
          try_cast(pack AS BIGINT) AS pack, try_cast(inner_pack AS BIGINT) AS inner_pack,
          try_cast(age AS DOUBLE) AS age, try_cast(proof AS DOUBLE) AS proof,
          try_cast(list_on AS DATE) AS list_on, upc::VARCHAR AS upc, scc::VARCHAR AS scc,
          try_cast(state_bottle_cost AS DOUBLE) AS state_bottle_cost,
          try_cast(state_case_cost AS DOUBLE) AS state_case_cost,
          try_cast(state_bottle_retail AS DOUBLE) AS state_bottle_retail,
          try_cast(report_as_of AS DATE) AS report_as_of
        FROM {products}
        """
    )
    con.execute("DROP TABLE IF EXISTS stores")
    con.execute(
        f"""
        CREATE TABLE stores AS SELECT
          store::VARCHAR AS store_no, name::VARCHAR AS store_name,
          store_status::VARCHAR AS store_status, address::VARCHAR AS address,
          city::VARCHAR AS city, state::VARCHAR AS state, zip_code::VARCHAR AS zip_code,
          store_address::VARCHAR AS store_address, try_cast(report_date AS DATE) AS report_date
        FROM {stores}
        """
    )


def build_target_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS tequila_transactions")
    con.execute(
        f"""
        CREATE TABLE tequila_transactions AS
        SELECT *, CASE
          WHEN sales_bottles IS NOT NULL AND sales_bottles <> 0
            AND sales_dollars IS NOT NULL
            AND sign(sales_bottles) = sign(sales_dollars)
          THEN sales_dollars / sales_bottles END AS recovered_unit_retail
        FROM transactions
        WHERE category_code = '{TARGET_CATEGORY}'
          AND ordered_on <= DATE '{FORECAST_ORIGIN}'
        """
    )
    con.execute("DROP TABLE IF EXISTS tequila_item_month")
    con.execute(
        """
        CREATE TABLE tequila_item_month AS
        WITH monthly AS (
          SELECT date_trunc('month', ordered_on)::DATE AS month, item_no,
            mode(item_name) AS item_name, mode(vendor_number) AS vendor_number,
            mode(vendor_name) AS vendor_name, mode(pack) AS pack,
            mode(bottle_volume_ml) AS bottle_volume_ml,
            sum(sales_bottles) AS net_bottles, sum(sales_dollars) AS net_dollars,
            count(*) AS transaction_rows, count(DISTINCT store_no) AS store_count,
            median(state_bottle_retail) FILTER (WHERE state_bottle_retail > 0) AS raw_unit_retail,
            median(recovered_unit_retail) FILTER (WHERE recovered_unit_retail > 0) AS recovered_unit_retail,
            sum(sales_bottles < 0)::BIGINT AS return_rows
          FROM tequila_transactions
          WHERE ordered_on IS NOT NULL AND item_no IS NOT NULL
          GROUP BY month, item_no
        ), ranked AS (
          SELECT *, row_number() OVER (
            PARTITION BY month ORDER BY net_bottles DESC, net_dollars DESC, item_no
          ) AS monthly_rank,
          net_bottles / nullif(sum(net_bottles) OVER (PARTITION BY month), 0) AS market_share
          FROM monthly
        )
        SELECT * FROM ranked
        """
    )
    con.execute("DROP TABLE IF EXISTS tequila_item_lifecycle")
    con.execute(
        """
        CREATE TABLE tequila_item_lifecycle AS
        WITH numbered AS (
          SELECT item_no, month,
            month - row_number() OVER(PARTITION BY item_no ORDER BY month) * INTERVAL 1 MONTH AS grp
          FROM tequila_item_month
        ), streaks AS (
          SELECT item_no, grp, count(*) AS months FROM numbered GROUP BY item_no, grp
        ), base AS (
          SELECT item_no, min(month) AS first_month, max(month) AS last_month,
            count(*) AS observed_months FROM tequila_item_month GROUP BY item_no
        )
        SELECT b.*, max(s.months) AS longest_observed_streak
        FROM base b JOIN streaks s USING(item_no)
        GROUP BY ALL
        """
    )
    con.execute("DROP TABLE IF EXISTS tequila_panel")
    con.execute(
        """
        CREATE TABLE tequila_panel AS
        WITH grid AS (
          SELECT l.item_no, gs.month::DATE AS month
          FROM tequila_item_lifecycle l,
          LATERAL generate_series(l.first_month, l.last_month, INTERVAL 1 MONTH) gs(month)
        )
        SELECT g.month, g.item_no, m.item_name, m.vendor_number, m.vendor_name,
          m.pack, m.bottle_volume_ml, coalesce(m.net_bottles, 0) AS net_bottles,
          coalesce(m.net_dollars, 0) AS net_dollars,
          coalesce(m.transaction_rows, 0) AS transaction_rows,
          coalesce(m.store_count, 0) AS store_count,
          m.raw_unit_retail, m.recovered_unit_retail, coalesce(m.return_rows, 0) AS return_rows,
          m.monthly_rank, coalesce(m.market_share, 0) AS market_share,
          m.item_no IS NOT NULL AS is_observed
        FROM grid g LEFT JOIN tequila_item_month m USING(month, item_no)
        """
    )
    con.execute("DROP TABLE IF EXISTS tequila_top10")
    con.execute("CREATE TABLE tequila_top10 AS SELECT * FROM tequila_item_month WHERE monthly_rank <= 10")


def build_modeling_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("DROP TABLE IF EXISTS modeling_monthly")
    con.execute(
        """
        CREATE TABLE modeling_monthly AS
        SELECT *,
          lag(net_bottles, 1) OVER w AS bottles_lag1,
          lag(net_bottles, 2) OVER w AS bottles_lag2,
          lag(net_bottles, 3) OVER w AS bottles_lag3,
          lag(net_bottles, 6) OVER w AS bottles_lag6,
          lag(net_bottles, 12) OVER w AS bottles_lag12,
          lag(monthly_rank, 1) OVER w AS rank_lag1,
          lag(market_share, 1) OVER w AS share_lag1,
          lag(store_count, 1) OVER w AS stores_lag1,
          avg(net_bottles) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS bottles_avg3,
          avg(net_bottles) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN 6 PRECEDING AND 1 PRECEDING) AS bottles_avg6,
          avg(net_bottles) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING) AS bottles_avg12,
          avg(store_count) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS stores_avg3,
          avg(recovered_unit_retail) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING) AS price_avg3,
          lag(recovered_unit_retail, 1) OVER w AS price_lag1,
          count(*) OVER (PARTITION BY item_no ORDER BY month ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS history_months
        FROM tequila_panel
        WINDOW w AS (PARTITION BY item_no ORDER BY month)
        """
    )
    con.execute("DROP TABLE IF EXISTS features_2026_11")
    con.execute(
        """
        CREATE TABLE features_2026_11 AS
        WITH candidates AS (
          SELECT DISTINCT item_no FROM tequila_item_month
          WHERE month BETWEEN DATE '2026-05-01' AND DATE '2026-10-01'
          UNION
          SELECT DISTINCT item_no FROM products WHERE upper(category_name) = '100% AGAVE TEQUILA'
        ), hist AS (
          SELECT c.item_no,
            max(m.item_name) FILTER (WHERE m.month = DATE '2026-10-01') AS item_name_oct,
            max(m.month) AS last_observed_month,
            count(DISTINCT m.month) AS observed_months,
            sum(m.monthly_rank <= 10)::BIGINT AS prior_top10_months,
            sum(m.net_bottles) FILTER (WHERE m.month BETWEEN DATE '2026-08-01' AND DATE '2026-10-01') / 3.0 AS bottles_avg3,
            sum(m.net_bottles) FILTER (WHERE m.month BETWEEN DATE '2026-05-01' AND DATE '2026-10-01') / 6.0 AS bottles_avg6,
            sum(m.net_bottles) FILTER (WHERE m.month BETWEEN DATE '2025-11-01' AND DATE '2026-10-01') / 12.0 AS bottles_avg12,
            max(m.net_bottles) FILTER (WHERE m.month = DATE '2026-10-01') AS bottles_lag1,
            max(m.net_bottles) FILTER (WHERE m.month = DATE '2026-09-01') AS bottles_lag2,
            max(m.net_bottles) FILTER (WHERE m.month = DATE '2026-08-01') AS bottles_lag3,
            max(m.net_bottles) FILTER (WHERE m.month = DATE '2026-04-01') AS bottles_lag6,
            max(m.net_bottles) FILTER (WHERE m.month = DATE '2025-11-01') AS bottles_lag12,
            max(m.monthly_rank) FILTER (WHERE m.month = DATE '2026-10-01') AS rank_lag1,
            max(m.market_share) FILTER (WHERE m.month = DATE '2026-10-01') AS share_lag1,
            max(m.store_count) FILTER (WHERE m.month = DATE '2026-10-01') AS stores_lag1,
            median(m.recovered_unit_retail) FILTER (WHERE m.month BETWEEN DATE '2026-08-01' AND DATE '2026-10-01') AS price_avg3,
            max(m.recovered_unit_retail) FILTER (WHERE m.month = DATE '2026-10-01') AS price_lag1,
            max(m.recovered_unit_retail) FILTER (WHERE m.month = DATE '2026-09-01') AS price_lag2
          FROM candidates c LEFT JOIN tequila_item_month m ON c.item_no = m.item_no
          GROUP BY c.item_no
        ), product_one AS (
          SELECT item_no, mode(item_name) AS item_name, mode(vendor_name) AS vendor_name,
            mode(pack) AS pack, mode(bottle_volume_ml) AS bottle_volume_ml,
            mode(proof) AS proof, mode(age) AS age, min(list_on) AS list_on,
            mode(state_bottle_retail) AS state_bottle_retail, mode(category_name) AS category_name
          FROM products GROUP BY item_no
        ), attrs AS (
          SELECT item_no, mode(item_name) AS item_name, mode(vendor_name) AS vendor_name,
            mode(pack) AS pack, mode(bottle_volume_ml) AS bottle_volume_ml
          FROM tequila_transactions GROUP BY item_no
        )
        SELECT DATE '2026-11-01' AS forecast_month, h.item_no,
          coalesce(p.item_name, h.item_name_oct, a.item_name) AS item_name,
          coalesce(p.vendor_name, a.vendor_name) AS vendor_name,
          coalesce(p.pack, a.pack) AS pack, coalesce(p.bottle_volume_ml, a.bottle_volume_ml) AS bottle_volume_ml,
          p.proof, p.age, p.list_on, p.state_bottle_retail AS catalog_retail,
          h.* EXCLUDE(item_no, item_name_oct),
          (h.last_observed_month = DATE '2026-10-01') AS active_last_1m,
          (h.last_observed_month >= DATE '2026-08-01') AS active_last_3m,
          (h.last_observed_month >= DATE '2026-05-01') AS active_last_6m,
          (p.item_no IS NOT NULL AND upper(p.category_name) = '100% AGAVE TEQUILA') AS in_current_catalog,
          date_diff('month', h.last_observed_month, DATE '2026-10-01') AS months_since_observed,
          h.price_lag1 / nullif(h.price_lag2, 0) - 1 AS price_change_1m,
          11 AS calendar_month, 4 AS calendar_quarter
        FROM hist h LEFT JOIN product_one p USING(item_no) LEFT JOIN attrs a USING(item_no)
        """
    )


def run_audits(con: duckdb.DuckDBPyConnection) -> dict:
    expected = SALES_SOURCES
    year_rows = export_query(
        con,
        "year_quality.csv",
        """
        SELECT source_year, count(*) AS rows, min(ordered_on) AS first_date,
          max(ordered_on) AS last_date, count(DISTINCT invoice_id) AS distinct_invoice_ids,
          count(DISTINCT item_no) AS distinct_items,
          sum(invoice_id IS NULL)::BIGINT AS missing_invoice,
          sum(ordered_on IS NULL)::BIGINT AS missing_date,
          sum(item_no IS NULL)::BIGINT AS missing_item,
          sum(category_code IS NULL)::BIGINT AS missing_category,
          sum(sales_bottles IS NULL)::BIGINT AS missing_bottles,
          sum(sales_dollars IS NULL)::BIGINT AS missing_dollars,
          sum(state_bottle_cost IS NULL)::BIGINT AS missing_cost,
          sum(state_bottle_retail IS NULL)::BIGINT AS missing_retail,
          sum(sales_bottles < 0)::BIGINT AS negative_bottle_rows,
          count(*) - count(DISTINCT (invoice_id, ordered_on, store_no, item_no, sales_bottles, sales_dollars)) AS duplicate_full_key_rows
        FROM transactions GROUP BY source_year ORDER BY source_year
        """,
    )
    actual = {row[0]: row[1] for row in year_rows}
    mismatches = {year: (actual.get(year), source.expected_rows) for year, source in expected.items() if actual.get(year) != source.expected_rows}
    if mismatches:
        raise RuntimeError(f"Annual row validation failed: {mismatches}")

    export_query(
        con,
        "tequila_field_quality.csv",
        """
        SELECT source_year, count(*) AS rows,
          avg((state_bottle_cost IS NOT NULL)::INTEGER)::DOUBLE AS cost_present_rate,
          avg((state_bottle_retail IS NOT NULL)::INTEGER)::DOUBLE AS retail_present_rate,
          avg((item_name IS NOT NULL)::INTEGER)::DOUBLE AS name_present_rate,
          avg((vendor_name IS NOT NULL)::INTEGER)::DOUBLE AS vendor_present_rate,
          avg((pack IS NOT NULL)::INTEGER)::DOUBLE AS pack_present_rate,
          avg((bottle_volume_ml IS NOT NULL)::INTEGER)::DOUBLE AS volume_present_rate,
          avg((store_no IS NOT NULL)::INTEGER)::DOUBLE AS store_present_rate
        FROM tequila_transactions GROUP BY source_year ORDER BY source_year
        """,
    )
    export_query(
        con,
        "price_recovery_validation.csv",
        """
        SELECT source_year, count(*) AS rows,
          sum(sales_bottles = 0)::BIGINT AS zero_bottle_rows,
          sum(sales_bottles < 0)::BIGINT AS return_rows,
          sum(sales_bottles IS NOT NULL AND sales_dollars IS NOT NULL AND sales_bottles <> 0
              AND sign(sales_bottles) <> sign(sales_dollars))::BIGINT AS sign_mismatch_rows,
          count(recovered_unit_retail) AS recoverable_rows,
          count(*) FILTER (WHERE recovered_unit_retail IS NOT NULL AND state_bottle_retail IS NOT NULL) AS comparable_rows,
          median(abs(recovered_unit_retail - state_bottle_retail)) FILTER (
            WHERE recovered_unit_retail IS NOT NULL AND state_bottle_retail IS NOT NULL) AS median_abs_error,
          avg((abs(recovered_unit_retail - state_bottle_retail) <= 0.01)::INTEGER) FILTER (
            WHERE recovered_unit_retail IS NOT NULL AND state_bottle_retail IS NOT NULL)::DOUBLE AS within_one_cent_rate,
          quantile_cont(recovered_unit_retail, 0.01) FILTER (WHERE recovered_unit_retail > 0) AS recovered_p01,
          quantile_cont(recovered_unit_retail, 0.99) FILTER (WHERE recovered_unit_retail > 0) AS recovered_p99
        FROM tequila_transactions GROUP BY source_year ORDER BY source_year
        """,
    )
    export_query(
        con,
        "price_recovery_by_month.csv",
        """
        SELECT date_trunc('month', ordered_on)::DATE AS month, count(*) AS comparable_rows,
          median(abs(recovered_unit_retail - state_bottle_retail)) AS median_abs_error,
          avg((abs(recovered_unit_retail - state_bottle_retail) <= 0.01)::INTEGER)::DOUBLE AS within_one_cent_rate,
          avg((abs(recovered_unit_retail - state_bottle_retail) <= 0.50)::INTEGER)::DOUBLE AS within_fifty_cents_rate,
          quantile_cont(abs(recovered_unit_retail - state_bottle_retail), 0.95) AS abs_error_p95,
          sum(sales_bottles < 0)::BIGINT AS return_rows
        FROM tequila_transactions
        WHERE recovered_unit_retail IS NOT NULL AND state_bottle_retail IS NOT NULL
        GROUP BY month ORDER BY month
        """,
    )
    export_query(
        con,
        "price_anomaly_examples.csv",
        """
        SELECT ordered_on, item_no, item_name, sales_bottles, sales_dollars,
          state_bottle_retail, recovered_unit_retail,
          recovered_unit_retail - state_bottle_retail AS difference
        FROM tequila_transactions
        WHERE state_bottle_retail IS NOT NULL
          AND abs(recovered_unit_retail - state_bottle_retail) > 0.50
        ORDER BY abs(difference) DESC, ordered_on, item_no LIMIT 50
        """,
    )
    export_query(
        con,
        "identity_stability.csv",
        """
        SELECT count(*) AS distinct_items,
          sum(name_count > 1)::BIGINT AS items_with_name_change,
          sum(category_count > 1)::BIGINT AS items_with_category_change,
          sum(spec_count > 1)::BIGINT AS items_with_spec_change,
          sum(vendor_count > 1)::BIGINT AS items_with_vendor_change
        FROM (
          SELECT item_no, count(DISTINCT item_name) AS name_count,
            count(DISTINCT category_code) AS category_count,
            count(DISTINCT (pack, bottle_volume_ml)) AS spec_count,
            count(DISTINCT vendor_number) AS vendor_count
          FROM transactions WHERE item_no IS NOT NULL GROUP BY item_no
        )
        """,
    )
    month_rows = export_query(
        con,
        "tequila_month_summary.csv",
        """
        SELECT month, count(*) AS active_items, sum(net_bottles) AS net_bottles,
          sum(net_dollars) AS net_dollars, sum(store_count) AS item_store_pairs,
          sum(transaction_rows) AS transaction_rows
        FROM tequila_item_month GROUP BY month ORDER BY month
        """,
    )
    continuity = export_query(
        con,
        "continuity_summary.csv",
        """
        SELECT count(*) AS universe_items,
          sum(observed_months >= 12)::BIGINT AS items_observed_at_least_12_months,
          sum(observed_months >= 24)::BIGINT AS items_observed_at_least_24_months,
          sum(longest_observed_streak >= 12)::BIGINT AS items_with_12_month_streak,
          sum(longest_observed_streak >= 24)::BIGINT AS items_with_24_month_streak
        FROM tequila_item_lifecycle
        """,
    )
    turnover = export_query(
        con,
        "top10_turnover.csv",
        """
        WITH months AS (SELECT DISTINCT month FROM tequila_top10), pairs AS (
          SELECT month AS current_month, month - INTERVAL 1 MONTH AS prior_month FROM months
        )
        SELECT p.current_month,
          count(*) FILTER (WHERE cur.item_no IS NOT NULL AND prev.item_no IS NOT NULL) AS retained_from_prior_top10,
          count(*) FILTER (WHERE cur.item_no IS NOT NULL AND prior_pool.item_no IS NOT NULL) AS covered_by_prior_active_pool
        FROM pairs p
        JOIN tequila_top10 cur ON cur.month = p.current_month
        LEFT JOIN tequila_top10 prev ON prev.month = p.prior_month AND prev.item_no = cur.item_no
        LEFT JOIN tequila_item_month prior_pool ON prior_pool.month = p.prior_month AND prior_pool.item_no = cur.item_no
        GROUP BY p.current_month ORDER BY p.current_month
        """,
    )
    export_query(
        con,
        "candidate_pool_coverage.csv",
        """
        WITH top AS (
          SELECT month, item_no FROM tequila_top10 WHERE month > DATE '2022-01-01'
        )
        SELECT t.month,
          sum((EXISTS(SELECT 1 FROM tequila_item_month h WHERE h.item_no=t.item_no AND h.month=t.month-INTERVAL 1 MONTH))::INTEGER)::BIGINT AS covered_prior_1m,
          sum((EXISTS(SELECT 1 FROM tequila_item_month h WHERE h.item_no=t.item_no AND h.month BETWEEN t.month-INTERVAL 3 MONTH AND t.month-INTERVAL 1 MONTH))::INTEGER)::BIGINT AS covered_prior_3m,
          sum((EXISTS(SELECT 1 FROM tequila_item_month h WHERE h.item_no=t.item_no AND h.month BETWEEN t.month-INTERVAL 6 MONTH AND t.month-INTERVAL 1 MONTH))::INTEGER)::BIGINT AS covered_prior_6m
        FROM top t GROUP BY t.month ORDER BY t.month
        """,
    )
    export_query(
        con,
        "training_window_summary.csv",
        """
        WITH starts(start_month) AS (VALUES (DATE '2022-01-01'), (DATE '2023-01-01'), (DATE '2024-01-01')),
        ends(end_month, label) AS (VALUES (DATE '2025-12-01', 'through_2025'), (DATE '2026-10-01', 'through_2026_10'))
        SELECT s.start_month, e.end_month, e.label,
          date_diff('month', s.start_month, e.end_month) + 1 AS calendar_months,
          count(*) AS panel_rows, sum(p.is_observed::INTEGER)::BIGINT AS observed_item_month_rows,
          count(DISTINCT p.item_no) AS items
        FROM starts s CROSS JOIN ends e
        JOIN tequila_panel p ON p.month BETWEEN s.start_month AND e.end_month
        GROUP BY ALL ORDER BY s.start_month, e.end_month
        """,
    )
    panel_rows = con.execute("SELECT count(*) FROM tequila_panel").fetchone()[0]
    observed_rows = con.execute("SELECT count(*) FROM tequila_item_month").fetchone()[0]
    feature_rows = con.execute("SELECT count(*) FROM features_2026_11").fetchone()[0]
    summary = {
        "database": str(DB_PATH),
        "duckdb_version": duckdb.__version__,
        "forecast_origin": FORECAST_ORIGIN,
        "target_category": TARGET_CATEGORY,
        "transaction_rows": sum(actual.values()),
        "target_transaction_rows": con.execute("SELECT count(*) FROM tequila_transactions").fetchone()[0],
        "target_first_month": str(month_rows[0][0]),
        "target_last_month": str(month_rows[-1][0]),
        "target_months": len(month_rows),
        "observed_item_month_rows": observed_rows,
        "balanced_panel_rows": panel_rows,
        "feature_snapshot_rows": feature_rows,
        "continuity": dict(zip([d[0] for d in con.description], continuity[0])) if False else {
            "universe_items": continuity[0][0],
            "items_observed_at_least_12_months": continuity[0][1],
            "items_observed_at_least_24_months": continuity[0][2],
            "items_with_12_month_streak": continuity[0][3],
            "items_with_24_month_streak": continuity[0][4],
        },
        "average_top10_retained": sum(row[1] for row in turnover[1:]) / max(len(turnover) - 1, 1),
        "average_top10_prior_active_pool_coverage": sum(row[2] for row in turnover[1:]) / max(len(turnover) - 1, 1),
    }
    (OUTPUTS / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def write_source_manifest(con: duckdb.DuckDBPyConnection) -> None:
    manifest: dict = {
        "snapshot_date": "2026-11-23",
        "forecast_origin": FORECAST_ORIGIN,
        "note": "2024-2026 verified official members were copied from a local cache and re-parsed in this project.",
        "sales": [],
        "references": [],
    }
    for year, source in SALES_SOURCES.items():
        directory = INTERIM / f"sales_{year}"
        members = sorted([*directory.glob("*.csv"), *directory.glob("*.json")])
        parsed = con.execute("SELECT count(*) FROM transactions WHERE source_year = ?", [year]).fetchone()[0]
        manifest["sales"].append({
            "year": year,
            "dataset_id": source.dataset_id,
            "catalog_url": source.catalog_url,
            "api_csv": source.api_url("csv"),
            "api_json": source.api_url("json"),
            "expected_rows": source.expected_rows,
            "parsed_rows": parsed,
            "validated": parsed == source.expected_rows,
            "members": [
                {"path": str(p.relative_to(INTERIM.parent.parent)), "bytes": p.stat().st_size, "sha256": file_sha256(p)}
                for p in members
            ],
        })
    for label, table in (("products", "products"), ("stores", "stores")):
        directory = INTERIM / label
        members = sorted([*directory.glob("*.csv"), *directory.glob("*.json")])
        manifest["references"].append({
            "name": label,
            "rows": con.execute(f"SELECT count(*) FROM {table}").fetchone()[0],
            "members": [
                {"path": str(p.relative_to(INTERIM.parent.parent)), "bytes": p.stat().st_size, "sha256": file_sha256(p)}
                for p in members
            ],
        })
    (OUTPUTS / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def export_parquet(con: duckdb.DuckDBPyConnection) -> None:
    for table, filename in (
        ("tequila_item_month", "tequila_item_month.parquet"),
        ("tequila_panel", "tequila_panel.parquet"),
        ("modeling_monthly", "modeling_monthly.parquet"),
        ("features_2026_11", "features_2026_11.parquet"),
    ):
        target = PROCESSED / filename
        target.unlink(missing_ok=True)
        con.execute(f"COPY {table} TO '{sql_path(target)}' (FORMAT PARQUET, COMPRESSION ZSTD)")


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='4GB'")
    build_transactions(con)
    build_references(con)
    build_target_tables(con)
    build_modeling_tables(con)
    summary = run_audits(con)
    write_source_manifest(con)
    export_parquet(con)
    con.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

