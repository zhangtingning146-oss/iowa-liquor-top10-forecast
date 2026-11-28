"""Read-only quality audit and point-in-time forecast features."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DB_PATH

TARGET = pd.Period("2026-11", freq="M")
FIRST = pd.Period("2022-01", freq="M")
OUT = DB_PATH.parents[2] / "outputs" / "stage3"
LOCAL = DB_PATH.parent / "stage3"

LINES = """
SELECT *, date_trunc('month', ordered_on)::DATE AS month,
    CASE WHEN sales_bottles <> 0 AND sign(sales_bottles)=sign(sales_dollars)
              AND isfinite(sales_dollars/sales_bottles) AND sales_dollars/sales_bottles > 0
         THEN sales_dollars/sales_bottles END AS txn_price,
    sales_bottles < 0 AS is_return,
    abs(txn_price-state_bottle_retail) AS abs_error,
    txn_price-state_bottle_retail AS signed_error,
    abs_error > 0.010000001 AS price_mismatch
FROM transactions
WHERE category_code='1022200' AND item_no IS NOT NULL
  AND ordered_on >= DATE '2022-01-01' AND ordered_on < DATE '2026-11-01'
"""


def save(frame, name, directory=OUT):
    frame.to_csv(Path(directory) / name, index=False, encoding="utf-8-sig")


def read_and_audit(con):
    con.execute("CREATE TEMP VIEW lines AS " + LINES)
    month = con.sql("""
        SELECT month,item_no,sum(sales_bottles) AS bottles,
          round(sum(sales_dollars),2) AS dollars,
          count(DISTINCT store_no) FILTER (WHERE sales_bottles>0) AS stores,
          count(*) AS line_count
        FROM lines GROUP BY ALL ORDER BY month,item_no
    """).df()
    spec = con.sql("""
        SELECT month,item_no,pack,bottle_volume_ml,mode(item_name ORDER BY item_name) AS item_name,
          mode(vendor_number ORDER BY vendor_number) AS vendor,
          max(ordered_on) AS last_order, count(*) AS lines,
          median(txn_price) FILTER (WHERE sales_bottles>0) AS price
        FROM lines GROUP BY month,item_no,pack,bottle_volume_ml ORDER BY ALL
    """).df()
    save(con.sql("""
        SELECT month,is_return,count(*) AS rows,
          count(txn_price) AS usable_price_rows,count(abs_error) AS comparable,
          count(*) FILTER (WHERE price_mismatch) AS mismatches,
          median(abs_error) AS median_abs_error, median(signed_error) AS median_signed_error,
          quantile_cont(abs_error,0.95) AS p95_abs_error
        FROM lines GROUP BY ALL ORDER BY month,is_return
    """).df(), "price_month_audit.csv")
    save(con.sql("""
        SELECT month,item_no,mode(item_name ORDER BY item_name) AS item_name,bottle_volume_ml,pack,is_return,
          count(*) AS lines,count(abs_error) AS comparable,count(*) FILTER (WHERE price_mismatch) AS mismatches,
          median(txn_price) AS proxy,median(state_bottle_retail) AS retail,
          median(signed_error) AS signed_error
        FROM lines WHERE month BETWEEN DATE '2025-11-01' AND DATE '2026-01-01'
        GROUP BY month,item_no,bottle_volume_ml,pack,is_return
        HAVING count(*) FILTER (WHERE price_mismatch)>0 ORDER BY mismatches DESC,month,item_no
    """).df(), "price_items_anomaly.csv")
    save(con.sql("""
        SELECT invoice_id,ordered_on,item_no,item_name,pack,bottle_volume_ml,
          sales_bottles,sales_dollars,state_bottle_retail,txn_price,signed_error,is_return
        FROM lines WHERE price_mismatch AND month BETWEEN DATE '2025-11-01' AND DATE '2026-01-01'
        ORDER BY abs_error DESC,ordered_on,invoice_id,item_no LIMIT 40
    """).df(), "price_line_examples.csv")
    path = (LOCAL / "transaction_price_flags.parquet").as_posix().replace("'", "''")
    con.execute(f"""COPY (SELECT invoice_id,ordered_on,store_no,item_no,pack,bottle_volume_ml,
        sales_bottles,sales_dollars,state_bottle_cost,state_bottle_retail,txn_price,
        abs_error,signed_error,price_mismatch,is_return FROM lines)
        TO '{path}' (FORMAT parquet)""")
    save(con.sql("""
        WITH history AS (
            SELECT item_no,category_code,item_name,pack,bottle_volume_ml,
              min(ordered_on) AS first_order,max(ordered_on) AS last_order,count(*) AS lines
            FROM transactions WHERE item_no IN (SELECT DISTINCT item_no FROM lines)
              AND ordered_on < DATE '2026-11-01' GROUP BY ALL
        ), changed AS (
            SELECT item_no FROM history
            GROUP BY item_no HAVING count(*) > 1
        )
        SELECT h.* FROM history h JOIN changed USING(item_no)
        ORDER BY item_no,first_order,category_code,item_name,pack,bottle_volume_ml
    """).df(), "identity_changes.csv")
    month["month"] = month.month.dt.to_period("M")
    spec["month"] = spec.month.dt.to_period("M")
    month = month.sort_values(["month", "bottles", "dollars", "item_no"],
                              ascending=[True, False, False, True])
    month["rank"] = month.groupby("month").cumcount() + 1
    month["share"] = month.bottles / month.groupby("month").bottles.transform("sum")
    return month, spec


def features(month, specs, origin):
    """Origin is the target month. All source rows must precede its first day."""
    hist = month[month.month < origin]
    recent = hist[hist.month >= origin - 6]
    ids = sorted(recent.item_no.unique())
    period = pd.period_range(max(FIRST, origin - 12), origin - 1, freq="M")
    idx = pd.Index(ids, name="item_no")
    hist = hist[hist.item_no.isin(ids)]

    def grid(field):
        return hist.pivot(index="item_no", columns="month", values=field).reindex(index=idx, columns=period)

    bottles, ranks, stores, share = map(grid, ["bottles", "rank", "stores", "share"])
    rows = pd.DataFrame(index=idx)
    rows["source_max_month"] = hist.groupby("item_no").month.max()
    rows["recency"] = origin.ordinal - rows.source_max_month.map(lambda x: x.ordinal)
    rows["history_count"] = hist.groupby("item_no").size()
    rows["previous_top10"] = hist[hist["rank"] <= 10].groupby("item_no").size().reindex(idx, fill_value=0)
    rows["month_number"] = origin.month
    for lag in (1, 2, 3, 6, 12):
        rows[f"d_qty_lag{lag}"] = bottles.get(origin-lag, np.nan)
        rows[f"d_seen_lag{lag}"] = pd.Series(rows[f"d_qty_lag{lag}"].notna(), index=idx).astype(int) if origin-lag >= FIRST else np.nan
    eligible = bottles.fillna(0)  # additive recorded flow, retaining separate observation features
    for width in (3, 6, 12):
        rows[f"d_avg{width}"] = eligible.iloc[:, -width:].mean(axis=1) if len(period) >= width else np.nan
        rows[f"d_count{width}"] = bottles.iloc[:, -width:].count(axis=1) if len(period) >= width else np.nan
    rows["d_growth3_vs6"] = (rows.d_avg3 - rows.d_avg6) / (1 + rows.d_avg6.abs())
    rows["d_growth6_vs12"] = (rows.d_avg6 - rows.d_avg12) / (1 + rows.d_avg12.abs())
    rows["d_rank"] = ranks[origin-1]
    rows["d_rank_change"] = ranks[origin-2] - ranks[origin-1]
    rows["d_share"] = share[origin-1]
    rows["s_stores"] = stores[origin-1]
    rows["s_mean3"] = stores.fillna(0).iloc[:, -3:].mean(axis=1)
    rows["s_change"] = stores[origin-1] - stores[origin-2]
    rows["base_last"] = -ranks[origin-1].fillna(100000)
    rows["base_avg3"] = rows.d_avg3
    rows["base_weight6"] = eligible.iloc[:, -6:].to_numpy() @ (np.arange(1, 7) / 21)

    prior = specs[(specs.month < origin) & specs.item_no.isin(ids)]
    latest = (prior.sort_values(["month", "lines", "last_order", "pack", "bottle_volume_ml"])
              .drop_duplicates("item_no", keep="last").set_index("item_no"))
    for col in ("item_name", "vendor", "pack", "bottle_volume_ml"):
        rows[col] = latest[col]
    rows["spec_count_to_date"] = prior.drop_duplicates(["item_no", "pack", "bottle_volume_ml"]).groupby("item_no").size()
    same_spec = prior.merge(latest.reset_index()[["item_no", "pack", "bottle_volume_ml"]],
                            on=["item_no", "pack", "bottle_volume_ml"])
    price = same_spec.pivot(index="item_no", columns="month", values="price").reindex(index=idx, columns=period)
    rows["p_price"] = price[origin-1]
    rows["p_median3"] = price.iloc[:, -3:].median(axis=1)
    rows["p_change"] = price[origin-1] / price[origin-2] - 1
    per_liter = rows.p_median3 * 1000 / rows.bottle_volume_ml.where(rows.bottle_volume_ml > 0)
    rows["p_relative_per_liter"] = per_liter / per_liter.median()
    rows["month"] = origin
    return rows.reset_index()
