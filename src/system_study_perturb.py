"""Inject counterfactual future records without touching any official input."""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

from .config import DB_PATH
from .system_study_data import csv, features, market, path_sql


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","output","actual"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with duckdb.connect(str(args.data/"study.duckdb"),read_only=True) as c:
        c.execute(f"ATTACH {path_sql(DB_PATH)} AS history (READ_ONLY)")
        bulk,items=market(c,args.output,args.actual)
        c.execute("""CREATE TEMP TABLE injected AS
           SELECT * REPLACE (DATE '2026-10-15' AS ordered_on, 8000000 AS sales_bottles,
                800000000 AS sales_dollars, 12345 AS bottle_volume_ml, 73 AS pack)
           FROM study.historical WHERE category_code='1022200' LIMIT 1""")
        c.execute("""INSERT INTO injected SELECT * REPLACE(DATE '2026-12-12' AS ordered_on) FROM injected""")
        c.execute("""CREATE TEMP VIEW historical AS
            SELECT * FROM study.historical UNION ALL SELECT * FROM injected""")
        clone_bulk=bulk.copy()
        clone_bulk.loc[clone_bulk.month.eq("2026-10"),["target_bottles","state_bottles"]]+=8000000
        extra=items.iloc[[0]].copy().assign(month="2026-12",item_no="future item")
        clone_items=pd.concat([items,extra],ignore_index=True)
        perturbed=features(c,args.output,clone_bulk,clone_items)
        original=c.execute("SELECT * FROM read_parquet(?)",[str(args.data/"features.parquet")]).df()
    cols=["month","item_no"]+[k for k in original if k.startswith(("g1_","g2_","g3_","g4_","base_")) or k=="optional_price"]
    pd.testing.assert_frame_equal(original[cols],perturbed[cols],check_dtype=False)
    changes=int((original.label_share!=perturbed.label_share).sum())
    assert changes>0
    csv(pd.DataFrame([
        dict(check="October target transaction and spec plus December future transaction and spec",passed=True,
             rows_compared=len(perturbed),columns_compared=len(cols),target_label_share_cells_changed=changes,
             source="temporary in-memory perturbation; excludes target rows from training and features")
    ]),args.output,"future_input_perturbation")


if __name__=="__main__":
    main()
