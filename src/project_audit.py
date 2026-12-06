"""Read-only source and model audit. Fits preprocessing only and writes new CSVs."""
import argparse
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import stage3 as s3
from .build_dataset import reader_for
from .config import DB_PATH, INTERIM, ROOT, SALES_SOURCES
from .stage3_data import LINES, LOCAL


def export(frame, out, name):
    frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")


def raw_audit(con, out):
    provenance = json.loads((ROOT/"outputs/source_manifest.json").read_text(encoding="utf-8"))
    types = con.execute("DESCRIBE transactions").fetchall()
    db_types = {("im_desc" if name == "item_name" else name): typ
                for name, typ, *_ in types if name != "source_year"}
    fields, members = [], []
    for entry in provenance["sales"]:
        year = entry["year"]
        reader = reader_for(INTERIM/f"sales_{year}")
        source = {name: typ for name, typ, *_ in con.sql(f"DESCRIBE SELECT * FROM {reader}").fetchall()}
        for record in entry["members"]:
            path = ROOT/record["path"]
            digest = s3.digest(path)
            single = reader.replace(f"*{path.suffix}",path.name)
            rows = con.sql(f"SELECT count(*) FROM {single}").fetchone()[0]
            members.append(dict(year=year,path=record["path"],rows=rows,bytes=path.stat().st_size,
                                expected_sha256=record["sha256"],sha256=digest,
                                hash_match=digest.lower()==record["sha256"].lower()))
        aggregates = ["count(*)"]
        keys = list(dict.fromkeys([*db_types,*source]))
        for field in keys:
            ref = f'"{field}"'
            typ = db_types.get(field,"VARCHAR")
            if field not in source:
                aggregates.extend(["count(*)","0","0","0","0","0"])
                continue
            present = f"{ref} IS NOT NULL AND trim(cast({ref} as varchar)) NOT IN ('', 'null')"
            number = f"try_cast({ref} AS DOUBLE)"
            conversion = f"try_cast({ref} AS {typ})"
            aggregates.extend([f"count(*) FILTER (WHERE NOT ({present}))",
                               f"count(*) FILTER (WHERE {number}=0)" if typ not in ("DATE","VARCHAR") else
                               f"count(*) FILTER (WHERE trim(cast({ref} AS VARCHAR))='0')",
                               f"count(*) FILTER (WHERE {number}<0)" if typ not in ("DATE","VARCHAR") else "NULL",
                               f"count(*) FILTER (WHERE {present} AND {conversion} IS NULL)",
                               f"count(*) FILTER (WHERE {number} IS NOT NULL AND NOT isfinite({number}))"
                               if typ not in ("DATE","VARCHAR") else "NULL",
                               f"count(*) FILTER (WHERE isfinite({number}) AND {number}<>trunc({number}))"
                               if typ=="BIGINT" else "NULL"])
        row = con.sql(f"SELECT {','.join(aggregates)} FROM {reader}").fetchone()
        assert row[0] == entry["expected_rows"]
        for i,field in enumerate(keys):
            missing,zero,negative,invalid,nonfinite,fractional = row[1+i*6:7+i*6]
            fields.append(dict(year=year,field=field,parsed_source_type=source.get(field,"ABSENT"),
                               database_type=db_types.get(field,"NOT_IMPORTED"),rows=row[0],missing=missing,
                               missing_rate=missing/row[0],zero=zero,negative=negative,
                               invalid_cast=invalid,nonfinite=nonfinite,fractional_integer=fractional))
    export(pd.DataFrame(fields),out,"field_missingness")
    export(pd.DataFrame(members),out,"source_members")
    assert all(r["hash_match"] for r in members)


def transactions(con,out):
    for label, field in (("year","source_year"),("month","date_trunc('month',ordered_on)::DATE")):
        frame = con.sql(f"""SELECT {field} AS period, count(*) AS rows,
              count(DISTINCT item_no) AS items,count(DISTINCT store_no) AS stores,
              min(ordered_on) AS first_date,max(ordered_on) AS last_date
              FROM transactions GROUP BY 1 ORDER BY 1""").df()
        export(frame,out,f"transactions_by_{label}")
    export(con.sql("""
      SELECT source_year, count(*) AS rows,count(DISTINCT invoice_id) AS invoice_ids,
        count(*)-count(DISTINCT (invoice_id,ordered_on,store_no,item_no,sales_bottles,sales_dollars)) AS repeated_composite,
        count(*) FILTER(WHERE NOT regexp_full_match(item_no,'[0-9]+')) AS nonnumeric_items,
        count(*) FILTER(WHERE NOT regexp_full_match(store_no,'[0-9]+')) AS nonnumeric_stores,
        count(*) FILTER(WHERE category_code IS NOT NULL AND NOT regexp_full_match(category_code,'[0-9]{7}')) AS nonstandard_categories,
        count(*) FILTER(WHERE category_code IS NULL) AS missing_category,
        count(*) FILTER(WHERE year(ordered_on)<>source_year) AS wrong_year,
        count(*) FILTER(WHERE sales_bottles<0) AS negative_bottle_rows,
        count(*) FILTER(WHERE sign(sales_bottles)<>sign(sales_dollars)) AS sign_mismatch,
        min(sales_bottles) AS min_bottles,max(sales_bottles) AS max_bottles,
        min(sales_dollars) AS min_dollars,max(sales_dollars) AS max_dollars
      FROM transactions GROUP BY 1 ORDER BY 1
    """).df(),out,"transaction_keys")
    con.execute("CREATE TEMP VIEW audited_lines AS "+LINES)
    export(con.sql("""
      SELECT year(ordered_on) AS yr,is_return,count(*) AS rows,count(txn_price) AS usable_ratio,
        count(abs_error) AS comparable,count(*) FILTER(WHERE price_mismatch) AS gt_cent,
        min(txn_price) AS min_ratio,median(txn_price) AS median_ratio,max(txn_price) AS max_ratio,
        median(abs_error) AS median_error,quantile_cont(abs_error,0.95) AS p95_error,
        sum(sales_bottles) AS net_bottles,sum(sales_dollars) AS net_amount
      FROM audited_lines GROUP BY ALL ORDER BY 1,2
    """).df(),out,"price_and_returns")
    export(con.sql("""
      WITH target AS (SELECT DISTINCT item_no FROM audited_lines), per_item AS (
       SELECT item_no,count(DISTINCT item_name) AS names,
         count(DISTINCT (pack,bottle_volume_ml)) AS specs,count(DISTINCT vendor_number) AS vendors,
         count(DISTINCT category_code) AS categories
       FROM transactions SEMI JOIN target USING(item_no) GROUP BY 1)
      SELECT * FROM per_item WHERE greatest(names,specs,vendors,categories)>1 ORDER BY item_no
    """).df(),out,"identity_changes")


def model_audit(con,out):
    panel = con.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",
                        [str(LOCAL/"panel_v3.parquet")]).df()
    manifest = json.loads((ROOT/"outputs/stage3/official_2026_11/manifest.json").read_text())
    names = manifest["feature_columns"]
    numeric = [name for name in names if name!="vendor"]
    original = pd.read_csv(ROOT/"outputs/stage3/monthly_metrics.csv",dtype={"window":str})
    fits, stats = [], []
    variants = {"no_price":("p_",),"no_stores":("s_",),
                "no_demand":("d_","history_count","previous_top10","recency"),
                "demand_only":("p_","s_","vendor","pack","bottle_volume_ml","spec_count")}
    original = original[original.model.isin(s3.FAMILIES)]
    earliest = panel.month.min()
    def start(row):
        return earliest if row.window=="all" else max(earliest,str(pd.Period(row.month)-int(row.window)))
    original = original.assign(start=original.apply(start,axis=1))
    schedule = original[["month","model","variant","start"]].drop_duplicates()
    schedule = pd.concat([schedule,pd.DataFrame([dict(month="2026-11",model="ridge",
                                                      variant="full",start=earliest)])],ignore_index=True)
    bundle = joblib.load(ROOT/manifest["model_file"])
    assert bundle["columns"]==names
    cache = {}
    for fold in schedule.itertuples(index=False):
        train = panel[panel.month.ge(fold.start)&panel.month.lt(fold.month)]
        target = panel[panel.month.eq(fold.month)]
        cols = [c for c in numeric if not c.startswith(variants.get(fold.variant,()))]
        key = (fold.month,fold.start,fold.variant)
        if key not in cache:
            imp = s3.SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True)
            a = imp.fit_transform(train[cols])
            b = imp.transform(target[cols])
            if fold.month=="2026-11":
                pinned = bundle["fitted"][0].named_transformers_["numeric"].named_steps["simpleimputer"]
                np.testing.assert_allclose(pinned.statistics_,imp.statistics_)
                np.testing.assert_array_equal(pinned.indicator_.features_,imp.indicator_.features_)
            cache[key]=(imp,a,b)
        imp,a,b=cache[key]
        fits.append(dict(month=fold.month,model=fold.model,variant=fold.variant,train_start=fold.start,
                         train_end=train.month.max(),train_months=train.month.nunique(),train_rows=len(train),
                         prediction_rows=len(target),indicator_columns=len(imp.indicator_.features_),
                         all_empty=int(train[cols].isna().all().sum())))
        for role,frame,result in (("train",train,a),("target",target,b)):
            for i,col in enumerate(cols):
                values = result[:,i]
                missing = int(frame[col].isna().sum())
                stats.append(dict(month=fold.month,model=fold.model,variant=fold.variant,start=fold.start,
                                  role=role,feature=col,rows=len(frame),missing=missing,
                                  missing_rate=missing/len(frame),filled=missing,median_fit=imp.statistics_[i],
                                  all_empty_train=train[col].isna().all(),indicator=i in imp.indicator_.features_,
                                  min_after=values.min(),q05_after=np.quantile(values,.05),
                                  median_after=np.median(values),q95_after=np.quantile(values,.95),max_after=values.max()))
            if not "vendor".startswith(variants.get(fold.variant,())):
                stats.append(dict(month=fold.month,model=fold.model,variant=fold.variant,start=fold.start,
                                  role=role,feature="vendor",rows=len(frame),missing=int(frame.vendor.isna().sum()),
                                  missing_rate=frame.vendor.isna().mean(),filled=0,
                                  unknown_vendor=int((~frame.vendor.isin(train.vendor)).sum())))
    export(pd.DataFrame(stats),out,"feature_imputation")
    export(pd.DataFrame(fits),out,"fold_inventory")
    assert panel.source_max_month.lt(panel.month).all()
    export(panel.groupby("month").agg(rows=("item_no","size"),observed=("actual_observed","sum"),
        zero_labels=("recorded_bottles",lambda x:x.eq(0).sum()),
        negative_labels=("recorded_bottles",lambda x:x.lt(0).sum())).reset_index(),out,"panel_by_month")
    items = panel[panel.month.lt("2026-11")].merge(
        con.sql("SELECT item_no,first_month,last_month FROM tequila_item_lifecycle").df(),on="item_no")
    items["position"] = np.select([items.month<items.first_month.dt.strftime("%Y-%m"),
                                   items.month>items.last_month.dt.strftime("%Y-%m")],
                                  ["before_first","after_last_in_snapshot"],default="inside_observed_span")
    export(items.groupby(["position","actual_observed"]).size().rename("rows").reset_index(),out,"panel_gaps")
    rankcheck = con.sql("""
        WITH s AS (SELECT date_trunc('month',ordered_on)::DATE AS month,item_no,
                   sum(sales_bottles) AS b, round(sum(sales_dollars),2) AS amount
                   FROM audited_lines GROUP BY ALL),
        r AS (SELECT *,row_number() OVER(PARTITION BY month ORDER BY b DESC,amount DESC,item_no) AS rk FROM s)
        SELECT count(*) AS observed, count(*) FILTER(WHERE monthly_rank<>rk) AS rank_differences,
          count(*) FILTER(WHERE (monthly_rank<=10)<>(rk<=10)) AS top10_membership_differences
        FROM r JOIN tequila_item_month USING(month,item_no)
    """).df()
    export(rankcheck,out,"rank_reconciliation")
    rows = []
    for table in ["transactions","products","stores","tequila_transactions","tequila_item_month",
                  "tequila_panel","modeling_monthly","features_2026_11","tequila_top10"]:
        rows.append((table,con.sql(f"SELECT count(*) FROM {table}").fetchone()[0]))
    rows.extend([("legacy_synthetic_months",con.sql("SELECT count(*) FROM tequila_panel WHERE NOT is_observed").fetchone()[0]),
                 ("stage3_panel",len(panel)),("stage3_historical_candidates",len(items)),
                 ("stage3_observed_labels",int(items.actual_observed.sum())),
                 ("stage3_targets_without_orders",int((~items.actual_observed.astype(bool)).sum())),
                 ("stage3_frozen_candidates",int(panel.month.eq("2026-11").sum())),("frozen_top10",10)])
    export(pd.DataFrame(rows,columns=["stage","rows"]),out,"flow_measured")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    with duckdb.connect(str(DB_PATH),read_only=True) as con:
        print("Archive and source field audit",flush=True)
        raw_audit(con,args.output)
        print("Transaction audit",flush=True)
        transactions(con,args.output)
        print("Preprocessor audit, no model fits",flush=True)
        model_audit(con,args.output)


if __name__=="__main__":
    main()
