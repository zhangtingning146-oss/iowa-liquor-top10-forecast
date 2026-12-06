"""Independent checks for the warmed study and archived comparison."""
import argparse
import json
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ROOT, DB_PATH
from .stage3 import META, digest
from .stage3_data import LOCAL
from .system_study_data import csv, path_sql
from .system_study_models import choose_columns, fit


def audit(a):
    manifest_dir=ROOT/"outputs/stage3/official_2026_11"
    manifest=json.loads((manifest_dir/"manifest.json").read_text(encoding="utf-8"))
    checked={ROOT/k:v for k,v in manifest["data_sha256"].items()}
    checked.update({manifest_dir/k:v for k,v in manifest["file_sha256"].items()})
    checked[ROOT/manifest["model_file"]]=manifest["model_sha256"]
    hashes=[dict(path=str(p.relative_to(ROOT)),expected=v,actual=digest(p)) for p,v in checked.items()]
    for row in hashes:
        row["passed"]=row["actual"]==row["expected"]
    assert all(row["passed"] for row in hashes)
    csv(pd.DataFrame(hashes),a.output,"frozen_checksum_verification")
    with duckdb.connect(str(a.data/"study.duckdb"),read_only=True) as c:
        c.execute(f"ATTACH {path_sql(DB_PATH)} AS history (READ_ONLY)")
        sizes=c.sql("""SELECT count(*) AS orders, count(*) FILTER(WHERE category_code='1022200') AS target,
              count(*) FILTER(WHERE sales_bottles<0) AS negative_all,
              count(*) FILTER(WHERE category_code='1022200' AND sales_bottles<0) AS negative_target
              FROM historical""").fetchone()
        by_month=c.sql("""SELECT strftime(ordered_on,'%Y-%m') AS month,item_no,
                count(DISTINCT (pack,bottle_volume_ml)) AS specs,
                count(*) AS orders FROM historical WHERE category_code='1022200'
                GROUP BY 1,2""").df()
        quality=c.sql("""SELECT source_year,count(*) AS orders,
              count(DISTINCT (ordered_on,item_no,pack,bottle_volume_ml)) AS day_item_spec_keys,
              count(*) FILTER(WHERE state_bottle_cost IS NULL) AS missing_cost,
              count(*) FILTER(WHERE state_bottle_retail IS NULL) AS missing_retail,
              count(*) FILTER(WHERE sales_bottles<0) AS negative_orders,
              count(*) FILTER(WHERE sales_bottles=0) AS zero_orders,
              count(*) FILTER(WHERE sales_bottles>0 AND sales_dollars<=0) AS nonpositive_amount_on_positive_bottles
              FROM historical GROUP BY 1 ORDER BY 1""").df()
    csv(quality,a.output,"order_quality_by_year")
    csv(by_month[by_month.specs.gt(1)],a.output,"within_month_spec_changes")
    with duckdb.connect() as c:
        old=c.execute("SELECT * FROM read_parquet(?) WHERE month<?",[str(LOCAL/"panel_v3.parquet"),"2026-11"]).df()
        new=c.execute("SELECT * FROM read_parquet(?)",[str(a.data/"features.parquet")]).df()

    assert old[["month","item_no","recorded_bottles","actual_rank"]].sort_values(["month","item_no"]).reset_index(drop=True).equals(
           new[["month","item_no","recorded_bottles","actual_rank"]].sort_values(["month","item_no"]).reset_index(drop=True))
    old=old.sort_values(["month","item_no"]).reset_index(drop=True)
    new=new.sort_values(["month","item_no"]).reset_index(drop=True)
    columns=[k for k in old if k not in META and k!="vendor"]
    enc=ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),StandardScaler()),columns),
        ("vendor",OneHotEncoder(handle_unknown="ignore",min_frequency=5,sparse_output=False),["vendor"])])
    x=enc.fit_transform(old)
    imp=enc.named_transformers_["numeric"].named_steps["simpleimputer"]
    actual=imp.transform(old[columns])[:,:len(columns)]
    paired=[("d_qty_lag"+str(i),"g1_lag"+str(i)) for i in (1,2,3,6,12)]
    paired += [("d_avg"+str(i),"g1_mean"+str(i)) for i in (3,6,12)]
    paired += [("s_stores","g1_stores1"),("s_mean3","g1_stores3"),("d_share","g1_share1")]
    out=[]
    for a_col,b_col in paired:
        i=columns.index(a_col); z=actual[:,i]; y=new[b_col].to_numpy()
        missing=old[a_col].isna().to_numpy()
        out.append(dict(archived=a_col,new=b_col,rows=len(y),archived_missing=int(missing.sum()),
             archived_actual_fill=imp.statistics_[i],new_missing=int(np.isnan(y).sum()),old_missing_now_zero=int((missing&(y==0)).sum()),
             old_missing_now_nonzero=int((missing&(y!=0)).sum()),old_known_values_changed=int((~missing&~np.isclose(z,y)).sum()),
             changed_before_scaling=int((~np.isclose(z,y)).sum())))
    csv(pd.DataFrame(out),a.output,"model_input_comparison")
    mask=old[columns].isna()
    market=pd.read_csv(a.data/"market_monthly_statistics.csv")
    pre=pd.read_csv(a.data/"2021_month_coverage.csv")
    flow=[
        ("2021 accepted official rows",int(pre.rows.sum()),0,0),
        ("2022-2026 Oct archive rows",sizes[0]-pre.rows.sum(),0,0),
        ("union dated official rows",sizes[0],int(pre.rows.sum()),0),
        ("category orders",sizes[1],0,sizes[0]-sizes[1]),
        ("aggregate category orders by SKU × month",len(by_month),0,sizes[1]-len(by_month)),
        ("original category labeled rows after entering candidate pool",int(old.actual_observed.sum()),0,0),
        ("zero observed flow labels on unchanged candidates",len(old),int(old.actual_rank.isna().sum()),0),
    ]
    csv(pd.DataFrame(flow,columns=["operation","rows","added_vs_documented_stage","removed_or_aggregated"]),
        a.output,"data_processing_counts")
    core=choose_columns(new,"D")
    test=new[new.month.eq("2026-10")]
    train=new[new.month.between("2024-10","2026-09")]
    _,new_encoder=fit("ridge",train,test,core,"bottles",24)
    z=new_encoder.transform(new[core])
    qual=[
        dict(scope="archived 52-label-month matrix",n=len(old),input_columns=len(columns)+1,model_columns=x.shape[1],
             imputed_cells=int(mask.to_numpy().sum()),imputed_rows=int(mask.any(axis=1).sum()),nonfinite=int((~np.isfinite(x)).sum())),
        dict(scope="new D numeric/categorical core, transformed with Oct 2026 legal 24m encoder",n=len(new),
             input_columns=len(core),model_columns=z.shape[1],imputed_cells=0,imputed_rows=0,nonfinite=int((~np.isfinite(z)).sum()))
    ]
    csv(pd.DataFrame(qual),a.output,"model_matrix_quality")
    csv(new.loc[new.optional_price.isna(),["month","item_no","item_name","g2_pack","g2_ml","optional_price_reason"]],
        a.output,"price_unavailable_cases")
    csv(by_month[by_month.month.ge("2022-07")].groupby("month").specs.agg(rows="size",multi_spec=lambda z:z.gt(1).sum()).reset_index(),
        a.output,"spec_profile_by_month")
    dates=pd.to_datetime(market.month)
    fig,axes=plt.subplots(2,1,figsize=(8.5,5),sharex=True,layout="constrained")
    for field,name in (("state_bottles","All spirits"),("target_bottles","100% agave tequila")):
        vals=market[field+"_sum12"]; axes[0].plot(dates,100*vals/vals.dropna().iloc[0],label=name)
    axes[0].set_ylabel("Trailing 12-month volume index"); axes[0].legend(frameon=False)
    axes[1].plot(dates,100*market.category_share,label="Monthly tequila share",color="#187c80",alpha=.5)
    axes[1].plot(dates,100*(market.target_bottles_sum12/market.state_bottles_sum12),label="Trailing 12-month share",color="#174d4f")
    axes[1].set_ylabel("Share of net bottles (%)"); axes[1].legend(frameon=False)
    for ax in axes: ax.grid(axis="y",alpha=.22)
    fig.savefig(a.output/"market_trends.png",dpi=160)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    audit(args)


if __name__=="__main__":
    main()
