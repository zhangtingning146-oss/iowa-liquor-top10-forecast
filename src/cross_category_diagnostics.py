"""Cross-code checks for isolated gaps, candidate misses and historical recipe reference."""
import numpy as np
import pandas as pd

from .cross_category_data import CACHE,MONTHS,WH,extract,read_parquet
from .cross_category_report import read
from .cross_category_screen import save


def run():
    log=[]
    extract(log,reuse=True)
    save(log,"data_cache_read_runtime")
    train=read("model_training_runtime")
    methods=[]
    for (name,family),g in train.groupby(["model","family"]):
        alpha=(20 if name=="ridge_gate" else 100 if name=="tune_ridge_alpha100" else 30) if family=="ridge" else np.nan
        depth=(4 if name=="tune_lgb_shallow" else 5) if family!="ridge" else np.nan
        objective=("binary relevance" if name=="tune_lambda_binary" else "linear Top10 relevance") if family=="lgb_rank" else "squared loss"
        if name=="ridge_gate":
            objective="bounded historical mixing weight"
        if name=="joint_domain_correction":
            objective="past target residual relative to EWM"
        methods.append(dict(model=name,family=family,objective=objective,ridge_alpha=alpha,depth=depth,
           tree_count=(40 if name=="tune_lgb_shallow" else 60) if family!="ridge" else np.nan,
           tree_regularization=(6 if name=="tune_lgb_shallow" else 3) if family!="ridge" else np.nan,
           training_month_min=g.months.min(),training_month_max=g.months.max(),
           input_columns_min=g.inputs_raw.min(),input_columns_max=g.inputs_raw.max(),
           seed=42,threads=2,device="CPU",source="cross_category_models.py and system_study_models.model_for"))
    save(methods,"experiment_configurations")
    data=read_parquet(CACHE/"monthly.parquet")
    official=data[data.code.ne(WH)&data.item_no.notna()]
    by={(m,i):g for (m,i),g in official.groupby(["month","item_no"],sort=False)}
    gaps=read("category_zero_gap_cases",converters={"item_no":str})
    evidence=[]
    for row in gaps.itertuples(index=False):
        other=by.get((row.month,row.item_no))
        if other is not None and row.code!=WH:
            other=other[other.code.ne(row.code)]
        if row.code==WH and other is not None:
            other=other[~other.code.str.startswith("101")]
        evidence.append(dict(**row._asdict(),other_code_record=other is not None and len(other)>0,
              other_codes=";".join(other.code.unique()) if other is not None else "",
              other_code_net=other.net.sum() if other is not None and len(other) else np.nan))
    save(evidence,"category_zero_gap_crosscode")
    cov=read("category_candidate_coverage")
    r=read_parquet(CACHE/"truth.parquet")
    mostly=r.set_index(["code","month","item_no"])
    hist=data.set_index(["code","month","item_no"])
    out=[]
    for row in cov[cov.missing.notna()&cov.month.ge("2025-01")].itertuples(index=False):
        j=MONTHS.index(row.month)
        for sku in row.missing.split(";"):
            actual=mostly.loc[(row.code,row.month,sku)]
            history=[]
            for old_m in MONTHS[max(0,j-18):j]:
                key=(row.code,old_m,sku)
                if key in hist.index:
                    previous=hist.loc[key]
                    history.append(f"{old_m}:{previous.net:g} bottles/{previous.stores:g} stores")
            out.append(dict(code=row.code,month=row.month,window=row.window,item_no=sku,actual_rank=actual["rank"],
                            actual_qty=actual.qty,prior_18_months_order_history=";".join(history)))
    save(out,"category_candidate_misses")
    a=pd.read_csv("outputs/priority_focused_study/ranking_model_comparison.csv")
    a=a[a.model.isin(["ewm","ridge_flow","ridge_lean","lgb_reg_daily","lambda_enhanced","lambda/uniform1/standard/24/dynamic","ridge_gate","dual_global_heads"])].copy()
    b=read("category_model_comparison")
    b=b[b.code.eq("1022200")]
    maps={"ridge_lean":"ridge_daily","lgb_reg_daily":"lgb_reg","lambda/uniform1/standard/24/dynamic":"lambda_specialist","dual_global_heads":"dual"}
    a["matched_family"]=a.model.replace(maps)
    a["year"]=a.split.str[-4:].astype(int)
    z=a.merge(b,left_on=["matched_family","year"],right_on=["model","split"],suffixes=("_legacy","_adapted"))
    save(z[["year","model_legacy","model_adapted","precision_legacy","precision_adapted","ndcg_legacy","ndcg_adapted"]],
        "agave_legacy_recipe_reference")


if __name__=="__main__":
    run()
