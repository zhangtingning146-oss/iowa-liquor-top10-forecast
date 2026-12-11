"""Supplementary comparisons for feature attribution and model robustness."""
import argparse
import itertools
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cross_category_data import CACHE as CROSS
from .cross_category_screen import score
from .feature_study_data import CACHE,CODES,PRIMARY,MONTHS,read_parquet
from .feature_study_search import Study,PILOT,VALID,cfg,identity,make_model
from .feature_study_special import grouped


def diagnostics(s):
    cols=s.sets["extended"]
    configs=[]
    for f in ("ridge","lgb_reg","lgb_rank"):
        configs.append(cfg(f,"extended","extended_original"))
        for key in ("drop_day_week","drop_price","drop_stores","drop_market","drop_activity"):
            gone=grouped(cols)[key]
            if gone:
                configs.append(cfg(f,"extended","group_extended_"+key,drop=gone))
    s.run_set(configs,MONTHS)
    if s.code=="1031100":
        native=[cfg("cat_native","daily","cat_native",p) for p in ({},
            {"depth":3,"iterations":100,"learning_rate":.07},{"depth":4,"iterations":40,"l2_leaf_reg":10})]
        chosen=s.best(native,VALID,2)
        s.run_set(chosen,MONTHS[12:])
    formulas=[]
    f=s.p[s.p.month.lt("2025-01")]
    sets={
      "mean3=(lag1+lag2+lag3)/3":(f.g1_mean3,(f.g1_lag1+f.g1_lag2+f.g1_lag3)/3,"exact linear"),
      "g5_growth=new-stopped":(f.g5_growth,f.g5_new-f.g5_stopped,"exact linear"),
      "g5_intensity=positive28/lines28":(f.g5_intensity,f.d_positive28/f.g5_lines.where(f.g5_lines.ne(0)),"derived nonlinear"),
      "g7_change=price28-price90":(f.g7_change,f.price_change,"same as original price construction"),
    }
    if "g1_growth3_vs6" in f:
        sets["growth3_vs6=(mean3-mean6)/(1+abs(mean6))"]=(f.g1_growth3_vs6,
            (f.g1_mean3-f.g1_mean6)/(1+f.g1_mean6.abs()),"derived nonlinear")
    for label,(x,y,kind) in sets.items():
        diff=(x-y).abs().dropna()
        formulas.append(dict(code=s.code,formula=label,type=kind,known=len(diff),max_abs=diff.max(),over_1e_8=int(diff.gt(1e-8).sum())))
    s.save("formula_checks",formulas)


def permutation(s):
    rows=[]
    spec=cfg("lgb_reg","extended")
    for m in MONTHS:
        ta,tr,x,z,cols=s.data(m,spec)
        mod=make_model(spec).fit(x,tr.actual_qty)
        truth=s.y[m]; old=s.y[str(pd.Period(m)-1)]
        ids=ta.item_no.to_numpy()
        base=score(ids,mod.booster_.predict(z,num_threads=1),truth,old,len(ta))
        num=[k for k in cols if not k.endswith("vendor")]
        for group,selected in grouped(cols).items():
            ix=[num.index(k) for k in selected if k in num]
            if not ix:
                continue
            for seed in (42,43):
                rng=np.random.default_rng(seed)
                q=z.copy()
                q[:,ix]=q[rng.permutation(len(q))[:,None],ix]
                metrics=score(ids,mod.booster_.predict(q,num_threads=1),truth,old,len(ta))
                rows.append(dict(code=s.code,month=m,group=group,seed=seed,features=len(ix),
                    delta_ndcg=base["ndcg"]-metrics["ndcg"],delta_precision=base["precision"]-metrics["precision"]))
        s.memo.clear()
    s.save("permutation",rows)


def robustness(s):
    path=CROSS/f"pred_{s.code}.parquet"
    f=read_parquet(path)
    use=f[f.model.isin(("ridge_daily","lgb_reg","dual","ewm","year"))]
    wide=use.pivot(index=["month","item_no"],columns="model",values="value").reset_index().merge(
        s.p[["month","item_no","past_rank","actual_qty","mase_scale","rmsse_scale"]],on=["month","item_no"],validate="1:1")
    rows=[]
    for year,cohort in itertools.product(("2025","2026"),("top5","boundary")):
        z=wide[wide.month.str.startswith(year)&(wide.past_rank.le(5) if cohort=="top5" else wide.past_rank.between(8,15))]
        for method,base in itertools.product(("ridge_daily","lgb_reg","dual"),("ewm","year")):
            e=(z[method]-z.actual_qty).abs()
            b=(z[base]-z.actual_qty).abs()
            a=z.assign(e=e,b=b,gain=b-e)
            remove=a.gain.abs().nlargest(2).index
            for label,v in [("complete",a),("largest_two_abs_deltas",a.drop(remove))]+[
                (f"omit_sku:{i}",a[a.item_no.ne(i)]) for i in a.item_no.unique()]+[
                (f"omit_month:{m}",a[a.month.ne(m)]) for m in a.month.unique()]:
                known=v.mase_scale.gt(0)
                d=v.rmsse_scale.gt(0)
                rows.append(dict(code=s.code,year=year,cohort=cohort,model=method,reference=base,scope=label,n=len(v),
                     fva=1-v.e.sum()/v.b.sum() if v.b.sum() else np.nan,
                     mase=v.loc[known,"e"].div(v.loc[known,"mase_scale"]).mean(),
                     baseline_mase=v.loc[known,"b"].div(v.loc[known,"mase_scale"]).mean(),
                     rmsse=np.sqrt(v.loc[d,"e"].pow(2).div(v.loc[d,"rmsse_scale"]).mean()),
                     baseline_rmsse=np.sqrt(v.loc[d,"b"].pow(2).div(v.loc[d,"rmsse_scale"]).mean())))
    s.save("sku_robustness",rows)


def seeds(s,families=("lgb_reg","lgb_rank","cat_reg","cat_native")):
    from .feature_study_report import collect,dev_scores
    m,conf,*_=collect()
    all_=dev_scores(m[m.code.eq(s.code)])
    for f,g in all_[all_.family.isin(families)].groupby("family"):
        valid=g[g.hash.map(lambda x:not conf[s.code,x]["drop"] and conf[s.code,x]["columns"] is None and conf[s.code,x]["seed"]==42)]
        if valid.empty:
            continue
        key=valid.hash.iloc[0]
        raw={k:v for k,v in conf[s.code,key].items() if k!="all_stages"}
        s.run_set([{**raw,"seed":n,"stage":"random_seed"} for n in (42,43,44)],MONTHS)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("extras","seeds"))
    p.add_argument("codes",nargs="*",default=CODES)
    p.add_argument("--families",default="lgb_reg,lgb_rank,cat_reg,cat_native")
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for code in a.codes:
            s=Study(code)
            print(code,a.part,flush=True)
            if a.part=="extras":
                diagnostics(s)
                if not (CACHE/f"{code}_permutation.csv").exists():
                    permutation(s)
                robustness(s)
            else:
                seeds(s,tuple(a.families.split(",")))


if __name__=="__main__":
    main()
