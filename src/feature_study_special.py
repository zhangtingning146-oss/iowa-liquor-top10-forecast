"""Feature ablations, train-only selectors, optimized simple baselines, and historical nesting."""
import itertools
import json
from time import perf_counter

import numpy as np
import pandas as pd

from .cross_category_models import matrix
from .cross_category_screen import score
from .feature_study_data import OUT,CACHE,CODES,PRIMARY,MONTHS
from .feature_study_search import (Study,LAGS,cfg,identity,PILOT,VALID,MAIN)


def grouped(cols):
    return {
        "drop_lag23":[k for k in LAGS[1:3] if k in cols],
        "drop_lag612":[k for k in LAGS[3:] if k in cols],
        "lag1_lag12_only":[k for k in LAGS[1:4] if k in cols],
        "drop_all_lag":[k for k in LAGS if k in cols],
        "drop_means":[k for k in cols if k.startswith("g1_mean")],
        "drop_volatility":[k for k in cols if k.startswith(("g1_sd","g1_std")) or k.endswith("_cv")],
        "drop_growth":[k for k in cols if "growth" in k or "year_vs_recent" in k],
        "minimal_qty":[k for k in cols if k.startswith(("g1_lag","g1_mean","g1_sd","g1_std","g1_growth","g1_prior"))
                       and k not in ("g1_lag1","g1_mean3","g1_mean12")],
        "drop_qty_family":[k for k in cols if k.startswith(("g1_lag","g1_mean","g1_sd","g1_std","g1_growth","g1_prior"))],
        "drop_activity":[k for k in cols if k.startswith(("g1_seen","g1_count")) or k in ("g1_history","g1_recency","g1_top10","g1_top_count","g1_line_frequency")],
        "drop_market":[k for k in cols if k.startswith("g3_")],
        "drop_stores":[k for k in cols if "store" in k and not k.startswith("g3_")],
        "drop_day_week":[k for k in cols if k.startswith(("d_","w_","s_"))],
        "drop_price":[k for k in cols if k.startswith("g7_")],
    }


def corr_select(study,threshold=.95):
    use=study.sets["original"]
    past=study.p[study.p.month.lt("2025-01")]
    numeric=[k for k in use if not k.endswith("vendor")]
    c=past[numeric].corr().abs()
    keep=[]
    for k in use:
        if k not in numeric or not any(other in numeric and c.at[k,other]>=threshold for other in keep):
            keep.append(k)
    return keep


def vif_select(study,threshold=15.):
    from .feature_study_audit import spectrum
    past=study.p[study.p.month.lt("2025-01")]
    key=[k for k in study.sets["original"] if not k.endswith("vendor")]
    vendor=[k for k in study.sets["original"] if k.endswith("vendor")]
    a,_=matrix(past,past.iloc[:1],key,"ridge")
    keep=list(range(len(key)))
    while len(keep)>10:
        names=[key[i] for i in keep]
        sd,vi,*_=spectrum(a[:,keep],names)
        bad=[(v,k) for k,v in vi.items() if v>threshold]
        if not bad:
            break
        _,drop=max(bad)
        keep.remove(key.index(drop))
    return [key[i] for i in keep]+vendor


def selection(study):
    p=study.p[study.p.month.lt("2025-01")]
    cols=study.sets["original"]
    x,_=matrix(p,p.iloc[:1],cols,"ridge")
    from sklearn.linear_model import Lasso,ElasticNet
    numeric=[k for k in cols if not k.endswith("vendor")]
    selections={"corr":corr_select(study),"vif":vif_select(study)}
    for tag,m in [("lasso",Lasso(alpha=1,max_iter=3000,tol=.001)),("elastic",ElasticNet(alpha=1,l1_ratio=.5,max_iter=3000,tol=.001))]:
        m.fit(x,p.actual_qty)
        w=m.coef_
        picks=[k for j,k in enumerate(numeric) if abs(w[j])+abs(w[j+len(numeric)])>1e-8]
        if any(abs(w[2*len(numeric):])>1e-8):
            picks.extend(k for k in cols if k.endswith("vendor"))
        selections[tag]=picks or cols[:8]
    from .feature_study_search import make_model
    x,_=matrix(p,p.iloc[:1],cols,"lgb_reg")
    mod=make_model(cfg("lgb_reg")).fit(x,p.actual_qty)
    importance=mod.booster_.feature_importance(importance_type="gain")
    ranked=sorted(numeric,key=lambda k:(-importance[numeric.index(k)],k))
    selections["tree_gain"]=ranked[:18]
    # Complete a bounded backward/forward search over empirically redundant blocks, using 2025 only.
    start=cols.copy()
    for phase in ("backward","forward"):
        selected=start.copy() if phase=="backward" else study.sets["core10"].copy()
        for _ in range(2):
            candidates=[selected]
            for block in grouped(cols).values():
                part=[k for k in selected if k not in block] if phase=="backward" else list(dict.fromkeys(selected+block))
                if len(part)>=6 and part!=selected and part not in candidates:
                    candidates.append(part)
            s=[cfg("ridge",stage="selection_search",columns=k) for k in candidates]
            best=study.best(s,PILOT)
            if not best or best[0]["columns"]==selected:
                break
            selected=best[0]["columns"]
        selections[phase]=selected
    rows=[]
    for name,cols in selections.items():
        for p in (30,3,100,300):
            v=cfg("ridge",stage=f"select_{name}",params={"alpha":p},columns=cols)
            rows.append(v)
    chosen=study.best(rows,VALID,6)
    study.run_set(chosen,MONTHS[12:])
    study.save("feature_sets",[dict(code=study.code,selector=k,n=len(v),columns="|".join(v)) for k,v in selections.items()])
    study.save("selector_winners",chosen)


def ablate(study,months=MONTHS,complete=True):
    t=perf_counter()
    p=study.p
    original=study.sets["original"]
    confs=[]
    for f in (*MAIN,*(("cat_reg",) if study.code=="1031100" else ())):
        confs +=[cfg(f,stage="original")]
        confs +=[cfg(f,stage="single",drop=[k]) for k in original]
        for label,cols in grouped(original).items():
            if cols:
                confs.append(cfg(f,stage=f"group_{label}",drop=cols))
        for key in ("core10","core18","core26","daily","store","extended","flow"):
            confs.append(cfg(f,key,"complexity"))
    study.run_set(confs,months)
    if not complete:
        study.save("wall_ablation_part_"+months[0],[dict(code=study.code,stage="ablation_part",wall=perf_counter()-t,cache_hits=study.hits)])
        return
    selection(study)
    study.save("wall_ablation",[dict(code=study.code,stage="ablation",wall=perf_counter()-t,cache_hits=study.hits)])
    print(study.code,"ablation done",flush=True)


def baselines(study):
    from .cross_category_data import CACHE as CROSS,MONTHS as ALL,read_parquet,grids
    source=read_parquet(CROSS/"monthly.parquet")
    ids,q,_,_,_=grids(source[source.code.eq(study.code)])
    full=[]
    for m in MONTHS:
        t=study.groups[m]
        j=ALL.index(m)
        h=q[:j,ids.get_indexer(t.item_no)]
        v={}
        for half in (.5,1,1.5,2,3,4,6,9,12):
            v[f"ewm12_H{half}"]=pd.DataFrame(h[-12:]).ewm(halflife=half,adjust=False).mean().iloc[-1].to_numpy()
        for w in (1,2,3,4,5,6,9,12,18,24):
            v[f"mean{w}"]=h[-w:].mean(axis=0)
        for w,power in itertools.product((3,6,9,12),(.5,1,2)):
            v[f"weighted{w}_{power}"]=np.average(h[-w:],axis=0,weights=np.arange(1,w+1)**power)
        for weight in (0,.2,.4,.6,.8,1):
            v[f"season_mix_{weight}"]=weight*h[-12]+(1-weight)*h[-3:].mean(axis=0)
        for ratio in (.2,.5,1.):
            v[f"trend_{ratio}"]=h[-3:].mean(axis=0)+ratio*(h[-3:].mean(axis=0)-h[-6:-3].mean(axis=0))
        old=study.y[str(pd.Period(m)-1)]
        for name,val in v.items():
            row=score(t.item_no.to_numpy(),val,study.y[m],old,len(t))
            full.append(dict(code=study.code,month=m,model=name,**row))
    study.save("baselines",full)


def nested(study):
    choices=[cfg(f,setname,"nested",params,window) for f,setname,params,window in [
       ("ridge","original",{"alpha":a},24) for a in (3,30,300,3000)]+[
       ("ridge","core18",{"alpha":a},w) for a,w in ((3,24),(30,24),(300,36),(30,12))]+[
       ("lgb_reg","original",{},24),("lgb_reg","core18",{},24),
       ("lgb_reg","daily",{"n_estimators":100,"learning_rate":.03},24),
       ("lgb_reg","core18",{"n_estimators":40,"max_depth":3,"num_leaves":7},36),
       ("lgb_rank","original",{},24),("lgb_rank","core18",{},24),
       ("lgb_rank","daily",{"n_estimators":100,"learning_rate":.03},24),
       ("lgb_rank","core18",{"n_estimators":40,"max_depth":3,"num_leaves":7},36)]]
    rows=[]
    for m in MONTHS:
        origins=tuple(str(pd.Period(m)-j) for j in (6,4,2,1))
        for family in MAIN:
            chosen=study.best([s for s in choices if s["family"]==family],origins)
            for s in chosen:
                row=study.evaluate(m,s)
                rows.append(dict(code=study.code,month=m,family=family,hash=identity(s),
                  inner_months=";".join(origins),inner_latest=origins[-1],outer_ndcg=row.get("ndcg"),
                  outer_precision=row.get("precision"),train_last=row.get("train_last"),chosen_config=json.dumps(s)))
    study.save("nested",rows)


def run():
    import argparse
    from threadpoolctl import threadpool_limits
    p=argparse.ArgumentParser()
    p.add_argument("codes",nargs="*",default=CODES)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        for code in args.codes:
            s=Study(code)
            baselines(s)
            nested(s)
            print(code,"baseline and nested done",flush=True)


if __name__=="__main__":
    run()
