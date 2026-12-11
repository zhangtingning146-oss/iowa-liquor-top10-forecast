"""Consolidate immutable trial checkpoints and select using development results only."""
import argparse
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from .adaptive_results import paired_stats
from .feature_study_data import OUT,CACHE,CODES,MONTHS,load
from .feature_study_search import Study,cfg,identity


def save(name,frame):
    pd.DataFrame(frame).to_csv(OUT/(name+".csv"),index=False)


def collect():
    rows={}; specs={}; stage={}; detail={}; duplicate=0; physical=set(); measured=0.; physical_ok=0
    for f in sorted(CACHE.glob("trials_*.sqlite")):
        with sqlite3.connect(f) as db:
            stages={}
            for h,s in db.execute("select hash,stage from stages"):
                stages.setdefault(h,set()).add(s)
            for h,m,j,r in db.execute("select hash,month,spec,result from trials"):
                rec=json.loads(r)
                s=json.loads(j)
                c=rec["code"]
                k=(c,h,m)
                token=(c,h,m,hashlib.sha256(r.encode()).digest())
                if token not in physical:
                    physical.add(token)
                    if rec["status"]=="ok":
                        physical_ok+=1
                        measured+=rec["train_seconds"]
                sk=(c,h)
                stage.setdefault(sk,set()).update(stages.get(h,{s["stage"]}))
                specs[sk]=s
                if k in rows:
                    duplicate+=1
                    if rows[k]["status"]=="ok" or rec["status"]!="ok":
                        continue
                errors=rec.pop("errors",{})
                detail[k]=errors
                for g,label in (("all",""),("last5","top5_"),("last8_15","edge_")):
                    if g in errors:
                        rec.update({label+n:errors[g][n] for n in ("mae","mase","rmsse")})
                keep=rec.pop("feature_support",None)
                if keep is not None:
                    rec["feature_support"]="|".join(k for k,v in keep.items() if v)
                rows[k]=rec
    for sk,s in specs.items():
        s["all_stages"]=";".join(sorted(stage[sk]))
    p=pd.DataFrame(rows.values())
    assert (p[p.status.eq("ok")].train_last<p[p.status.eq("ok")].month).all()
    assert p.month.max()<="2026-10"
    return p,specs,stage,detail,duplicate,physical_ok,measured


def dev_scores(m):
    clean=m[m.status.eq("ok") & m.converged.eq(True)]
    a=clean[clean.month.str.startswith("2025")].groupby(["code","hash","family"],as_index=False).agg(
        validation_months=("month","nunique"),ndcg=("ndcg","mean"),precision=("precision","mean"),
        entrant_hits=("entrant_hits","sum"),mae=("mae","mean"))
    return a[a.validation_months.eq(12)].sort_values(["code","ndcg","precision","hash"],ascending=[True,False,False,True])


def baseline_summary():
    b=pd.concat([pd.read_csv(f,dtype={"code":str}) for f in sorted(CACHE.glob("*_baselines.csv"))],ignore_index=True)
    save("baseline_parameter_search",b)
    s=b[b.month.str.startswith("2025")].groupby(["code","model"],as_index=False).agg(
        ndcg=("ndcg","mean"),precision=("precision","mean"),months=("month","size"))
    chosen=s[s.months.eq(12)].sort_values(["code","ndcg","precision","model"],ascending=[True,False,False,True]).drop_duplicates("code")
    return b,chosen.set_index("code").model


def report(final=True):
    m,spec,stages,errors,duplicate,physical_ok,measured=collect()
    b,base=baseline_summary()
    cfgs=pd.DataFrame([dict(code=c,hash=h,**{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in s.items()})
                       for (c,h),s in spec.items()])
    save("experiment_configurations",cfgs)
    m=m.merge(cfgs[["code","hash","set","window","all_stages","seed","params"]],on=["code","hash"],validate="many_to_one")
    save("complete_trial_ledger",m)
    summary=m[m.status.eq("ok")&m.month.isin(MONTHS)].assign(split=lambda x:x.month.str[:4])
    agg=summary.groupby(["code","hash","family","split"],as_index=False).agg(
        n=("month","size"),precision=("precision","mean"),ndcg=("ndcg","mean"),exact=("exact","mean"),
        entrant_hits=("entrant_hits","sum"),entrants=("entrants","sum"),exits=("exits","sum"),exit_hits=("exit_hits","sum"),
        top20_hits=("top20_hits","mean"),true_top10_in20=("top20_top10_hits","mean"),candidate_hits=("candidate_hits","mean"),
        minimum_ndcg=("ndcg","min"),mae=("mae","mean"),mase=("mase","mean"),top5_mae=("top5_mae","mean"),
        edge_mae=("edge_mae","mean"),train_seconds=("train_seconds","sum"),nonconverged=("converged",lambda s:(s==False).sum()))
    agg=agg.merge(cfgs,on=["code","hash","family"],validate="many_to_one")
    agg["entrant_recall"]=agg.entrant_hits/agg.entrants
    agg["exit_recall"]=agg.exit_hits/agg.exits
    for name,tag in [
       ("single_feature_ablation",r"(?:^|;)single(?:;|$)"),("grouped_feature_ablation","group_"),
       ("lag_feature_ablation","group_drop_lag|group_lag1|group_drop_all_lag|group_drop_means|group_drop_volatility|group_drop_growth|group_minimal_qty"),
       ("feature_selection_results","selection_search|select_"),("ridge_alpha_search","ridge_alpha|ridge_rate|ridge_scaled|ridge_window"),
       ("lasso_alpha_search","lasso_alpha"),("elastic_net_search","elastic_alpha"),
       ("tree_single_parameter_sensitivity","tree_single"),("tree_joint_parameter_search","tree_random|other_tree"),
       ("ranking_parameter_search","rank_parameter|rank_pool"),("random_seed_sensitivity","random_seed")]:
        f=agg[agg.all_stages.str.contains(tag,regex=True)].copy()
        anchor=f[["code","family","split"]].drop_duplicates()
        if len(f):
            ref=agg[agg.apply(lambda x:x.hash==identity(cfg(x.family)),axis=1)][["code","family","split","ndcg","precision"]]
            f=f.merge(ref,on=["code","family","split"],how="left",suffixes=("","_original"))
            f["delta_ndcg_original"]=f.ndcg-f.ndcg_original
        save(name,f)
    dev=dev_scores(summary)
    available=set(zip(summary.code,summary.hash,summary.month))
    choices=[];four=[]
    for (c,f),g in dev.groupby(["code","family"]):
        for setname,is_compact in (("original",False),("core18",True)):
            if f not in ("ridge","lgb_reg","lgb_rank","cat_reg"):
                continue
            base_hash=identity(cfg(f,setname))
            reg=g[g.hash.map(lambda h:spec[c,h]["set"]==setname and
                not spec[c,h]["drop"] and spec[c,h]["columns"] is None and
                spec[c,h]["seed"]==42 and any(x in ("ridge_alpha","tree_random","tree_single","joint_compact","original","compact_original","complexity")
                                                for x in stages[c,h]))]
            if len(reg):
                for tag,h in (("C_compact_original" if is_compact else "A_full_original",base_hash),
                              ("D_compact_optimized" if is_compact else "B_full_optimized",reg.hash.iloc[0])):
                    four.append(dict(code=c,family=f,arm=tag,hash=h))
        # A priori search pipelines have a completed 2025 shortlist. Single-study ablations are diagnostic.
        valid=g[g.hash.map(lambda h:any(s in ("original","ridge_alpha","ridge_scaled","ridge_window","ridge_rate",
             "lasso_alpha","elastic_alpha","tree_single","tree_random","joint_compact","other_tree","rank_parameter","rank_pool",
             "nested","cat_native") or s.startswith("select_") for s in stages[c,h]))]
        # For the predeclared fixed selection, promote using the development scores only; holdout completion is independent.
        if len(valid):
            choices.append(dict(code=c,family=f,hash=valid.hash.iloc[0],reason="highest complete 2025 NDCG"))
        qty=valid[valid.mae.notna()]
        if len(qty):
            choices.append(dict(code=c,family=f,hash=qty.sort_values(["mae","hash"]).hash.iloc[0],reason="lowest complete 2025 MAE"))
    top5=summary[summary.month.str.startswith("2025")&summary.converged.eq(True)&summary.top5_mae.notna()]
    top5=top5[top5.apply(lambda r:not spec[r.code,r.hash]["drop"] and spec[r.code,r.hash]["seed"]==42,axis=1)]
    top5=top5.groupby(["code","family","hash"],as_index=False).agg(months=("month","size"),pm=("top5_mae","mean"))
    for row in top5[top5.months.eq(12)].sort_values(["pm","hash"]).drop_duplicates("code").itertuples():
        choices.append(dict(code=row.code,family=row.family,hash=row.hash,reason="lowest complete 2025 prior Top5 MAE"))
    four=pd.DataFrame(four)
    choices=pd.DataFrame(choices).drop_duplicates()
    save("feature_parameter_joint_comparison",four.merge(agg,on=["code","family","hash"],how="left"))
    save("final_model_recommendations",choices.merge(cfgs,on=["code","family","hash"],how="left"))
    sample=pd.concat([choices[["code","hash"]],four[["code","hash"]]],ignore_index=True).drop_duplicates()
    if final:
        for c,g in sample.groupby("code"):
            checker=Study(c)
            for h in g.hash:
                s=spec[c,h]
                for month in MONTHS:
                    if (c,h,month) not in available:
                        checker.evaluate(month,{k:v for k,v in s.items() if k!="all_stages"})
        return report(False)
    promoted=summary.merge(sample,on=["code","hash"],validate="many_to_one")
    save("category_monthly_metrics",promoted)
    paired=[];loo=[]; qrows=[]
    model_comparison=[]
    for (c,h),g in promoted.groupby(["code","hash"]):
        u=b[b.code.eq(c)&b.model.eq(base[c])].set_index("month")
        s=spec[c,h]
        for split,p in g.groupby("split"):
            p=p.sort_values("month")
            bench=u.loc[p.month]
            model_comparison.append(dict(code=c,hash=h,family=s["family"],split=split,months=len(p),reference=base[c],
                ndcg=p.ndcg.mean(),reference_ndcg=bench.ndcg.mean(),precision=p.precision.mean(),reference_precision=bench.precision.mean(),
                exact=p.exact.mean(),entrants=p.entrants.sum(),entrant_hits=p.entrant_hits.sum(),exit_hits=p.exit_hits.sum(),
                exits=p.exits.sum(),mae=p.mae.mean(),mase=p.mase.mean(),worst_ndcg=p.ndcg.min()))
            for metric in ("ndcg","precision","entrant_hits"):
                gap=p[metric].to_numpy()-bench[metric].to_numpy()
                if len(gap)<2:
                    continue
                paired.append(dict(code=c,hash=h,split=split,reference=base[c],metric=metric,**paired_stats(gap)))
                loo.extend(dict(code=c,hash=h,split=split,metric=metric,removed=k,mean=(gap.sum()-v)/(len(gap)-1))
                           for k,v in zip(p.month,gap,strict=True))
            for month in p.month:
                for cohort,metrics in errors.get((c,h,month),{}).items():
                    qrows.append(dict(code=c,hash=h,month=month,cohort=cohort,**metrics,
                        fva_ewm=1-metrics["mae"]/metrics["ewm_mae"] if metrics["ewm_mae"] else None,
                        fva_year=1-metrics["mae"]/metrics["year_mae"] if metrics["year_mae"] else None))
    save("category_final_model_comparison",model_comparison)
    mc=pd.DataFrame(model_comparison)
    robust=[]
    for (code,family),g in mc.groupby(["code","family"]):
        a=g[g.split.eq("2025")].set_index("hash")
        b=g[g.split.eq("2026")].set_index("hash")
        common=a.index.intersection(b.index)
        for h in common:
            robust.append(dict(code=code,family=family,hash=h,validation_ndcg=a.at[h,"ndcg"],
               exploration_ndcg=b.at[h,"ndcg"],validation_vs_baseline=a.at[h,"ndcg"]-a.at[h,"reference_ndcg"],
               exploration_vs_baseline=b.at[h,"ndcg"]-b.at[h,"reference_ndcg"],
               deviation=(b.at[h,"ndcg"]-b.at[h,"reference_ndcg"])-(a.at[h,"ndcg"]-a.at[h,"reference_ndcg"])))
    save("parameter_stability_analysis",robust)
    support=[]
    if "feature_support" in m:
        sparse=m[m.family.isin(("lasso","elastic"))&m.converged.eq(True)]
        for (code,family,h),g in sparse.groupby(["code","family","hash"]):
            keep=g.feature_support.fillna("").str.split("[|]",regex=True).explode()
            for feature,n in keep[keep.ne("")].value_counts().items():
                support.append(dict(code=code,family=family,hash=h,feature=feature,
                      folds=len(g),kept=int(n),share=n/len(g)))
    save("sparse_feature_retention",support)
    save("category_priority_product_errors",qrows)
    save("paired_model_comparison",paired)
    save("leave_month_out_sensitivity",loo)
    count=m.groupby(["code","family"],as_index=False).agg(
        trials=("hash","size"),configurations=("hash","nunique"),failed=("status",lambda x:x.eq("failed").sum()),
        nonconverged=("converged",lambda x:x.eq(False).sum()),fit_train_sec=("train_seconds","sum"),
        median_fit_sec=("train_seconds","median"),total_evaluate_sec=("elapsed","sum"))
    save("runtime_summary",count)
    fit_ok=m[m.status.eq("ok")].copy()
    fit_ok["same_recipe_median"]=fit_ok.groupby(["code","hash"]).train_seconds.transform("median")
    fit_ok["same_recipe_origins"]=fit_ok.groupby(["code","hash"]).month.transform("size")
    outliers=fit_ok[fit_ok.same_recipe_origins.ge(3)&fit_ok.train_seconds.ge(10*fit_ok.same_recipe_median)&
                    fit_ok.train_seconds.ge(fit_ok.same_recipe_median+30)]
    save("runtime_timing_outliers",outliers[["code","family","hash","month","train_seconds","same_recipe_median","same_recipe_origins"]])
    last=m[m.status.eq("ok")]
    save("failed_trials",m[m.status.ne("ok")])
    save("run_summary",[dict(unique_fitted=len(last),failed=len(m)-len(last),cross_shard_duplicates=duplicate,
          train_seconds=last.train_seconds.sum(),logged_physical_fits=physical_ok,logged_physical_train_seconds=measured,nonconverged=last.converged.eq(False).sum())])
    for extension,name in [("feature_sets","compact_feature_sets"),("nested","nested_rolling_validation"),
        ("gate","gate_parameter_search"),("gate_selection","gate_selection"),("logistic","logistic_parameter_search"),
        ("coverage","candidate_window_sensitivity"),("day_rules","business_rule_sensitivity"),
        ("cycles","purchase_cycle_sensitivity"),("permutation","grouped_permutation_importance"),
        ("sku_robustness","sku_robustness"),("formula_checks","feature_formula_checks")]:
        parts=list(CACHE.glob(f"*_{extension}.csv"))
        if parts:
            exported=[]
            for path in parts:
                part=pd.read_csv(path,dtype={"code":str})
                if "code" not in part:
                    part["code"]=path.stem.removesuffix("_"+extension)
                exported.append(part)
            save(name,pd.concat(exported,ignore_index=True))
    wall=list(CACHE.glob("*_wall_*.csv"))
    if wall:
        save("stage_wall_times",pd.concat([pd.read_csv(k,dtype={"code":str}) for k in wall],ignore_index=True))
    frozen()
    return choices,four


def frozen():
    f=OUT.parent/"stage3/official_2026_11/manifest.json"
    d=json.loads(f.read_text(encoding="utf-8"))
    expected={**d["data_sha256"],d["model_file"]:d["model_sha256"],**{str(f.parent/k):v for k,v in d["file_sha256"].items()}}
    rows=[]
    for path,h in expected.items():
        with open(path,"rb") as fd:
            actual=hashlib.file_digest(fd,"sha256").hexdigest()
        rows.append(dict(path=path,expected=h,actual=actual,passed=h==actual))
    assert len(rows)==6 and all(r["passed"] for r in rows)
    save("november_freeze_verification",rows)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    p=argparse.ArgumentParser()
    p.add_argument("--no-promotion",action="store_true")
    with threadpool_limits(limits=1):
        report(not p.parse_args().no_promotion)
