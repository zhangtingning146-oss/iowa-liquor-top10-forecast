"""Aggregate validation evidence and freeze the blind-to-November retrospective outputs."""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .advanced_forecast_models import (BASE,CACHE,CODES,MONTHS,ORIGIN,OUT,SEED,Spec,
    baseline_panel,fit_one,read_parquet,specs,truth_for,with_oof,write_parquet)

from .advanced_forecast_extra import additional,extra_specs,prior_baselines,values

SIMPLE=[*BASE,*prior_baselines(),*[name for name in additional() if name!="ridge_oof_season_blend"]]
RETRO=OUT/"retrospective_2026_11"
PRIOR=OUT.parent/"feature_hyperparameter_study"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name,frame):
    pd.DataFrame(frame).to_csv(OUT/(name+".csv"),index=False)


def verify_original():
    checks=pd.read_csv(PRIOR/'november_freeze_verification.csv')
    checks["actual"]=[digest(path) for path in checks.path]
    checks["passed"]=checks.actual.eq(checks.expected)
    save("original_november_freeze_verification",checks)
    if not checks.passed.all():
        raise RuntimeError("Original freeze checksum mismatch")
    return checks


def probabilities(target, history, code):
    """Rank independent scenario draws among the same candidates, with past-only calibration."""
    rng=np.random.default_rng(SEED)
    s=np.maximum(24,target.g1_mean3.fillna(0).abs().to_numpy()*.25)
    history=history.dropna(subset=["actual_qty","prediction"])
    raw=(history.actual_qty-history.prediction)/np.maximum(24,history.g1_mean3.fillna(0).abs()*.25)
    n=len(target)
    if "lo" not in target or target.lo.isna().all():
        if not len(raw):
            raise ValueError("No prior out-of-fold empirical residuals")
        draws=target.prediction.to_numpy()+rng.choice(raw.to_numpy(),size=(400,n))*s
    else:
        lo=target.lo.to_numpy()
        hi=target.hi.to_numpy()
        mid=target.prediction.to_numpy()
        u=rng.standard_normal((400,n))/1.281551565545
        draws=mid+u*np.where(u<0,mid-lo,hi-mid)
    pick=np.argpartition(-draws,9,axis=1)[:,:10]
    out=pd.DataFrame({"item_no":target.item_no,"p_top10":np.bincount(pick.ravel(),minlength=n)/len(pick)})
    z=np.quantile(draws,[.1,.5,.9],axis=0)
    for i,k in enumerate(("lo80","median","hi80")):
        out[k]=z[i]
    out["code"]=code
    return out


def score_probability(v,f,actual):
    a=v.join(f.set_index("item_no")[["past_rank","actual_qty"]],on="item_no")
    real=set(actual.index[:10])
    y=a.item_no.isin(real).astype(int)
    outside=len(real-set(a.item_no))
    p=a.p_top10.clip(.001,.999)
    b=(a.p_top10-y)**2
    loss=-(y*np.log(p)+(1-y)*np.log(1-p))
    scope=a.past_rank.between(6,20)
    qdiff=a.actual_qty-a["median"]
    errors=[]
    for q,col in ((.1,"lo80"),(.5,"median"),(.9,"hi80")):
        d=a.actual_qty-a[col]
        errors.append(np.maximum(q*d,(q-1)*d))
    width=a.hi80-a.lo80
    interval=width+10*np.maximum(a.lo80-a.actual_qty,0)+10*np.maximum(a.actual_qty-a.hi80,0)
    return dict(brier=(b.sum()+outside)/(len(b)+outside),boundary_brier=b[scope].mean(),
      logloss=(loss.sum()-outside*np.log(.001))/(len(b)+outside),boundary_logloss=loss[scope].mean(),
      cover80=a.actual_qty.between(a.lo80,a.hi80).mean(),width80=width.mean(),
      pinball=np.mean(errors),wis=((.5*qdiff.abs()+.1*interval)/1.5).mean(),
      boundary_n=int(scope.sum()),outside=int(outside))


def probability_study(code,all_predictions,p):
    indexed=p[p.month.isin(MONTHS)].set_index(["month","item_no"])
    reference=truth_for(code)
    rows=[]
    clean=all_predictions[all_predictions.model.isin(["ridge_daily","lgb_quantile"])]
    for (method,month),v in clean.groupby(["model","month"]):
        old=clean[clean.model.eq(method)&clean.month.lt(month)]
        f=v.copy()
        if method=="ridge_daily":
            f[["lo","hi"]]=np.nan
            old=old[old.month.ge(str(pd.Period(month)-12))]
            if len(old)==0:
                ident=p.month.lt(month)&p.month.ge(str(pd.Period(month)-12))
                ridge=next(s for s in specs(code) if s.name=="ridge_daily")
                old=pd.concat([g[["month","actual_qty","g1_mean3"]].assign(prediction=fit_one(p,g,ridge,code)[0])
                               for _,g in p[ident].groupby("month")])
        cal=probabilities(f,old,code)
        rows.append(dict(code=code,month=month,method=method,
             **score_probability(cal,f,reference[month])))
    return pd.DataFrame(rows)


def paired_deltas(detail,choice):
    result=[]
    rng=np.random.default_rng(SEED)
    for code,g in detail.groupby("code"):
        row=choice[(choice.code==code)&(choice.task=="ranking")].iloc[0]
        h=g[g.model.isin([row.model,row.baseline])].pivot(index="month",columns="model",values=["precision","ndcg","rankmae_past8_20"])
        for metric in h.columns.get_level_values(0).unique():
            for period in ("all","2025","2026"):
                d=(h[metric][row.model]-h[metric][row.baseline])
                if period!="all":
                    d=d[d.index.str.startswith(period)]
                d=d.dropna().to_numpy()
                n=len(d)
                if not n:
                    continue
                idx=rng.integers(n,size=(4000,(n+1)//2))
                ix=np.stack([idx,(idx+1)%n],axis=-1).reshape(4000,-1)[:,:n]
                lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
                loo=(d.sum()-d)/(n-1) if n>1 else d
                result.append(dict(code=code,model=row.model,baseline=row.baseline,period=period,metric=metric,
                  n=n,mean=d.mean(),p025=lo,p975=hi,positive=int((d>1e-9).sum()),negative=int((d<-1e-9).sum()),
                  leave_month_min=loo.min(),leave_month_max=loo.max()))
    return result


def tables():
    detail=pd.concat([pd.read_csv(OUT/f"monthly_{tag}{c}.csv",dtype={"code":str})
                      for c in CODES for tag in ("","extra_","prior_baselines_")],ignore_index=True)
    detail.loc[detail.model.eq("cat_native"),"status"]="policy_excluded"
    ok=detail[detail.status.eq("ok")].copy()
    comparison=[]
    for period in ("all","2025","2026"):
        h=ok if period=="all" else ok[ok.month.str.startswith(period)]
        means=h.groupby(["code","model","kind"],as_index=False).mean(numeric_only=True)
        ct=h.groupby(["code","model"],as_index=False).agg(n=("month","nunique"),worst_ndcg=("ndcg","min"),
            entrants=("entrants","sum"),entrant_hits=("entrant_hits","sum"),exit_hits=("exit_hits","sum"),exits=("exits","sum"))
        means=means.drop(columns=["entrants","entrant_hits","exit_hits","exits"]).merge(ct)
        means["entrant_recall"]=means.entrant_hits/means.entrants
        means["period"]=period
        comparison.append(means)
    comparison=pd.concat(comparison,ignore_index=True)
    save("category_final_comparison",comparison)
    save("monthly_validation",detail)
    save("experiment_configurations",pd.DataFrame([dict(code=c,**asdict(s),hash=s.key)
           for c in CODES for s in [*specs(c),*extra_specs(c),
                                     *[Spec(k,"baseline") for k in (*BASE,*additional(),*prior_baselines())]]]))
    sets={
      "regional_feature_ablation":("ridge_daily","ridge_region","ridge_stores","ridge_external","ridge_region_all","ridge_new","lgb_new","lgb_daily"),
      "category_encoding_comparison":("ridge_core","ridge_none","ridge_freq15","ridge_pct1","ridge_sparse5","ridge_history","cat_native_ohe","cat_ohe"),
      "historical_rank_representation_comparison":("ridge_daily","ridge_rank_raw","ridge_rank_pct","ridge_rank_history","ridge_price_history"),
      "dynamic_model_comparison":(*SIMPLE,"ridge_daily","ridge_decay"),
      "hierarchical_model_comparison":("ridge_daily","item_partial_pool","vendor_item_partial_pool"),
      "residual_learning_comparison":("ridge_daily","lgb_daily","cat_ohe",*[s.name for s in specs(CODES[0]) if s.offset]),
      "deep_time_series_comparison":("ridge_daily",*[s.name for s in specs(CODES[0]) if s.family in ("gru","mixer")]),
      "cross_product_model_comparison":("ridge_daily","ridge_peers","ridge_new"),
      "ranking_label_comparison":tuple(s.name for s in specs(CODES[0]) if s.family=="rank"),
      "ranking_loss_comparison":("rank_linear","rank_exponential","rank_hard","rank_boundary","rank_net","rank_net_volume"),
    }
    dims=["code","month","model"]
    for name,methods in sets.items():
        save(name,comparison[comparison.model.isin(methods)])
    save("rank_mae_comparison",ok[dims+[k for k in ok if k.startswith(("rankmae_","tau_"))]])
    save("difficulty_weighted_metrics",ok[dims+[k for k in ok if k.startswith(("rankmae_","difficulty_","front_","edge_"))]])
    save("boundary_ranking_metrics",ok[dims+["edge_10_11","tau_past6_15","tau_past8_20",
         "rankmae_past6_15","rankmae_past8_20","entrants","entrant_hits","exits","exit_hits"]])
    save("runtime_summary",detail.groupby(["code","status"],as_index=False).agg(
        fits=("seconds","count"),fitting_seconds=("seconds","sum"),median_seconds=("seconds","median"),fold_trials=("model","size")))
    save("failure_log",detail[detail.status.ne("ok")])
    allp=[]
    chosen=[]
    proofs=[]
    listings=[]
    for code in CODES:
        p=with_oof(baseline_panel(read_parquet(CACHE/f"panel_{code}.parquet")),code)
        hist=pd.concat([read_parquet(CACHE/f"{stage}_{code}_{m}.parquet") for m in MONTHS for stage in ("fold","extra","prior_baselines")],ignore_index=True)
        allp.append(probability_study(code,hist,p))
        q=comparison[(comparison.code==code)&(comparison.period=="all")&(comparison.n==22)]
        if len(q)<len(BASE):
            raise ValueError(f"Incomplete validation: {code}")
        for task,keys,ascending in [("membership",["precision","ndcg"],[False,False]),
            ("ranking",["ndcg","precision","rankmae_past8_20"],[False,False,True]),
            ("top5_quantity",["top5_mae","mae"],[True,True])]:
            keep=q.dropna(subset=keys).assign(simple_first=lambda x:~x.model.isin(SIMPLE)).sort_values(keys+["simple_first","model"],ascending=ascending+[True,True])
            best=keep.iloc[0]
            baseline=keep[keep.model.isin(SIMPLE)].iloc[0]
            chosen.append(dict(code=code,task=task,model=best.model,baseline=baseline.model,
              validation_months=22,key=keys[0],value=best[keys[0]],baseline_value=baseline[keys[0]]))
            listings.append(keep.assign(task=task,selection_position=range(1,len(keep)+1)))
        pairs=(hist[hist.model.eq(chosen[-1]["model"])].merge(
             hist[hist.model.eq(chosen[-1]["baseline"])][["month","item_no","prediction","predicted_rank"]],
             on=["month","item_no"],suffixes=("_model","_baseline"),validate="one_to_one"))
        pairs=pairs[pairs.past_rank.le(10)].copy()
        pairs["abs_error_model"]=(pairs.prediction_model-pairs.actual_qty).abs()
        pairs["abs_error_baseline"]=(pairs.prediction_baseline-pairs.actual_qty).abs()
        pairs["saved_bottles"]=pairs.abs_error_baseline-pairs.abs_error_model
        pairs["saved_pct"]=pairs.saved_bottles/pairs.abs_error_baseline.replace(0,np.nan)
        proofs.append(pairs.nlargest(3,"saved_bottles",keep="first"))
    save("successful_product_case_evidence",pd.concat(proofs))
    prob=pd.concat(allp,ignore_index=True)
    save("probabilistic_forecast_comparison",prob)
    for code,g in prob.groupby("code"):
        candidates=g.groupby("method").agg(n=("month","nunique"),brier=("boundary_brier","mean")).query("n==22")
        winner=candidates.sort_values("brier").index[0]
        chosen.append(dict(code=code,task="probability",model=winner,baseline="ridge_daily",validation_months=22,
           key="boundary_brier",value=candidates.loc[winner,"brier"],baseline_value=candidates.loc["ridge_daily","brier"]))
    choice=pd.DataFrame(chosen)
    save("final_22_month_model_selection",choice)
    save("final_22_month_selection_candidates",pd.concat(listings,ignore_index=True))
    save("paired_monthly_uncertainty",paired_deltas(ok,choice))
    previous=pd.read_csv(PRIOR/"category_final_model_comparison.csv",dtype={"code":str})
    save("prior_2025_selected_model_reference",previous[previous.code.isin(CODES)])
    return choice,comparison


def freeze(choice):
    verify_original()
    if RETRO.exists():
        raise FileExistsError(f"{RETRO} already exists")
    stage=CACHE/"unfrozen_generation"
    stage.mkdir(exist_ok=False)
    configurations={}
    files={}
    for code,g in choice.groupby("code",sort=False):
        panel=CACHE/f"panel_{code}.parquet"
        p=with_oof(baseline_panel(read_parquet(panel)),code)
        target=p[p.month.eq(ORIGIN)].copy()
        assert target.actual_qty.isna().all() and target.actual_rank.isna().all()
        target_path=stage/f"features_{code}.parquet"
        xcols=[c for c in target if c not in ("actual_qty","actual_rank","observed")]
        write_parquet(target[xcols],target_path)
        hist_path=stage/f"training_input_{code}.parquet"
        write_parquet(p[p.month.lt(ORIGIN)],hist_path)
        configurations[code]={"panel_sha256":digest(panel),"features_sha256":digest(target_path),
           "combined_training_input_sha256":digest(hist_path),"tasks":{}}
        all_predictions=pd.concat([read_parquet(CACHE/f"{stage}_{code}_{m}.parquet") for m in MONTHS for stage in ("fold","extra","prior_baselines")[-12:]],ignore_index=True)
        mcfg={s.name:s for s in [*specs(code),*extra_specs(code)]}
        for task in g.itertuples(index=False):
            method=task.model
            spec=mcfg.get(method,Spec(method,"baseline"))
            if spec.family=="baseline":
                z=values(target,method)
                fitted={"family":"baseline","method":method}
                if method=="ridge_oof_season_blend":
                    _,donor,_=fit_one(p,target,Spec("donor",inputs="daily"),code)
                    fitted["ridge_donor"]=donor
                info={"first":None,"last":"2026-10"}
            else:
                z,fitted,info=fit_one(p,target,spec,code)
            models=CACHE/"retrospective_models"
            models.mkdir(exist_ok=True)
            model_file=models/f"{code}_{task.task}.joblib"
            joblib.dump(fitted,model_file,compress=3)
            out=target[["item_no","item_name","pack","bottle_volume_ml"]].copy()
            if task.task=="probability":
                source=all_predictions[all_predictions.model.eq(method)]
                target["prediction"]=z
                if spec.family=="quantile":
                    target["lo"]=fitted["transform"]["low"]
                    target["hi"]=fitted["transform"]["high"]
                prob=probabilities(target,source,code)
                out=out.merge(prob.drop(columns="code"),on="item_no",validate="one_to_one")
                out["score"]=out.p_top10
                out["score_type"]="top10_probability"
            else:
                out["score"]=z
                out["score_type"]="relative_rank_score" if spec.family in ("rank","pair") else "predicted_net_bottles"
            out=out.sort_values(["score","item_no"],ascending=[False,True]).reset_index(drop=True)
            out.insert(0,"predicted_rank",np.arange(1,len(out)+1))
            out["model"]=method
            out["purpose"]=task.task
            out["target_month"]=ORIGIN
            out["forecast_type"]="retrospective_post_release"
            path=stage/f"{code}_{task.task}_all.csv"
            out.to_csv(path,index=False)
            top=stage/f"{code}_{task.task}_top10.csv"
            out.head(10).to_csv(top,index=False)
            for f in (path,top):
                files[f.name]=digest(f)
            configurations[code]["tasks"][task.task]=dict(spec=asdict(spec),config_hash=spec.key,
                fitted_artifact=str(model_file),model_sha256=digest(model_file),fit_info=info)
        simple=target[["item_no"]].assign(**{k:values(target,k) for k in SIMPLE})
        simple.to_csv(stage/f"{code}_baselines.csv",index=False)
        files[f"{code}_baselines.csv"]=digest(stage/f"{code}_baselines.csv")
    manifest=dict(generated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        cutoff="2026-10-31",target_month=ORIGIN,forecast_type="retrospective_post_release",seed=SEED,
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_files={x.name:digest(x) for x in Path("src").glob("advanced_forecast*.py")},
        selection_sha256=digest(OUT/"final_22_month_model_selection.csv"),
        python=platform.python_version(),configurations=configurations,files=files)
    (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    (OUT/"final_model_configurations.json").write_text(json.dumps(configurations,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    stage.rename(CACHE/"retrospective_feature_evidence")
    evidence=CACHE/"retrospective_feature_evidence"
    RETRO.mkdir(exist_ok=False,parents=True)
    for f in evidence.glob("*.csv"):
        (RETRO/f.name).write_bytes(f.read_bytes())
    (RETRO/"manifest.json").write_bytes((evidence/"manifest.json").read_bytes())
    print("Frozen retrospective forecast",RETRO,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["summarize","freeze"])
    args=parser.parse_args()
    with threadpool_limits(2):
        if args.phase=="summarize":
            tables()
        else:
            freeze(pd.read_csv(OUT/"final_22_month_model_selection.csv",dtype={"code":str}))


if __name__=="__main__":
    main()
