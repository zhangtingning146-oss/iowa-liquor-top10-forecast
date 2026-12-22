"""Selection replay, paired uncertainty and product evidence through October 2026."""
import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import advanced_forecast_models as old
from .advanced_forecast_report import digest
from .advanced_forecast_extra import prior_baselines
from .final_research_models import CACHE,CODES,MONTHS,NEURAL,OUT,STAT,inputs

BASES=set(old.BASE)|set(prior_baselines())|{f"season_{i}" for i in range(11)}|{
    "mean12","season_ar","croston",*(f"ewm_h{h}" for h in (.5,1,2,4,8,12))}
PRIOR={"ridge_daily","ridge_12","ridge_decay","rank_linear","rank_hard","rank_edge","rank_binary",
       "rank_boundary","rank_net_volume","cat_native_ohe","cat_ohe","lgb_daily","lgb_ridge_oof_relative",
       "ridge_season75_absolute","gru12","mixer12","item_partial_pool","vendor_item_partial_pool"}
METRICS={"weighted_rank_mae":False,"boundary_accuracy":True,"precision":True,"ndcg":True,"top5_mae":False,
         "exact":True,"entry_recall":True,"exit_recall":True,"rank_mae":False}
OBJECTIVES=("weighted_rank_mae","boundary_accuracy","precision","ndcg","top5_mae")


def write(name,frame):
    pd.DataFrame(frame).to_csv(OUT/(name+".csv"),index=False)


def ranks(actual,pred,scope,weight):
    outside=max(len(actual),len(pred))+1
    a=actual.reindex(scope,fill_value=outside).to_numpy()
    b=pred.reindex(scope,fill_value=outside).to_numpy()
    w=weight.reindex(scope,fill_value=1.).to_numpy()
    error=np.abs(a-b)
    return float(np.average(error,weights=w)),float(error.mean())


def direct_pairs(actual,pred,scope):
    missing=max(len(actual),len(pred))+1
    a=actual.reindex(scope,fill_value=missing).to_numpy()
    b=pred.reindex(scope,fill_value=missing).to_numpy()
    left,right=np.triu_indices(len(scope),1)
    truth=np.sign(a[left]-a[right])
    dif=np.sign(b[left]-b[right])
    kept=truth!=0
    credit=(truth[kept]==dif[kept])+.5*(dif[kept]==0)
    return (float(credit.mean()) if len(credit) else np.nan),int(len(credit))


def recompute(forecast,panel,t,past):
    s=forecast.sort_values(["prediction","item_no"],ascending=[False,True])
    ids=s.item_no.to_numpy()
    scores=s.prediction.to_numpy()
    prev=past.actual_rank
    actual=t.actual_rank
    rank=pd.Series(np.arange(1,len(ids)+1),index=ids)
    w=panel.set_index("item_no").weight
    scope=prev[prev.between(6,20)].index
    pair,n=direct_pairs(actual,rank,scope)
    wr,ordinary=ranks(actual,rank,scope,w)
    weighted20,ordinary20=ranks(actual,rank,prev.nsmallest(20).index,w)
    m=old.score(ids,scores,actual.index.to_list(),prev.index.to_list(),len(ids))
    m.update(weighted_rank_mae=wr,rank_mae=ordinary,weighted_rank_mae_past20=weighted20,rank_mae_past20=ordinary20,
      boundary_accuracy=pair,boundary_pairs=n,entry_recall=m["entrant_hits"]/m["entrants"] if m["entrants"] else np.nan,
      exit_recall=m["exit_hits"]/m["exits"] if m["exits"] else np.nan)
    if s.kind.iloc[0]=="point":
        err=(s.actual_qty-s.prediction).abs()
        m["mae"]=err.mean()
        m["top5_mae"]=err[s.past_rank.le(5)].mean()
    s["market_actual_rank"]=s.item_no.map(actual)
    s["market_predicted_rank"]=s.item_no.map(rank)
    s["decision_weight"]=s.item_no.map(w)
    return m,s


def prior_details(code):
    parts=[str(old.CACHE/f"{stage}_{code}_{month}.parquet") for stage in ("fold","extra","prior_baselines") for month in MONTHS]
    with duckdb.connect() as c:
        return c.execute("SELECT * FROM read_parquet(?, union_by_name=true) WHERE model IN (SELECT unnest(?))",
                         [parts,sorted(BASES|PRIOR)]).df()


def run_manifest():
    rows=[]
    for f in sorted(CACHE.glob("*_*/run.json")):
        obj=json.loads(f.read_text(encoding="utf-8"))
        obj["file"]=str(f.parent/"predictions.parquet")
        rows.append(obj)
    ledger=pd.DataFrame(rows)
    curves=[]
    for r in rows:
        for epoch,loss in enumerate(r.pop("curve",[]) or [],start=1):
            curves.append(dict(code=r["code"],model=r["model"],month=r["month"],key=r["key"],device=r["device"],epoch=epoch,training_loss=loss))
    write("training_curves",curves)
    write("run_ledger",[dict(r) for r in rows])
    write("failure_log",ledger[ledger.status.ne("ok")].drop(columns=["curve"],errors="ignore"))
    return ledger


def candidate_run(ledger,code):
    return ledger[(ledger.code.eq(code))&ledger.status.eq("ok")&ledger.revision.eq(2)&
      (ledger.phase.eq("stat")|(ledger.device.eq("cuda")&ledger.epochs.eq(6)&ledger.history.eq(12)))]


def summarize_months():
    ledger=run_manifest()
    result=[]
    for code in CODES:
        p,truth=inputs(code)
        stats=p[p.month.isin(MONTHS)][["month","item_no","past_rank","difficulty_donors","difficulty_signal","weight"]]
        write(f"ranking_weights_{code}",stats)
        detail=prior_details(code)
        runs=candidate_run(ledger,code)
        if len(runs)!=len(MONTHS)*(len(NEURAL)+len(STAT)) or runs.duplicated(["month","model"]).any():
            raise RuntimeError(f"{code} requires a complete unique set of final folds")
        for month,panel in p[p.month.isin(MONTHS)].groupby("month"):
            current=detail[detail.month.eq(month)].drop(columns=["lo","hi"],errors="ignore")
            parts=[current]
            for r in runs[runs.month.eq(month)].itertuples():
                part=old.read_parquet(Path(r.file)).drop(columns=["lo","hi"],errors="ignore")
                parts.append(part.assign(version=r.key))
            joined=pd.concat([f[["item_no","item_name","model","month","kind","prediction","actual_qty","g1_lag1","g1_mean3","g5_stores","g5_stores3","past_rank"]] for f in parts],ignore_index=True)
            quality=[]
            for name,g in joined.groupby("model"):
                if set(g.item_no)!=set(panel.item_no) or len(g)!=len(panel):
                    raise ValueError(f"{code} {month} {name} candidate or key mismatch")
                m, d=recompute(g,panel,truth[month],truth[str(pd.Period(month)-1)])
                result.append(dict(code=code,month=month,model=name,**m))
                keep=["item_no","item_name","model","month","kind","prediction","actual_qty","g1_lag1",
                      "g1_mean3","g5_stores","g5_stores3","past_rank","market_actual_rank","market_predicted_rank","decision_weight"]
                quality.append(d[keep].assign(code=code))
            old.write_parquet(pd.concat(quality,ignore_index=True),CACHE/f"evaluated_{code}_{month}.parquet")
    result=pd.DataFrame(result)
    write("monthly_metrics",result)
    return result


def choose(history,objective,allowed=None,adaptive=False):
    h=history[history.model.isin(allowed)] if allowed is not None else history
    data=h.pivot(index="month",columns="model",values=objective)
    data=data.loc[:,data.notna().all(axis=0)]
    if data.empty:
        raise ValueError(f"No complete models in selection history for {objective}")
    if adaptive:
        data=data.tail(12)
        weights=2.**(-np.arange(len(data)-1,-1,-1)/3)
        value=pd.Series(np.average(data,axis=0,weights=weights),index=data.columns)
    else:
        value=data.mean()
    # Stable lexical tie break fixed in advance.
    return value.sort_index().sort_values(ascending=not METRICS[objective],kind="stable").index[0]


def select(result):
    out=[]
    for code,table in result.groupby("code"):
        initial=table[table.month.lt("2026-01")]
        for obj in OBJECTIVES:
            for month in MONTHS[12:]:
                past=table[table.month.lt(month)]
                t=table[table.month.eq(month)].set_index("model")
                for policy,hist in (("fixed_2025",initial),("dynamic",past),("pooled_22",table)):
                    adaptive=policy=="dynamic"
                    model=choose(hist,obj,adaptive=adaptive)
                    base=choose(hist,obj,BASES,adaptive=adaptive)
                    for role,key in (("model",model),("baseline",base)):
                        v=t.loc[key]
                        out.append(dict(code=code,month=month,objective=obj,policy=policy,role=role,model=key,
                          history_end=hist.month.max(),**{m:v.get(m) for m in METRICS},
                          entrant_hits=int(v.entrant_hits),entrants=int(v.entrants),exit_hits=int(v.exit_hits),exits=int(v.exits)))
    replay=pd.DataFrame(out)
    write("selection_replay",replay)
    write("selection_summary",replay.groupby(["code","objective","policy","role"],as_index=False)[list(METRICS)].mean())
    trade=[]
    comparison=[]
    for (c,model),h in result.groupby(["code","model"]):
        for period,v in (("22_month_validation",h),("2025",h[h.month.lt("2026")]),("2026",h[h.month.ge("2026")])):
            comparison.append(dict(code=c,model=model,period=period,n=v.month.nunique(),**dict(v[list(METRICS)].mean())))
    write("model_comparison",comparison)
    for c,h in result.groupby("code"):
        for objective in OBJECTIVES:
            name=choose(h,objective)
            p=h[h.model.eq(name)]
            trade.append(dict(code=c,selection_objective=objective,model=name,**dict(p[list(METRICS)].mean())))
    write("tradeoffs_22_months",trade)
    return replay


def paired(replay):
    rows=[]
    rng=np.random.default_rng(42)
    for (c,obj,policy),group in replay[replay.policy.ne("pooled_22")].groupby(["code","objective","policy"]):
        group=group.sort_values("month")
        for metric in METRICS:
            wide=group.pivot(index="month",columns="role",values=metric).dropna()
            d=(wide["model"]-wide["baseline"]).to_numpy()
            n=len(d)
            if n<2:
                continue
            if not METRICS[metric]:
                d=-d
            ind=rng.integers(0,n,(10000,(n+1)//2))
            blocks=np.stack([ind,(ind+1)%n],axis=-1).reshape(10000,-1)[:,:n]
            low,high=np.quantile(d[blocks].mean(axis=1),[.025,.975])
            rows.append(dict(code=c,objective=obj,policy=policy,metric=metric,months=n,benefit=d.mean(),
                             low95=low,high95=high,wins=(d>1e-9).sum(),ties=(abs(d)<=1e-9).sum(),losses=(d<-1e-9).sum()))
    write("paired_block_bootstrap",rows)


def cases(replay):
    examples=[]
    for code,h in replay[replay.policy.ne("pooled_22")].groupby("code"):
        p,truth=inputs(code)
        trials=[]
        for (month,objective,policy),g in h.groupby(["month","objective","policy"]):
            if objective not in ("boundary_accuracy","weighted_rank_mae","top5_mae","precision","ndcg"):
                continue
            names=g.set_index("role").model
            if names["model"]==names["baseline"]:
                continue
            d=old.read_parquet(CACHE/f"evaluated_{code}_{month}.parquet")
            a=d[d.model.eq(names["model"])].merge(d[d.model.eq(names["baseline"])][["item_no","prediction","market_predicted_rank"]],
                  on="item_no",suffixes=("_model","_baseline"),validate="one_to_one")
            a=a.assign(selection_objective=objective,selection_policy=policy,baseline=names["baseline"])
            a=a.join(p[p.month.eq(month)].set_index("item_no")[["rank_change","d_net14","s_growth14","region_county_count",
                     "store_largest_store","new_price_latest","g2_vendor"]],on="item_no")
            actual=a.market_actual_rank
            pred=a.market_predicted_rank_model
            base=a.market_predicted_rank_baseline
            past=a.past_rank
            if objective in ("precision","ndcg","boundary_accuracy"):
                for name,mask in (("entrant",actual.le(10)&~past.le(10)&pred.le(10)&base.gt(10)),
                   ("exit",~actual.le(10)&past.le(10)&pred.gt(10)&base.le(10)),
                   ("advanced_failure",actual.le(10)&pred.gt(10)&base.le(10))):
                    trials.append(a[mask].assign(case=name,evidence=abs(pred-base)))
            if objective=="top5_mae":
                benefit=(a.prediction_baseline-a.actual_qty).abs()-(a.prediction_model-a.actual_qty).abs()
                for name,sign in (("quantity_gain",1),("quantity_failure",-1)):
                    mask=past.le(5)&(sign*benefit>0)
                    trials.append(a[mask].assign(case=name,evidence=(sign*benefit)[mask]))
            if objective=="boundary_accuracy":
                edge=a[past.between(6,20)&actual.notna()].reset_index(drop=True)
                for i,u in edge.iterrows():
                    for j in range(i+1,len(edge)):
                        v=edge.iloc[j]
                        direction=np.sign(u.market_actual_rank-v.market_actual_rank)
                        mp=np.sign(u.market_predicted_rank_model-v.market_predicted_rank_model)
                        bp=np.sign(u.market_predicted_rank_baseline-v.market_predicted_rank_baseline)
                        if direction==mp and direction!=bp:
                            a0=edge.iloc[[i]].assign(case="corrected_pair",evidence=abs(u.market_actual_rank-v.market_actual_rank),
                                other_item=v.item_no,other_actual=v.market_actual_rank,
                                other_baseline=v.market_predicted_rank_baseline,other_model=v.market_predicted_rank_model,
                                other_name=v.item_name,other_last_bottles=v.g1_lag1,other_last_rank=v.past_rank)
                            trials.append(a0)
        if trials:
            found=pd.concat(trials,ignore_index=True)
            examples.append(found.sort_values(["case","evidence"],ascending=[True,False]).drop_duplicates(["case","month","item_no"]).groupby("case").head(2))
    write("product_cases",pd.concat(examples,ignore_index=True))


def check(result,replay):
    source=pd.read_csv(old.OUT/"november_freeze_verification.csv" if (old.OUT/"november_freeze_verification.csv").exists()
                      else old.OUT/"original_november_freeze_verification.csv")
    source["new_actual"]=source.path.map(digest)
    source["match"]=source.expected.eq(source.new_actual)
    write("original_freeze_verification",source)
    old_retro=old.OUT/"retrospective_2026_11"
    manifest=json.loads((old_retro/"manifest.json").read_text(encoding="utf-8"))
    retro=all(digest(old_retro/n)==h for n,h in manifest["files"].items())
    ledger=pd.read_csv(OUT/"run_ledger.csv",dtype={"code":str})
    main=pd.concat([candidate_run(ledger,c) for c in CODES])
    extended=pd.PeriodIndex(main[main.model.eq("nhits")]["last"],freq="M")+2
    checks={"all_advanced_folds_complete":len(main)==len(CODES)*len(MONTHS)*(len(NEURAL)+len(STAT)),
      "all_fits_before_forecast":main["last"].lt(main.month).all(),
      "nhits_auxiliary_labels_before_forecast":(extended.astype(str)<main[main.model.eq("nhits")].month).all(),
      "all_original_hashes":source.match.all(),"advanced_retrospective_hashes":retro,
      "only_locked_22_months":set(result.month)==set(MONTHS),
      "replay_training_time_separated":replay[replay.policy.ne("pooled_22")].eval("history_end < month").all(),
      "all_5_categories":result.code.nunique()==5,"unique_origin_model_rows":not result.duplicated(["code","month","model"]).any()}
    write("checks",[dict(check=k,passed=bool(v)) for k,v in checks.items()])
    assert all(checks.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--reuse-metrics",action="store_true")
    args=parser.parse_args()
    result=pd.read_csv(OUT/"monthly_metrics.csv",dtype={"code":str}) if args.reuse_metrics else summarize_months()
    replay=select(result)
    paired(replay)
    cases(replay)
    check(result,replay)
