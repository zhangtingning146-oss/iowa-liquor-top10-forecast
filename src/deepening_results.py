"""Paired month, window, selection, and calibration evidence for deepening."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .deepening_december import check_frozen
from .deepening_models import ensembles
from .system_study_data import csv


def compare(frame):
    rows=[]
    rng=np.random.default_rng(42)
    for (split,model),data in frame.groupby(["split","model"]):
        base=frame[(frame.split==split)&(frame.model=="ewm")].set_index("month")
        for metric in ("ndcg","precision","entrant_hits","retained_hits","exits_identified"):
            d=(data.set_index("month")[metric]-base[metric]).dropna().sort_index().to_numpy()
            n=len(d)
            if n<2: continue
            d[np.abs(d)<1e-12]=0
            ids=((rng.integers(n,size=(2000,(n+1)//2,1))+np.arange(2))%n).reshape(2000,-1)[:,:n]
            boot=d[ids].mean(axis=1)
            rows.append(dict(split=split,model=model,reference="ewm",metric=metric,months=n,delta=d.mean(),
                  lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),wins=(d>0).sum(),ties=(d==0).sum(),losses=(d<0).sum()))
    return pd.DataFrame(rows)


def select(frame):
    dev=frame[frame.split.eq("validation")]
    candidates={
        "all":set(dev.model),
        "transparent":{"ewm","mean3","weighted6","ridge/D/standard/24","ridge/core/standard/24"},
        "without_macro":set(k for k in dev.model if "/m_" not in k),
    }
    chosen=[]
    for month in sorted(frame.month.unique()):
        past=dev[dev.month.lt(month)]
        predictable=frame[frame.month.eq(month)].set_index("model")
        n=past.month.nunique()
        if n<3: continue
        available=past.groupby("model").size().loc[lambda c:c.eq(n)].index
        score=past[past.model.isin(available)].groupby("model")[["ndcg","precision"]].mean()
        for name,types in candidates.items():
            score_eligible=score[score.index.isin(types & set(predictable.index))].reset_index().sort_values(
                 ["ndcg","precision","model"],ascending=[False,False,True])
            best=score_eligible.iloc[0]
            got=predictable.loc[best.model]
            chosen.append(dict(month=month,split=got.split,pool=name,selected_model=best.model,
                used_first=past.month.min(),used_last=past.month.max(),used_months=n,
                selected_prior_ndcg=best.ndcg,ndcg=got.ndcg,precision=got.precision,entrant_hits=got.entrant_hits,
                ewm_ndcg=predictable.loc["ewm","ndcg"]))
    return pd.DataFrame(chosen)


def window_comparison(frame):
    results=[]
    specs=[("ridge","extended"),("lgb_rank","extended"),("lgb_class","extended"),("lgb_reg","m_focus"),("ridge","intensity"),("lgb_rank","stores")]
    for family,group in specs:
        prefix=f"{family}/{group}/"
        subset=frame[frame.model.str.startswith(prefix)&(frame.model.str.endswith(("/24","/36","/expanding")))]
        for split,h in subset.groupby("split"):
            models=h.model.unique()
            common=set.intersection(*(set(h.loc[h.model.eq(m),"month"]) for m in models))
            for name,g in h[h.month.isin(common)].groupby("model"):
                results.append(dict(split=split,family=family,group=group,model=name,n_months=len(common),
                    common=";".join(sorted(common)),ndcg=g.ndcg.mean(),precision=g.precision.mean(),entrants=g.entrant_hits.sum(),
                    worst_ndcg=g.ndcg.min(),comparison="all available 24/36/expanding/recent in common origins"))
    return pd.DataFrame(results)


def summary(frame):
    agg=(frame.groupby(["split","model"]).agg(months=("month","nunique"),ndcg=("ndcg","mean"),
        precision=("precision","mean"),hits=("hits","sum"),entrant_hits=("entrant_hits","sum"),
        entrant_total=("entrants","sum"),predicted_entrants=("predicted_entrants","sum"),
        retained_hits=("retained_hits","sum"),retained=("retained","sum"),exits=("exits","sum"),
        exits_identified=("exits_identified","sum"),entrant_missing=("entrant_missing","sum"),
        top15_hits=("entrants_top15","sum"),top20_hits=("entrants_top20","sum"),
        worst_ndcg=("ndcg","min"),worst_precision=("precision","min"),ndcg_sd=("ndcg","std"),seconds=("seconds","sum"))
        .reset_index())
    agg["entrant_recall"]=agg.entrant_hits/agg.entrant_total
    agg["entrant_precision"]=agg.entrant_hits/agg.predicted_entrants
    agg["retention_recall"]=agg.retained_hits/agg.retained
    agg["exit_recall"]=agg.exits_identified/agg.exits
    agg["entrant_top15_coverage"]=agg.top15_hits/agg.entrant_total
    agg["entrant_top20_coverage"]=agg.top20_hits/agg.entrant_total
    return agg


def matched_ablation(frame):
    rows=[]
    comparator={"core":"D","stores":"D","intensity":"D","threshold":"D","activity":"D","extended":"D",
                "without_stores":"extended","without_intensity":"extended","without_threshold":"extended",
                "without_activity":"extended","m_level":"D","m_trend":"D","m_both":"D",
                "m_interval":"D","m_focus":"D","m_int_capacity":"m_focus","m_int_history":"m_focus"}
    for (split,family),g in frame.assign(family=frame.model.str.split("/").str[0]).groupby(["split","family"]):
        for group,reference in comparator.items():
            a=g[g.model.eq(f"{family}/{group}/standard/24")].set_index("month")
            b=g[g.model.eq(f"{family}/{reference}/standard/24")].set_index("month")
            for metric in ("precision","ndcg","entrant_hits"):
                delta=(a[metric]-b[metric]).dropna()
                if not len(delta): continue
                rows.append(dict(split=split,family=family,group=group,reference=reference,metric=metric,
                     months=len(delta),delta=delta.mean(),wins=(delta>1e-12).sum(),ties=(delta.abs()<=1e-12).sum(),
                     losses=(delta< -1e-12).sum()))
    return pd.DataFrame(rows)


def run(args):
    out=args.output
    all_folds=pd.read_csv(out/"monthly_experiment_metrics.csv")
    frame=all_folds[all_folds.status.eq("ok")].copy()
    scores=summary(frame)
    configs=pd.read_csv(out/"experiment_configurations.csv")
    scores=scores.merge(configs[["model","family","group","objective","window"]],on="model",how="left",validate="many_to_one")
    scores=scores.sort_values(["split","ndcg","precision"],ascending=[True,False,False])
    csv(scores,out,"all_model_comparison")
    csv(compare(frame),out,"paired_monthly_intervals")
    csv(select(frame),out,"model_selection_evidence")
    csv(window_comparison(frame),out,"window_comparison")
    csv(matched_ablation(frame),out,"feature_group_ablation")
    csv(scores[scores.group.fillna("").str.startswith("m_")|scores.model.str.endswith("/D/standard/24")],
        out,"macro_trend_experiments")
    mask=scores.family.isin(["ridge","lgb_reg","lgb_rank","logit","lgb_class","xgb_class","cat_class","split_logit"])
    csv(scores[mask & ~scores.group.fillna("").str.startswith("m_")],out,"objective_comparison")
    csv(scores[scores.model.isin(set(ensembles())|{"two_stage","ewm","mean3","weighted6"})],out,"ensemble_comparison")
    rare=["month","model","split","entrants","entrant_hits","predicted_entrants","entrant_recall","entrant_precision",
        "retention_recall","exit_recall","entrant_observed_mean_rank","entrant_mean_rank_with_penalty","entrant_missing",
        "entrant_top15_coverage","entrant_top20_coverage","near_truth_top15_hits","near_truth_count"]
    csv(frame[rare],out,"entrant_prediction_metrics")
    cal=pd.read_csv(out/"classification_calibration_bins.csv")
    reliability=cal.groupby(["split","model","bucket"]).agg(n=("n","sum"),total_pred=("total_score","sum"),
                            events=("events","sum")).reset_index()
    reliability["mean_prediction"]=reliability.total_pred/reliability.n
    reliability["actual_frequency"]=reliability.events/reliability.n
    reliability["weighted_absolute_error"]=(reliability.total_pred-reliability.events).abs()
    calibration=reliability.groupby(["split","model"]).agg(n=("n","sum"),weighted_error=("weighted_absolute_error","sum")).reset_index()
    calibration["ece"]=calibration.weighted_error/calibration.n
    calibration=calibration.merge(frame.groupby(["split","model"])[["brier","log_loss"]].mean().reset_index(),
                                  on=["split","model"],validate="1:1")
    csv(reliability,out,"classification_reliability")
    csv(calibration,out,"classification_calibration_summary")
    seen=frame[frame.model.eq("ewm")].set_index("month").ndcg
    frame["historical_period"]=np.where(frame.month.lt("2025-08"),"before 2025-08", "from 2025-08")
    frame["difficult"]=frame.month.isin([*seen.loc[seen.index.str.startswith("2025")].nsmallest(3).index,
                                         *seen.loc[seen.index.str.startswith("2026")].nsmallest(3).index])
    csv(frame.groupby(["split","historical_period","model"]).agg(months=("month","size"),ndcg=("ndcg","mean"),
              precision=("precision","mean"),entrant_hits=("entrant_hits","sum")).reset_index(),out,"regime_description")
    difficult=frame[frame.difficult].groupby(["split","model"]).agg(months=("month","size"),ndcg=("ndcg","mean"),
             precision=("precision","mean"),entrant_hits=("entrant_hits","sum"),worst_ndcg=("ndcg","min")).reset_index()
    csv(difficult,out,"difficult_months")
    with duckdb.connect() as c:
        detail=c.execute("""SELECT * FROM read_parquet(?) WHERE predicted_rank <= 10 OR actual_rank <= 10
                            ORDER BY month,model,predicted_rank""",[str(args.rankings)]).df()
    csv(detail,out,"monthly_top10_prediction_evidence")
    csv(check_frozen(),out,"november_freeze_verification")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--rankings",type=Path,required=True)
    a=p.parse_args()
    run(a)


if __name__=="__main__":
    main()
