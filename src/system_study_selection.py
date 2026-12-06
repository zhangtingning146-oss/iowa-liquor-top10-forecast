"""Audit rolling model selection and paired configuration changes from saved folds."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .system_study_data import csv
from .system_study_models import BASELINES, SEED

KEY=["family","group","window","response"]


def select(monthly):
    history=monthly[monthly.split.eq("validation")]
    pool=history.query("status=='ok'").groupby(KEY).size()
    pool=pool[pool.eq(12)].index
    rows=[]
    for origin in sorted(monthly.month.unique()):
        past=history[history.month.lt(origin)&history.status.eq("ok")]
        if past.month.nunique()<3:
            continue
        means=past.groupby(KEY)[["ndcg","precision"]].mean()
        # Use only availability in preceding folds. Early origins never use shorter
        # windows disguised as full windows.
        complete=past.groupby(KEY).size().eq(past.month.nunique())
        means=means[complete].sort_values(["ndcg","precision"],ascending=False,kind="stable")
        if not origin.startswith("2025"):
            means=means.loc[means.index.intersection(pool,sort=False)]
        target=monthly[monthly.month.eq(origin)&monthly.status.eq("ok")].set_index(KEY)
        for domain in ("all_learning_and_simple","simple_only","ridge_windows","lgb_reg_windows","lgb_rank_windows"):
            if domain=="all_learning_and_simple":
                candidates=means
            elif domain=="simple_only":
                candidates=means[means.index.get_level_values("family").isin(BASELINES)]
            else:
                family=domain.removesuffix("_windows")
                idx=means.index
                candidates=means[(idx.get_level_values("family")==family)&
                    (idx.get_level_values("group")=="D")&idx.get_level_values("response").isin(["rank","bottles"])]
            if candidates.empty: continue
            key=candidates.index[0]
            actual=target.loc[key]
            rows.append(dict(zip(KEY,key,strict=True),month=origin,domain=domain,selection_first=past.month.min(),
                selection_last=past.month.max(),selection_months=past.month.nunique(),
                selection_ndcg=candidates.ndcg.iloc[0],observed_ndcg=actual.ndcg,
                observed_precision=actual.precision,hits=actual.hits,entrants=actual.entrant_hits))
    return pd.DataFrame(rows)


def ablations(monthly):
    rng=np.random.default_rng(SEED)
    subset=monthly.query("status=='ok' and window=='24' and family in ['ridge','lgb_reg','lgb_rank'] and response!='share'")
    rows=[]
    for (split,family),g in subset.groupby(["split","family"]):
        for before,after in (("A","B"),("B","C"),("C","D"),("D","E"),("E","F"),("without_g2","D"),("without_g3","D")):
            for metric in ("ndcg","precision","entrant_hits"):
                a=g[g.group.eq(before)].set_index("month")[metric]
                b=g[g.group.eq(after)].set_index("month")[metric]
                d=(b-a).dropna().sort_index().to_numpy()
                n=len(d)
                if n<2: continue
                index=(rng.integers(n,size=(2500,(n+1)//2,1))+np.arange(2))%n
                draw=d[index.reshape(2500,-1)[:,:n]].mean(axis=1)
                rows.append(dict(split=split,family=family,before=before,after=after,metric=metric,months=n,
                    mean_delta=d.mean(),lower=np.quantile(draw,.025),upper=np.quantile(draw,.975),
                    wins=(d>1e-12).sum(),ties=(np.abs(d)<=1e-12).sum(),losses=(d< -1e-12).sum()))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    monthly=pd.read_csv(args.results/"experiment_monthly_metrics.csv",dtype={"window":str})
    csv(select(monthly),args.output,"nested_rolling_selection")
    csv(ablations(monthly),args.output,"paired_feature_ablation")


if __name__=="__main__":
    main()
