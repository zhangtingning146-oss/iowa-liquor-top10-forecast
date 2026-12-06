"""Run only macro deltas on the frozen non-macro study recipes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import stage3 as s3
from .system_study_data import csv
from .system_study_models import SEED, choose_columns, fit, metrics, model_for, train_slice

MODELS = {"ridge":"bottles", "lgb_reg":"bottles", "lgb_rank":"rank"}
KEYS = ["family","configuration"]
METRICS = ("ndcg","precision","entrant_hits")


def recipes(series):
    for s in series:
        yield f"single:{s}",[s],False,"base:D"
        yield f"interaction:{s}",[s],True,f"single:{s}"
    yield "joint:levels",series,False,"base:D"
    yield "joint:interactions",series,True,"joint:levels"
    if len(series)>1:
        for s in series:
            yield f"remove:{s}",[k for k in series if k!=s],True,"joint:interactions"


def attach(panel, pit):
    audit = pit.copy()
    assert len(audit)
    assert not audit.duplicated(["series","month"]).any()
    assert audit.legally_available.all()
    assert audit.observation_month.lt(audit.month).all()
    known = audit.release_date.notna() & audit.release_date.ne("")
    assert audit.loc[known,"release_date"].le(audit.loc[known,"macro_vintage"]).all()
    assert audit.proved_released_by.eq(audit.macro_vintage).all()
    dates = pd.PeriodIndex(audit.month,freq="M")
    assert ((dates.to_timestamp()-pd.Timedelta(days=1)).strftime("%Y-%m-%d")==audit.macro_vintage).all()
    assert np.isfinite(audit.value).all()
    x = audit.pivot(index="month",columns="series",values="value").sort_index(axis=1)
    assert len(x)==52 and not x.isna().any().any() and set(x.index)==set(panel.month)
    series = list(x.columns)
    result = panel.merge(x.add_prefix("macro_"),on="month",validate="many_to_one")
    for s in series:
        result[f"interact_ml_{s}"] = result[f"macro_{s}"] * np.log1p(result.g2_ml)
        result[f"interact_qty_{s}"] = result[f"macro_{s}"] * np.arcsinh(result.g1_mean3/50)
    assert not result.filter(regex=r"^(macro_|interact_)").isna().any().any() and len(result)==len(panel)
    return result, series


def paired(monthly, out):
    rng=np.random.default_rng(SEED)
    rows=[]
    for (split, family), frame in monthly.groupby(["split","family"],sort=False):
        baseline = frame[frame.configuration.eq("base:D")].set_index("month")
        for config, group in frame.groupby("configuration",sort=False):
            if config=="base:D": continue
            status = group.set_index("month")
            if not status.status.eq("ok").all():
                raise ValueError(f"Incomplete macro results for {split}, {family}, {config}")
            planned = status["contrast"].iloc[0]
            for contrast in dict.fromkeys(("base:D",planned)):
                ref=baseline if contrast=="base:D" else frame[frame.configuration.eq(contrast)].set_index("month")
                for metric in METRICS:
                    d=(status[metric]-ref[metric]).sort_index().to_numpy()
                    n=len(d)
                    assert n==len(baseline) and np.isfinite(d).all()
                    index=(rng.integers(n,size=(2500,(n+1)//2,1))+np.arange(2))%n
                    draws=d[index.reshape(2500,-1)[:,:n]].mean(axis=1)
                    rows.append(dict(split=split,family=family,configuration=config,reference=contrast,metric=metric,months=n,
                        mean_delta=d.mean(),lower=np.quantile(draws,.025),upper=np.quantile(draws,.975),
                        wins=(d>1e-12).sum(),ties=(np.abs(d)<=1e-12).sum(),losses=(d< -1e-12).sum()))
    csv(pd.DataFrame(rows),out,"macro_paired_contrasts")


def run(args):
    with duckdb.connect() as c:
        p=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(args.data/"features.parquet")]).df()
        pit=c.execute("SELECT * FROM read_parquet(?)",[str(args.macro/"macro_point_in_time.parquet")]).df()
    panel, series=attach(p,pit)
    original=pd.read_csv(args.archived/"experiment_monthly_metrics.csv",dtype={"window":str})
    original=original[original.family.isin(MODELS)&original.group.eq("D")&original.window.eq("24")&
                      original.apply(lambda r:r.response==MODELS.get(r.family),axis=1)].copy()
    assert len(original)==66 and original.status.eq("ok").all()
    original["configuration"]="base:D"
    original["contrast"]=""
    original["source"]="archived no-macro rolling scores, reused"
    baseline_cols=choose_columns(panel,"D")
    results, configs=[],[]
    with threadpool_limits(limits=2):
        for config, members, interactions, contrast in recipes(series):
            predictors=baseline_cols + [f"macro_{s}" for s in members]
            if interactions:
                predictors += [f"interact_{kind}_{s}" for s in members for kind in ("ml","qty")]
            print(config, flush=True)
            for family, response in MODELS.items():
                configs.append(dict(family=family,configuration=config,contrast=contrast,
                    series=";".join(members),has_interactions=interactions,features=";".join(predictors),
                    window=24,model_params=json.dumps(model_for(family).get_params(),default=str),seed=SEED))
                for row in original[original.family.eq(family)].itertuples(index=False):
                    train=train_slice(panel,row.month,24)
                    target=panel[panel.month.eq(row.month)]
                    assert (len(train),len(target),train.month.min(),train.month.max())==(
                            row.n_train,row.candidates,row.train_start,row.train_end)
                    start=perf_counter()
                    model,transformer=fit(family,train,target,predictors,response,24)
                    fit_seconds=perf_counter()-start
                    start=perf_counter()
                    transformed=transformer.transform(target[predictors])
                    score=model.booster_.predict(transformed,num_threads=2) if family.startswith("lgb") else model.predict(transformed)
                    assert np.isfinite(score).all()
                    duration=perf_counter()-start
                    measured=metrics(s3.rank(target,score),family,response,row.entrant_total)
                    assert measured["pool_coverage"]==row.pool_coverage
                    results.append(dict(month=row.month,split=row.split,family=family,response=response,
                        configuration=config,contrast=contrast,source="new macro-only contrast",status="ok",
                        candidates=len(target),window=24,train_start=row.train_start,train_end=row.train_end,
                        n_train=len(train),seed=SEED,fit_seconds=fit_seconds,prediction_seconds=duration,**measured))
            csv(pd.concat([original,pd.DataFrame(results)],ignore_index=True),args.output,"macro_experiment_monthly")
    monthly=pd.concat([original,pd.DataFrame(results)],ignore_index=True)
    csv(pd.DataFrame(configs),args.output,"macro_experiment_configurations")
    summary=monthly.groupby(["split",*KEYS]).agg(months=("month","nunique"),precision=("precision","mean"),
          ndcg=("ndcg","mean"),entrant_hits=("entrant_hits","sum"),entrant_total=("entrant_total","sum"),
          ndcg_sd=("ndcg","std"),candidate_coverage=("pool_coverage","mean"),mae=("mae","mean")).reset_index()
    csv(summary,args.output,"macro_model_comparison")
    paired(monthly,args.output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","macro","archived","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    run(a)


if __name__=="__main__":
    main()
