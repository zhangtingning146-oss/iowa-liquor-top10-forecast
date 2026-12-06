"""Matched rolling positive/return residual paths and rank probability checks."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path("outputs/adaptive_inventory_study")
CACHE = Path("data/processed/adaptive_inventory_study")
MODELS = ("ewm", "mean3", "lgb_reg_daily")
MODES = ("nearest", "same_only", "size_group", "behavior", "fixed_returns")
QUANTILES = (.1,.25,.5,.6,.7,.75,.8,.85,.9,.95)
SEED = 42
DRAW_COUNT = 400


def read_parquet(path, columns=None):
    with duckdb.connect() as connection:
        relation=connection.read_parquet(str(path))
        if columns is not None:
            relation=relation.project(",".join(columns))
        return relation.df()


def write_parquet(frame,path):
    with duckdb.connect() as connection:
        connection.register("data",frame)
        connection.execute("COPY data TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",[str(path)])

def quantile_col(q):
    return f"q{round(100*q)}"


def historical_probabilities(count, total=10):
    result = np.zeros(len(count))
    remaining = np.ones(len(count), dtype=bool)
    while remaining.any():
        w = count[remaining]
        p = total*w/w.sum() if w.sum() else np.full(len(w), total/len(w))
        indices = np.flatnonzero(remaining)
        if p.max() <= 1:
            result[indices] = p
            break
        capped = indices[p>1]
        result[capped] = 1
        remaining[capped] = False
        total -= len(capped)
    return result


def index_donors(source, target, mode):
    scale = np.log1p(source.abs_scale.to_numpy())
    tgt = np.log1p(target.abs_scale.to_numpy())
    ix = pd.Index(source.item_no).get_indexer(target.item_no)
    exact = ix >= 0
    if mode != "same_only":
        for i in np.flatnonzero(~exact):
            allowed = np.ones(len(source), dtype=bool)
            if mode == "behavior":
                allowed = source.regime.eq(target.regime.iloc[i]).to_numpy()
            if mode == "size_group":
                allowed = (np.digitize(scale, np.log1p([12, 60, 240, 1200])) ==
                           np.digitize(tgt[i], np.log1p([12, 60, 240, 1200])))
            if not allowed.any():
                allowed[:] = True
            ix[i] = np.argmin(np.where(allowed, np.abs(scale-tgt[i]), np.inf))
    return ix, exact


def interval_metrics(y, q):
    median = q[.5]
    wis = .5*np.abs(y-median)
    metrics = {}
    for a, low, high in ((.5,.25,.75),(.2,.1,.9)):
        l,u = q[low],q[high]
        width = u-l
        wis += a/2*(width+2/a*(np.maximum(l-y,0)+np.maximum(y-u,0)))
        metrics[f"cover{round((1-a)*100)}"]=(y>=l)&(y<=u)
        metrics[f"width{round((1-a)*100)}"]=width
    metrics["wis"]=wis/2.5
    for tau, prediction in q.items():
        metrics["pinball_"+quantile_col(tau)] = np.maximum(tau*(y-prediction),(tau-1)*(y-prediction))
    return metrics


def run():
    p = read_parquet(CACHE/"points.parquet")
    profile = pd.read_csv(ROOT/"product_behavior_profiles.csv", dtype={"item_no": str})
    truth = pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv", dtype={"item_no":str})
    truth = truth[truth.month.lt("2026-11") & truth["rank"].le(10)]
    p = p[p.model.isin(MODELS)].copy()
    p["ep"]=(p.actual_positive-p.predicted_positive)/np.sqrt(1+p.predicted_positive)
    p["er"]=(p.actual_returns-p.predicted_returns)/np.sqrt(1+p.predicted_returns)
    months=sorted(p.month.unique())
    groups={(m,k):g.reset_index(drop=True) for (m,k),g in p.groupby(["month","model"])}
    stats=[]; audit=[]; calibration=[]; details=[]; misses=[]
    for j, month in enumerate(months):
        if month<"2025-01":
            continue
        old=months[j-12:j]
        assert len(old)==12 and old[-1]<month
        sampled=np.random.default_rng(SEED+j).integers(0,len(old),DRAW_COUNT)
        hist=truth[truth.month.isin(old)]
        for model in MODELS:
            target=groups[month,model]
            f=profile[profile.month.eq(month)].set_index("item_no").loc[target.item_no]
            y=target.actual_positive.to_numpy()
            actual=truth[truth.month.eq(month)]
            actual_top=target.item_no.isin(actual.item_no).to_numpy()
            prior_top=target.item_no.isin(hist[hist.month.eq(old[-1])].item_no).to_numpy()
            baseline={
                "uniform":np.full(len(y),10/len(y)),
                "prior_frequency": historical_probabilities(hist.item_no.value_counts().reindex(target.item_no,fill_value=0).to_numpy()),
                "persistence_probability":prior_top.astype(float),
            }
            assert np.isclose(baseline["prior_frequency"].sum(),10)
            cohorts={"all":np.ones(len(y),bool),"prior_top20":f.last_rank.between(1,20).to_numpy(),
                     "boundary_8_20":f.last_rank.between(8,20).to_numpy()}
            cohorts.update({r:f.regime.eq(r).to_numpy() for r in f.regime.unique()})
            scale_bin=np.digitize(target.abs_scale.to_numpy(),[12,60,240,1200])
            cohorts.update({f"size_{level}":scale_bin==level for level in range(5)})
            if model=="ewm":
                misses.append(dict(month=month,actual_top=len(actual),candidate_hits=int(actual_top.sum()),
                                   omitted_ids=";".join(actual.loc[~actual.item_no.isin(target.item_no),"item_no"])))
            point=target.predicted_positive.to_numpy()
            ret=target.predicted_returns.to_numpy()
            for mode in MODES:
                pos=np.empty((DRAW_COUNT,len(y)))
                returns=np.empty_like(pos)
                exact_count=np.zeros(len(y),int)
                proxy_count=np.zeros(len(y),int)
                for k, prior in enumerate(old):
                    slots=sampled==k
                    source=groups[prior,model]
                    ix, exact=index_donors(source,target,mode)
                    ep=np.where(ix>=0,source.ep.to_numpy()[ix],0)
                    er=np.where(ix>=0,source.er.to_numpy()[ix],0)
                    pos[slots]=np.maximum(0,point+ep*np.sqrt(1+point))
                    returns[slots]=ret if mode=="fixed_returns" else np.maximum(0,ret+er*np.sqrt(1+ret))
                    exact_count+=slots.sum()*exact
                    proxy_count+=slots.sum()*((ix>=0)&~exact)
                net=pos-returns
                top=np.argsort(-net,axis=1,kind="stable")[:,:10]
                prob=np.bincount(top.ravel(),minlength=len(y))/DRAW_COUNT
                assert np.isclose(prob.sum(),10)
                q={t:np.quantile(pos,t,axis=0) for t in QUANTILES}
                qnet={t:np.quantile(net,t,axis=0) for t in QUANTILES}
                metrics=interval_metrics(y,q)
                metrics.update({"net_"+k:v for k,v in interval_metrics(target.actual_net.to_numpy(),qnet).items()})
                detail=target[["month","item_no","model"]].assign(mode=mode,top10_prob=prob,
                    exact_draws=exact_count,proxy_draws=proxy_count)
                for t in QUANTILES:
                    detail[quantile_col(t)]=q[t]
                details.append(detail.assign(net_q10=qnet[.1],net_q90=qnet[.9]))
                method=f"{model}_{mode}"
                variants={method:prob}
                if model=="ewm" and mode=="nearest":
                    variants.update(baseline)
                for name, est in variants.items():
                    for cohort, mask in cohorts.items():
                        if not mask.any():
                            continue
                        v=est[mask]; label=actual_top[mask]
                        brier=np.mean((v-label)**2)
                        b0=np.mean((baseline["prior_frequency"][mask]-label)**2)
                        row=dict(month=month,method=name,cohort=cohort,n=mask.sum(),actual_top10=label.sum(),
                                 probability_sum=v.sum(),brier=brier,brier_skill_frequency=1-brier/b0 if b0 else np.nan,
                                 log_loss=-np.mean(np.log(np.where(label,v,1-v).clip(1e-6,1))))
                        if name==method:
                            row.update({key:values[mask].mean() for key,values in metrics.items()})
                            audit.append(dict(month=month,model=model,mode=mode,cohort=cohort,
                                exact_draws=exact_count[mask].sum(),proxy_draws=proxy_count[mask].sum(),
                                zero_shock_draws=DRAW_COUNT*mask.sum()-(exact_count[mask]+proxy_count[mask]).sum(),
                                mean_abs_oof_positive_error=np.abs(y[mask]-point[mask]).mean(),
                                mean_abs_standardized_error=np.abs((y[mask]-point[mask])/np.sqrt(1+point[mask])).mean()))
                        stats.append(row)
                        bins=np.minimum(9,np.floor(v*10).astype(int))
                        for b in np.unique(bins):
                            selected=bins==b
                            calibration.append(dict(month=month,method=name,cohort=cohort,bin=b,n=selected.sum(),
                                predicted_sum=v[selected].sum(),observed_sum=label[selected].sum()))
    pd.DataFrame(stats).to_csv(ROOT/"probability_baseline_comparison.csv",index=False)
    pd.DataFrame(audit).to_csv(ROOT/"residual_proxy_audit.csv",index=False)
    pd.DataFrame(misses).to_csv(ROOT/"probability_candidate_coverage.csv",index=False)
    c=pd.DataFrame(calibration)
    c["period"]=c.month.str[:4]
    c=c.groupby(["period","method","cohort","bin"],as_index=False)[["n","predicted_sum","observed_sum"]].sum()
    c["mean_probability"]=c.predicted_sum/c.n
    c["observed_rate"]=c.observed_sum/c.n
    c.to_csv(ROOT/"probability_calibration_by_cohort.csv",index=False)
    write_parquet(pd.concat(details,ignore_index=True),CACHE/"probabilities.parquet")


if __name__ == "__main__":
    run()
