"""Matched summaries and figures for the adaptive supply study."""
import os

import numpy as np
import pandas as pd

from .adaptive_probability import CACHE, ROOT


def paired_stats(deltas):
    x=np.asarray(deltas)
    rng=np.random.default_rng(42)
    blocks=rng.integers(0,len(x),size=(4000,(len(x)+1)//2))
    samples=np.stack((blocks,(blocks+1)%len(x)),axis=-1).reshape(4000,-1)[:,:len(x)]
    low,high=np.quantile(x[samples].mean(axis=1),[.025,.975])
    return dict(delta_mean=x.mean(),worst=x.min(),best=x.max(),wins=(x>1e-9).sum(),ties=(np.abs(x)<=1e-9).sum(),
                losses=(x< -1e-9).sum(),block2_low=low,block2_high=high)


def comparisons():
    model=pd.read_csv(ROOT/"adaptive_monthly_metrics.csv")
    rows=[]
    for (period,method),x in model.groupby(["split","model"]):
        x=x.set_index("month").sort_index()
        for ref in ("ewm","mean3","fixed_ewm_ridge"):
            b=model[model.split.eq(period)&model.model.eq(ref)].set_index("month").loc[x.index]
            for metric in ("precision","ndcg","entrant_hits","mae"):
                delta=b[metric]-x[metric] if metric=="mae" else x[metric]-b[metric]
                rows.append(dict(period=period,model=method,baseline=ref,metric=metric,**paired_stats(delta)))
    pd.DataFrame(rows).to_csv(ROOT/"adaptive_paired_comparison.csv",index=False)
    inv=pd.read_csv(ROOT/"inventory_monthly_differences.csv")
    rows=[]
    for (period,policy),g in inv.groupby([inv.month.str[:4],"policy"]):
        for col in ("service_delta","holding_delta"):
            # Complete paths stay intact. No independent-month resampling of accumulated inventory.
            metrics=paired_stats(g[col].to_numpy())
            metrics.pop("block2_low");metrics.pop("block2_high")
            rows.append(dict(period=period,policy=policy,metric=col,**metrics))
    pd.DataFrame(rows).to_csv(ROOT/"inventory_path_stability.csv",index=False)


def figures():
    os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mplcache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    frontier=pd.read_csv(ROOT/"service_capital_frontier.csv").query("period=='all'")
    policies=("ewm:point","ewm:q75","ewm:safety","mean3:q75","lgb_reg_daily:q75","ridge_gate:point")
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for (metric,g),ax in zip(frontier.groupby("metric"),axes.ravel(),strict=True):
        for label in policies:
            x=g[g.policy.eq(label)].sort_values("factor")
            ax.scatter(x.mean_holding/1e6,x.service*100,s=20,label=label)
        x=g[g.pareto].sort_values("mean_holding")
        ax.plot(x.mean_holding/1e6,x.service*100,color="#334155",lw=.9,ls="--",label="Pareto (all tested)")
        ax.set(title=metric.replace("_"," ").title(),xlabel="Mean on-hand capital (USD million)",ylabel="Service (%)")
        ax.grid(alpha=.22)
    handles,labels=axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=4,frameon=False,fontsize=8)
    fig.savefig(ROOT/"service_capital_frontier.png",dpi=170)
    plt.close(fig)
    x=pd.read_csv(ROOT/"probability_calibration_by_cohort.csv").query("cohort=='boundary_8_20'")
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True,layout="constrained")
    for (period,g),ax in zip(x.groupby("period"),axes,strict=True):
        for label in ("ewm_nearest","mean3_nearest","lgb_reg_daily_nearest","prior_frequency"):
            p=g[g.method.eq(label)]
            ax.plot(p.mean_probability,p.observed_rate,"o-",label=label.replace("_nearest",""),lw=1,ms=3)
        ax.plot([0,1],[0,1],ls="--",lw=.8,color="gray")
        ax.set(title=f"{period} · prior ranks 8–20",xlabel="Mean predicted probability",ylabel="Observed Top 10 frequency")
        ax.set_xlim(-.02,1.02);ax.set_ylim(-.02,1.02)
    axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/"boundary_probability_calibration.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    comparisons()
    figures()
