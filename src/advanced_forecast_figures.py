"""Render compact course-report figures from completed validation results."""
from pathlib import Path
import os

import pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(Path('data/processed/advanced_forecasting_study/matplotlib')))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .advanced_forecast_report import OUT
from .advanced_forecast_summary import NAMES

LABELS=["Agave tequila","US vodka","Flavored vodka","Straight bourbon","Canadian whisky"]


def run():
    m=pd.read_csv(OUT/"monthly_validation.csv",dtype={"code":str})
    choice=pd.read_csv(OUT/"final_22_month_model_selection.csv",dtype={"code":str})
    fig,axes=plt.subplots(2,3,figsize=(13,6.3),layout="constrained")
    for ax,(code,label) in zip(axes.ravel(),zip(NAMES,LABELS,strict=True)):
        s=choice[(choice.code==code)&(choice.task=="ranking")].iloc[0]
        frame=m[(m.code==code)&m.model.isin([s.model,s.baseline])].pivot(index="month",columns="model",values="ndcg")
        series=[(s.baseline,"#858381"),(s.model,"#21606a")] if s.baseline!=s.model else [(s.model,"#21606a")]
        for name,color in series:
            ax.plot(np.arange(len(frame)),frame[name],label=name,marker=".",lw=1.3,color=color)
        ax.axvline(11.5,color="#a2694a",linestyle="--",lw=.8)
        ax.set(xticks=[0,6,12,18,21],xticklabels=[frame.index[j] for j in (0,6,12,18,21)],
            title=label,ylabel="NDCG@10")
        ax.tick_params(axis="x",rotation=30,labelsize=8)
        ax.legend(fontsize=8,loc="lower left")
        ax.grid(axis="y",alpha=.23)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Rolling validation · models and baselines selected on all 22 months")
    fig.savefig(OUT/"monthly_rank_comparison.png",dpi=170)
    plt.close(fig)
    p=pd.read_csv(OUT/"paired_monthly_uncertainty.csv",dtype={"code":str})
    p=p[(p.period=="all")&(p.metric=="ndcg")].set_index("code").reindex(NAMES)
    fig,ax=plt.subplots(figsize=(8.6,3.7),layout="constrained")
    ax.errorbar(p["mean"]*100,np.arange(len(p)),xerr=[(p["mean"]-p.p025)*100,(p.p975-p["mean"])*100],fmt="o",color="#21606a",capsize=3)
    ax.axvline(0,color="#858381",lw=1,ls="--")
    ax.set(yticks=np.arange(len(p)),yticklabels=LABELS,xlabel="NDCG@10 difference (percentage points)",
        title="Selected ranking model vs tuned baseline · paired two-month blocks")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    fig.savefig(OUT/"paired_ranking_uncertainty.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    run()
