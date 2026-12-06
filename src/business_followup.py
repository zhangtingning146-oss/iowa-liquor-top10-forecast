"""Targeted occurrence model, price association, and point-in-time evidence."""
import argparse
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from .business_decisions import read,history,demand_table
from .business_models import LEAN, regress
from .deepening_models import score_rows, split_for
from .system_study_data import csv
from .system_study_models import choose_columns,train_slice


def main():
    ap=argparse.ArgumentParser()
    for n in ("panel","cache","output"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args()
    with duckdb.connect() as c:
        p=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
        fine,prices,daily,prior=(read(c,a.cache,k) for k in ("fine","prices","target_daily","predictions"))
    labels=demand_table(daily).reset_index().rename(columns={"positive":"actual_pos","returns":"actual_ret"})
    f=p.merge(fine,on=["month","item_no"],validate="1:1").merge(prices,on=["month","item_no"],validate="1:1")
    f=f.merge(labels[["month","item_no","actual_pos","actual_ret"]],on=["month","item_no"],how="left",validate="1:1")
    f[["actual_pos","actual_ret"]]=f[["actual_pos","actual_ret"]].fillna(0)
    f["past_top"]=f.state_last_top.eq(1)
    cols=[k for k in choose_columns(f,"D")+LEAN if k!="g2_vendor"]
    full=pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    truth={m:z.sort_values("rank") for m,z in full.groupby("month")}
    metrics=[];predictions=[];probs=[];associations=[]
    name="components_hurdle"
    with threadpool_limits(limits=3):
        for month,target in f[f.month.ge("2025-01")].groupby("month"):
            started=perf_counter()
            train=train_slice(f,month,24)
            x,z=train[cols],target[cols]
            positive=train.actual_pos.gt(0)
            clf=lgb.LGBMClassifier(n_estimators=40,max_depth=5,num_leaves=15,learning_rate=.08,min_child_samples=35,
                        reg_lambda=3,n_jobs=3,random_state=42,verbosity=-1,deterministic=True,force_col_wise=True)
            clf.fit(x,positive)
            prob=clf.booster_.predict(z,num_threads=3)
            y=np.maximum(0,regress(x[positive],z,train.loc[positive,"actual_pos"]))
            re=np.maximum(0,regress(x,z,train.actual_ret))
            pos=prob*y
            net=pos-re
            prev=str(pd.Period(month,"M")-1)
            row,detail=score_rows(target,net,name,split_for(month),truth[month],truth[prev],perf_counter()-started,len(train),24)
            error=net-target.recorded_bottles
            metrics.append(dict(row,unit="net",mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2))))
            score=detail[["item_no","predicted_rank","score"]].merge(target[["item_no","actual_pos","actual_ret","recorded_bottles",
                    "g1_lag1","g1_mean3","g1_share1","past_top","th_ratio","price_latest","price_age"]],on="item_no",validate="1:1")
            score["predicted_positive"]=score.item_no.map(pd.Series(pos,index=target.item_no))
            score["predicted_net"]=score.score
            score["model"]=name;score["month"]=month;score["unit"]="net";predictions.append(score)
            probs.append(dict(month=month,n=len(target),brier=np.mean((prob-target.actual_pos.gt(0))**2),
                              true_positive_rate=target.actual_pos.gt(0).mean(),predicted_positive_rate=prob.mean()))
            eligible=target[target.price_change.notna()].copy()
            pbin=pd.qcut(eligible.price_latest,4,duplicates="drop")
            for label,h in eligible.assign(price_bin=pbin).groupby("price_bin",observed=True):
                move=h.recorded_bottles-h.g1_lag1
                if h.price_change.nunique()>1 and move.nunique()>1:
                    rho=spearmanr(h.price_change,move).statistic
                else: rho=np.nan
                associations.append(dict(month=month,price_band=str(label),n=len(h),rho=rho,mean_price_move=h.price_change.mean()))
    base=pd.read_csv(a.output/"monthly_experiment_metrics.csv")
    base=base[base.model.ne(name)]
    csv(pd.concat([base,pd.DataFrame(metrics)],ignore_index=True),a.output,"monthly_experiment_metrics")
    cfg=pd.read_csv(a.output/"experiment_configurations.csv")
    cfg=cfg[cfg.model.ne(name)]
    csv(pd.concat([cfg,pd.DataFrame([dict(model=name,quantity_unit="net",
        design="P(positive)*E[positive size | occurred]-E[returns]",seed=42,training_months=24)])],ignore_index=True),
        a.output,"experiment_configurations")
    csv(pd.DataFrame(probs),a.output,"purchase_occurrence_metrics")
    csv(pd.DataFrame(associations),a.output,"price_demand_association")
    result=pd.concat([prior[prior.model.ne(name)],pd.concat(predictions,ignore_index=True)],ignore_index=True)
    temp=a.cache/"predictions_update.parquet"
    with duckdb.connect() as c:
        c.register("res",result)
        c.execute("COPY res TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",[str(temp)])
    temp.replace(a.cache/"predictions.parquet")


if __name__=="__main__":
    main()
