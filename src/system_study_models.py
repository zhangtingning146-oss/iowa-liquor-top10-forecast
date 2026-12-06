"""Fixed-recipe rolling benchmark for the independent zero-fill study."""
import argparse
import json
from time import perf_counter
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, CatBoostRanker
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRanker, XGBRegressor

from . import stage3 as s3
from .system_study_data import csv

SEED = 42
RANKERS = ("lgb_rank","xgb_rank","cat_rank")
LINEARS = ("ols","ridge","lasso","elastic")
BASELINES = {"last_month":"base_last","mean3":"g1_mean3","mean6":"g1_mean6",
             "weighted6":"base_weight6","ewm":"base_ewm","year":"base_year","seasonal3":"base_seasonal3"}
WINDOWS = (12,24,36,48,"expanding","recent_weighted")


def model_for(family):
    trees=dict(n_estimators=60,max_depth=5,random_state=SEED,n_jobs=2)
    gb=dict(**trees,learning_rate=.07,reg_lambda=3)
    cat=dict(iterations=60,depth=5,learning_rate=.07,l2_leaf_reg=3,random_seed=SEED,
             thread_count=2,verbose=False,allow_writing_files=False)
    factories={
      "ols":lambda:LinearRegression(),
      "ridge":lambda:Ridge(alpha=30),
      "lasso":lambda:Lasso(alpha=.2,max_iter=20000,tol=.0005),
      "elastic":lambda:ElasticNet(alpha=.2,l1_ratio=.5,max_iter=20000,tol=.0005),
      "rf":lambda:RandomForestRegressor(**trees,min_samples_leaf=20,max_features=.8),
      "extra":lambda:ExtraTreesRegressor(**trees,min_samples_leaf=20,max_features=.8),
      "lgb_reg":lambda:lgb.LGBMRegressor(**gb,num_leaves=15,min_child_samples=35,verbosity=-1,deterministic=True,force_col_wise=True),
      "lgb_rank":lambda:lgb.LGBMRanker(**gb,num_leaves=15,min_child_samples=35,verbosity=-1,deterministic=True,
        force_col_wise=True,objective="lambdarank",label_gain=list(range(11)),lambdarank_truncation_level=13),
      "xgb_reg":lambda:XGBRegressor(**gb,tree_method="hist",min_child_weight=15),
      "xgb_rank":lambda:XGBRanker(**gb,tree_method="hist",min_child_weight=15,
        objective="rank:ndcg",ndcg_exp_gain=False,lambdarank_num_pair_per_sample=13,lambdarank_pair_method="topk"),
      "cat_reg":lambda:CatBoostRegressor(**cat,loss_function="RMSE"),
      "cat_rank":lambda:CatBoostRanker(**cat,loss_function="PairLogit"),
    }
    return factories[family]()


def train_slice(panel, origin, window):
    train=panel[panel.month.lt(origin)]
    if isinstance(window,int):
        train=train[train.month.ge(str(pd.Period(origin,freq="M")-window))]
        if train.month.nunique()!=window:
            return None
    return train


def choose_columns(panel, group):
    versions={"A":("g1_",),"B":("g1_","g2_"),"C":("g1_","g2_","g3_"),
              "D":("g1_","g2_","g3_","g4_"),"E":("g1_","g2_","g3_","g4_","g5_"),
              "F":("g1_","g2_","g3_","g4_","g5_","ix_"),
              "without_g2":("g1_","g3_","g4_"),"without_g3":("g1_","g2_","g4_"),
              "without_g4":("g1_","g2_","g3_")}
    return [k for k in panel if k.startswith(versions[group])]


def fit(family, train, test, cols, response, window):
    assert train.month.max()<test.month.min()
    assert not train[cols].isna().any().any() and not test[cols].isna().any().any()
    category=[k for k in cols if k=="g2_vendor"]
    numeric=[k for k in cols if k not in category]
    encoder=ColumnTransformer([
        ("numeric",StandardScaler() if family in LINEARS else "passthrough",numeric),
        ("vendor",OneHotEncoder(handle_unknown="ignore",min_frequency=5,sparse_output=False),category),
    ])
    x=encoder.fit_transform(train[cols]); model=model_for(family)
    y=train.recorded_bottles if response=="bottles" else train.label_share
    weights={}
    if window=="recent_weighted":
        age=pd.Period(test.month.iloc[0],freq="M").ordinal-pd.PeriodIndex(train.month,freq="M").asi8
        weights={"sample_weight":np.exp2(-(age-1)/12)}
    if family in RANKERS:
        gain=s3.labels(train)
        groups=train.groupby("month",sort=False).size().tolist()
        assert train.month.is_monotonic_increasing and sum(groups)==len(train)
        if family=="lgb_rank":
            # LightGBM query weights are represented as per-row constants inside a query.
            model.fit(x,gain,group=groups,**weights)
        if family=="xgb_rank":
            model.fit(x,gain,group=groups)
        if family=="cat_rank":
            model.fit(x,gain,group_id=pd.factorize(train.month,sort=False)[0])
    else:
        model.fit(x,y,**weights)
    return model,encoder


def metrics(scored, family, response, entrant_total):
    m=s3.evaluate(scored,"lgb_rank")
    top=scored.head(10)
    both=top[top.actual_rank.le(10)]
    m["entrant_recall"]=m["entrant_hits"]/entrant_total if entrant_total else np.nan
    m["entrant_total"]=entrant_total
    m["hit_rank_mae"]=(both.actual_rank-both.predicted_rank).abs().mean()
    m["hit_rank_spearman"]=spearmanr(both.actual_rank,both.predicted_rank).statistic if len(both)>1 else np.nan
    m["capped_top10_rank_mae"]=(top.actual_rank.fillna(11).clip(upper=11)-top.predicted_rank).abs().mean()
    if response=="bottles" and family not in RANKERS and family!="last_month":
        e=scored.score-scored.recorded_bottles
        m["mae"]=e.abs().mean();m["rmse"]=np.sqrt(np.mean(e**2))
        m["normalized_mae"]=e.abs().sum()/max(1,scored.recorded_bottles.abs().sum())
    return m


def comparisons(results,out):
    ok=results.query("status=='ok'").copy()
    chosen=ok.groupby(["split","family","group","window","response"],dropna=False).agg(
        months=("month","nunique"),precision=("precision","mean"),ndcg=("ndcg","mean"),ndcg_sd=("ndcg","std"),
        entrant_hits=("entrant_hits","sum"),entrant_total=("entrant_total","sum"),mae=("mae","mean"),
        rmse=("rmse","mean"),fit_seconds=("fit_seconds","sum")).reset_index()
    csv(chosen,out,"model_comparison")
    csv(chosen[chosen.family.isin(["ridge","lgb_reg","lgb_rank"])&chosen.window.eq("24")],out,"feature_ablation")
    validation_ok=ok[ok.split.eq("validation")]
    top_baseline=(validation_ok[validation_ok.family.isin(BASELINES)].groupby("family").ndcg.mean().idxmax())
    paired=[]; details=[]
    rng=np.random.default_rng(SEED)
    for split,f in ok.groupby("split"):
        baseline=f[f.family.eq(top_baseline)].set_index("month")
        for keys,g in f.groupby(["family","group","window","response"]):
            for metric in ("ndcg","precision"):
                d=(g.set_index("month")[metric]-baseline[metric]).dropna().sort_index()
                n=len(d)
                if n<2: continue
                for m,v in d.items():
                    details.append(dict(split=split,family=keys[0],group=keys[1],window=keys[2],response=keys[3],
                                        month=m,metric=metric,baseline=top_baseline,delta=v))
                k=rng.integers(n,size=(2500,(n+1)//2,1))
                ids=((k+np.arange(2))%n).reshape(2500,-1)[:,:n]
                draw=d.to_numpy()[ids].mean(axis=1)
                paired.append(dict(split=split,family=keys[0],group=keys[1],window=keys[2],response=keys[3],
                    metric=metric,baseline=top_baseline,months=n,mean=d.mean(),lower=np.quantile(draw,.025),
                    upper=np.quantile(draw,.975),wins=(d>1e-12).sum(),ties=(d.abs()<=1e-12).sum(),losses=(d< -1e-12).sum()))
    csv(pd.DataFrame(paired),out,"paired_baseline_comparison")
    csv(pd.DataFrame(details),out,"paired_baseline_monthly")
    primary=ok[ok.group.eq("D")&ok.response.isin(["bottles","rank"])]
    windows=[]
    for (split,family,response),g in primary.groupby(["split","family","response"]):
        available=sorted(g.window.unique())
        common=set.intersection(*(set(g.loc[g.window.eq(w),"month"]) for w in available))
        for w in available:
            z=g[g.window.eq(w)&g.month.isin(common)]
            windows.append(dict(split=split,family=family,response=response,window=w,months=len(common),
                common_months=";".join(sorted(common)),ndcg=z.ndcg.mean(),precision=z.precision.mean()))
    csv(pd.DataFrame(windows),out,"window_common_origins")


def run(panel,out,totals):
    configs=[]
    for family in BASELINES: configs.append((family,"A","none","bottles"))
    for family in LINEARS:
        for y in ("bottles","share"): configs.append((family,"D",24,y))
    for family in ("rf","extra","lgb_reg","xgb_reg","cat_reg",*RANKERS):
        configs.append((family,"D",24,"rank" if family in RANKERS else "bottles"))
    for family in ("ridge","lgb_reg","lgb_rank"):
        y="rank" if family in RANKERS else "bottles"
        for group in ("A","B","C","without_g2","without_g3"):
            configs.append((family,group,24,y))
        if "g5_level" in panel:
            for group in ("E","F"): configs.append((family,group,24,y))
        for window in WINDOWS:
            if window!=24: configs.append((family,"D",window,y))
    configs.append(("archived_imputation","original",24,"bottles"))
    configurations=[]; result=[]; top_details=[]
    for family,group,window,response in configs:
        cols=[] if family in BASELINES or family=="archived_imputation" else choose_columns(panel,group)
        params=({"field":BASELINES[family]} if family in BASELINES else {"alpha":30,"preprocessor":"frozen Stage 3 rule"}
                if family=="archived_imputation" else model_for(family).get_params())
        configurations.append(dict(family=family,group=group,window=window,response=response,features=";".join(cols),
                                   seed=SEED,params=json.dumps(params,default=str)))
        print(f"{family} {group} {window} {response}",flush=True)
        for month in sorted(panel.loc[panel.month.ge("2025-01"),"month"].unique()):
            test=panel[panel.month.eq(month)]
            train=train_slice(panel,month,window)
            row=dict(month=month,split="validation" if month.startswith("2025") else "exploratory",
                family=family,group=group,response=response,window=str(window),candidates=len(test),seed=SEED,
                historical_transaction_cutoff=str((pd.Period(month,freq="M")-1).end_time.date()),
                historical_publication_timestamp="historical release vintage unavailable",
                macro_vintage=test.macro_vintage.iloc[0] if "macro_vintage" in test and group in ("E","F") else "")
            if train is None:
                result.append(dict(row,status="unavailable",reason="fewer months than fixed window"))
                continue
            row.update(train_start=train.month.min(),train_end=train.month.max(),n_train=len(train))
            try:
                t=perf_counter()
                if family in BASELINES:
                    row.update(train_start="",train_end="",n_train=0)
                    scores=test[BASELINES[family]].to_numpy()
                    fit_seconds=0; prediction_seconds=perf_counter()-t
                elif family=="archived_imputation":
                    original=[k for k in panel if not k.startswith(("g1_","g2_","g3_","g4_","g5_","ix_","history_")) and
                              k not in ("optional_price","optional_price_reason","history_no_order_t1","history_recorded_net_zero_t1","history_amount_t1_for_audit","base_ewm","base_year","base_seasonal3","label_share",
                                        "macro_vintage","observation_month","lag_months","series")]
                    scores,_,_=s3.fit_score("ridge",train[original],test[original])
                    fit_seconds=perf_counter()-t; prediction_seconds=np.nan
                else:
                    model,encoder=fit(family,train,test,cols,response,window)
                    fit_seconds=perf_counter()-t; t=perf_counter()
                    x=encoder.transform(test[cols])
                    scores=model.booster_.predict(x,num_threads=2) if family.startswith("lgb") else model.predict(x)
                    prediction_seconds=perf_counter()-t
                assert np.isfinite(scores).all()
                scored=s3.rank(test,scores)
                result.append(dict(row,status="ok",fit_seconds=fit_seconds,prediction_seconds=prediction_seconds,
                    **metrics(scored,family,response,totals[month])))
                top_details.append(scored.loc[scored.predicted_rank.le(10)|scored.actual_rank.le(10),
                    ["month","item_no","score","predicted_rank","actual_rank","actual_bottles"]].assign(
                    family=family,group=group,window=str(window),response=response))
            except Exception as exc:
                result.append(dict(row,status="failed",reason=f"{type(exc).__name__}: {exc}"))
        csv(pd.DataFrame(result),out,"experiment_monthly_metrics")
        csv(pd.DataFrame(configurations),out,"experiment_configurations")
    csv(pd.concat(top_details,ignore_index=True),out,"top10_predictions")
    comparisons(pd.DataFrame(result),out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if not pd.read_csv(a.data/"leakage_test_results.csv").passed.all():
        raise ValueError("Data acceptance failed")
    with duckdb.connect() as c:
        panel=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.data/"features.parquet")]).df()
    macro=a.data/"macro_point_in_time.parquet"
    if macro.is_file():
        with duckdb.connect() as c:
            v=c.execute("SELECT * FROM read_parquet(?)",[str(macro)]).df()
        panel=panel.merge(v,on="month",how="left",validate="many_to_one")
        panel["ix_level_ml"]=panel.g5_level*np.log1p(panel.g2_ml)
        panel["ix_level_qty"]=panel.g5_level*np.arcsinh(panel.g1_mean3/50)
    totals=pd.read_csv(a.data/"market_monthly_statistics.csv").set_index("month").entrants
    with threadpool_limits(limits=2):
        run(panel,a.output,totals)


if __name__=="__main__":
    main()
