"""Reproducible comparison tables, stock frontier, and transaction case evidence."""
import argparse
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .business_decisions import read
from .deepening_december import check_frozen
from .system_study_data import csv


def links(out):
    entries=[
        ("same-spec transaction USD per bottle","local archived annual order CSVs","yes","Positive USD / positive bottles by SKU, volume and pack; as-of daily median and age"),
        ("current Iowa product price booklet","https://shop.iowaabd.com/assets/media/10gnXJ94sBXt.pdf","no","Month-specific current book with SKU/pack/price; continuous historical release/coverage not verified"),
        ("inventory and deliveries","https://revenue.iowa.gov/alcohol/products-ordering/inventory-deliveries","no","Department describes current 14-day product snapshot; no verifiable point-in-time archive through 2021–26"),
        ("current snapshot display","https://shop.iowaabd.com/snapshot/inventory","no","Current values and account links; no complete archived historical stocking or distribution records verified"),
        ("list and promotional price guidance","https://revenue.iowa.gov/permits-licensing/alcohol/alcohol-guidance/alcohol-quantity-discounts","no","Rules describe temporary price reductions; no evidence a specific SKU's historical order was caused by a promotion"),
        ("Google Trends Iowa SKU searches","https://support.google.com/trends/answer/4365533","no","Sampled, query-range normalized, low-volume zeros; no archived comparable point-in-time series verified"),
        ("Casey's government subset","https://data.iowa.gov/catalog/dataset/1072","validation only","Single chain catalog; not counted as additional raw orders"),
        ("Hy-Vee government subset","https://data.iowa.gov/catalog/dataset/1080","validation only","Single chain catalog; not counted as additional raw orders"),
        ("Walmart government subset","https://data.iowa.gov/catalog/dataset/1083","validation only","Single chain catalog; not counted as additional raw orders"),
        ("Target government subset listing","https://catalog.data.gov/?q=store+sales","validation only","Official federal catalog lists the Iowa Target subset; no source rows appended"),
        ("retail chains used in model","https://data.iowa.gov/catalog/dataset/1263","names only","Past official transaction names matched by narrow exact-token rules; no chain view merged")]
    csv(pd.DataFrame(entries,columns=["source","location","used_historically","evidence"]),out,"external_data_inventory")


def comparison(out, prediction, truth):
    raw=pd.read_csv(out/"monthly_experiment_metrics.csv").drop(columns="exact_rate",errors="ignore")
    q=prediction.merge(truth[["month","item_no","rank"]],on=["month","item_no"],how="left",validate="many_to_one")
    exact=q.assign(exact=q["rank"].eq(q.predicted_rank)&q.predicted_rank.le(10)).groupby(["month","model"]).exact.sum()/10
    raw=raw.merge(exact.rename("exact_rate").reset_index(),on=["month","model"],validate="1:1")
    assert len(raw)==len(exact)
    csv(raw,out,"monthly_experiment_metrics")
    result=raw.groupby(["split","model","unit"]).agg(months=("month","size"),precision=("precision","mean"),
                ndcg=("ndcg","mean"),exact=("exact_rate","mean"),entrant_hits=("entrant_hits","sum"),entrant_total=("entrants","sum"),
                mae=("mae","mean"),rmse=("rmse","mean"),worst_ndcg=("ndcg","min"),runtime=("seconds","sum")).reset_index()
    result=result.sort_values(["split","ndcg"],ascending=[True,False])
    csv(result,out,"fine_grained_model_comparison")
    temporal=result.model.str.startswith(("day_","week_","monthly_"))|result.model.isin(["lgb_reg_D","ewm","mean3"])
    csv(result[temporal],out,"temporal_aggregation_comparison")
    hierarchy=result.model.str.contains("bottom_up|direct_group_features")|result.model.isin(["lgb_reg_D","ewm"])
    identity=result[result.model.eq("lgb_reg_D")].assign(model="topdown_scale_reconciled")
    csv(pd.concat([result[hierarchy],identity],ignore_index=True),out,"hierarchical_forecast_comparison")
    decomp=result.model.str.startswith("components_")|result.model.isin(["lgb_reg_D","lgb_reg_lean","ewm"])
    csv(result[decomp],out,"demand_decomposition_comparison")
    optional=pd.DataFrame([dict(model="Chronos / TimesFM",status="not run",reason="Model training date and overlap with Iowa evaluation samples were not verifiable for prospective evidence"),
                      dict(model="N-HiTS / DeepAR / TFT / PatchTST",status="not run",reason="Optional neural extensions were not selected; kept direct global tree and intermittent-demand controls"),
                      dict(model="MinT",status="not run",reason="Store assignments are redefined at each origin; covariance for the SKU/group hierarchy is not stable with only monthly folds"),
                      dict(model="Global store-SKU leaf learner",status="not run",reason="Tested the pooled group learner, not all store-SKU combinations"),
                      dict(model="One-week / one-month lead times",status="not run",reason="Primary inventory experiment is monthly zero lead; these require independent information cutoffs")])
    advanced=result[temporal|result.model.str.contains("seed|numeric|price")].assign(status="success")
    csv(pd.concat([advanced,optional],ignore_index=True),out,"advanced_model_comparison")
    rows=[];rng=np.random.default_rng(42)
    pair={}
    for f in ("ridge","lgb_reg","cat_reg","lgb_rank"):
        for tag in ("daily","weekly","stores","full","lean"):
            pair[f"{f}_{tag}"]=f"{f}_D"
    pair["conditional_same_spec_price"]="lgb_reg_lean_numeric"
    comparisons=[(k,v,"feature ablation") for k,v in pair.items()]
    comparisons.extend((k,"ewm","strong baseline") for k in result.model.unique() if k!="ewm")
    deltas=[]
    for split,g in raw.groupby("split"):
        for k,base,kind in comparisons:
            a=g[g.model.eq(k)].set_index("month")
            b=g[g.model.eq(base)].set_index("month")
            for metric in ("ndcg","precision","mae","entrant_hits"):
                d=(a[metric]-b[metric]).sort_index().dropna()
                if len(d)<2:continue
                n=len(d); x=d.to_numpy().copy(); x[np.abs(x)<1e-12]=0
                indexes=((rng.integers(n,size=(2500,(n+1)//2,1))+np.arange(2))%n).reshape(2500,-1)[:,:n]
                boot=x[indexes].mean(axis=1)
                good=-x if metric=="mae" else x
                rows.append(dict(split=split,model=k,reference=base,kind=kind,metric=metric,months=n,delta=x.mean(),
                                  low=np.quantile(boot,.025),high=np.quantile(boot,.975),
                                  wins=(good>0).sum(),ties=(good==0).sum(),losses=(good<0).sum()))
                deltas.extend(dict(month=m,model=k,reference=base,kind=kind,metric=metric,value=d) for m,d in zip(d.index,x))
    paired=pd.DataFrame(rows)
    csv(paired[paired.kind.eq("feature ablation")],out,"feature_ablation")
    csv(paired,out,"paired_model_comparison")
    csv(pd.DataFrame(deltas),out,"paired_monthly_model_deltas")


def figures(out):
    frontier=pd.read_csv(out/"service_capital_frontier.csv").query("objective=='equal_sku'")
    general=pd.read_csv(out/"inventory_policy_comparison.csv")
    policies=list(frontier.policy.unique())
    colors=dict(zip(policies,plt.get_cmap("tab10").colors))
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for a,split in zip(ax,("validation","exploratory"),strict=True):
        f=frontier[frontier.split.eq(split)]
        for name,h in f.groupby("policy"):
            h=h.sort_values("budget_ratio")
            a.plot(h.mean_stock_capital/1000,100*h.service_weighted,"o-",label=name,color=colors[name],ms=4)
        a.set(title="2025 validation" if split=="validation" else "2026 Jan–Oct exploration",
              xlabel="Average inventory value (USD proxy, thousands)",ylabel="Bottle-weighted fill rate (%)")
        a.grid(alpha=.22)
    ax[1].legend(frameon=False,fontsize=8,loc="lower right")
    fig.savefig(out/"service_capital_frontier.png",dpi=170)
    plt.close(fig)
    common=[]
    for (split,objective,policy),h in general.groupby(["split","objective","policy"]):
        h=h.sort_values("mean_stock_capital")
        for goal in (.75,.80,.85,.90):
            eligible=h[h.service_weighted.ge(goal)]
            if len(eligible):
                r=eligible.iloc[0]
                common.append(dict(split=split,objective=objective,policy=policy,target_bottle_fill=goal,
                    measured_rate=r.service_weighted,minimum_sampled_capital=r.mean_stock_capital,budget_ratio=r.budget_ratio))
            else:
                common.append(dict(split=split,objective=objective,policy=policy,target_bottle_fill=goal))
    csv(pd.DataFrame(common),out,"capital_at_sampled_service_levels")


def cases(out,prediction,truth,caches):
    avail=prediction[prediction.model.isin(["ewm","ridge_lean","components_pos_returns","lgb_rank_daily","day_lightgbm"])].copy()
    labels=truth.rename(columns={"rank":"true_rank"})
    valid=avail.merge(labels[["month","item_no","true_rank"]],on=["month","item_no"],how="left",validate="many_to_one")
    forecast=valid.pivot_table(index=["month","item_no"],columns="model",values=["predicted_rank","predicted_net"])
    a=valid[valid.model.eq("ridge_lean")].set_index(["month","item_no"])
    b=valid[valid.model.eq("ewm")].set_index(["month","item_no"]).reindex(a.index)
    gain=(b.predicted_net-a.recorded_bottles).abs()-(a.predicted_net-a.recorded_bottles).abs()
    market=avail[avail.model.eq("ewm")]
    truth_decline=(a.recorded_bottles<=a.g1_lag1-np.maximum(a.g1_lag1*.2,24))&(a.g1_lag1>0)
    prediction_decline=(a.predicted_net<=a.g1_lag1-np.maximum(a.g1_lag1*.2,24))&(a.g1_lag1>0)
    choices=[]
    for label,mask,ordering,largest in (
        ("fine_grained_entrant",a.true_rank.le(10)&~a.past_top&a.predicted_rank.le(10)&b.predicted_rank.gt(10),gain,True),
        ("false_recommendation",a.predicted_rank.le(10)&~a.true_rank.le(10)&b.predicted_rank.gt(10),a.predicted_net,True),
        ("successful_decline_warning",truth_decline&prediction_decline,a.g1_lag1-a.recorded_bottles,True),
        ("largest_fine_error_improvement",a.g1_lag1.ge(150),gain,True),
        ("largest_fine_error_deterioration",a.g1_lag1.ge(150),gain,False)):
        subset=ordering[mask]
        if len(subset):
            key=subset.idxmax() if largest else subset.idxmin()
            choices.append((label,key))
    prob=pd.read_csv(out/"product_risk_bands.csv",dtype={"item_no":str}).set_index(["month","item_no"])
    validrisk=prob[prob.prob_top10.between(.25,.75)&prob.index.isin(a.index)]
    if len(validrisk):choices.append(("risk_boundary",(validrisk.prob_top10-.5).abs().idxmin()))
    sim=pd.read_csv(out/"inventory_sku_distribution.csv",dtype={"item_no":str})
    ss=sim[sim.policy.eq("chosen_regression")].set_index(["month","item_no"]).served
    es=sim[sim.policy.eq("ewm")].set_index(["month","item_no"]).served
    common=ss.index.intersection(es.index).intersection(a.index)
    stock_delta=(ss.loc[common]-es.loc[common]).abs()
    if len(stock_delta):choices.append(("largest_service_quantity_difference",stock_delta.idxmax()))
    with duckdb.connect() as c:
        day=read(c,caches,"orders_day_store");names=read(c,caches,"target_names").set_index("item_no").item_name
        fine=read(c,caches,"fine").set_index(["month","item_no"])
    day.day=pd.to_datetime(day.day)
    rows=[]
    for label,key in choices:
        month,sku=key;start=pd.Period(month,"M").start_time
        source=day[day.item_no.eq(sku)]
        yesterday=source[source.day.lt(start)]
        history=yesterday[yesterday.day.ge(start-pd.Timedelta(days=28))]
        current=source[source.month.eq(month)]
        weeks=[history.loc[history.day.between(start-pd.Timedelta(days=k+7),start-pd.Timedelta(days=k+1)),"net"].sum() for k in (21,14,7,0)]
        x=a.loc[key];base=b.loc[key];f=fine.loc[key]
        row=dict(case=label,month=month,item_no=sku,item_name=names.get(sku,""),
            history_last_month_net=x.g1_lag1,history_week_net_oldest_to_newest=";".join(map(str,weeks)),
            observed_before_cutoff_max_day=history.day.max(),positive_store_count_last_28=f.s_stores28,
            new_stores_last_14=f.s_new14,positive_largest_line_share_last_28=f.s_peak_line_share,
            last_same_spec_cost=x.price_latest,price_days_old=x.price_age,
            target_actual_net=x.recorded_bottles,target_month_positive_stores=current.loc[current.positive.gt(0),"store_no"].nunique(),
            target_largest_observed_order_line=current.largest_line.max(),target_true_rank=x.true_rank,
            ewm_rank=base.predicted_rank,ewm_bottles=base.predicted_net,ridge_lean_rank=x.predicted_rank,ridge_lean_bottles=x.predicted_net,
            forecast_month_risk_probability=prob.prob_top10.get(key,np.nan),ewm_served_bottles=es.get(key,np.nan),
            selected_model_served_bottles=ss.get(key,np.nan))
        for k in ("lgb_rank_daily","components_pos_returns","day_lightgbm"):
            row[k+"_rank"]=forecast.get(("predicted_rank",k),pd.Series(dtype=float)).get(key,np.nan)
            row[k+"_bottles"]=forecast.get(("predicted_net",k),pd.Series(dtype=float)).get(key,np.nan)
        rows.append(row)
    csv(pd.DataFrame(rows),out,"product_case_evidence")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("output","cache"):
        p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args();out=a.output
    with duckdb.connect() as c:
        pred=read(c,a.cache,"predictions")
    truth=pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    links(out)
    comparison(out,pred,truth)
    figures(out)
    cases(out,pred,truth,a.cache)
    csv(check_frozen(),out,"november_freeze_verification")


if __name__=="__main__":
    main()
