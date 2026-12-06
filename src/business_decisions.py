"""Quantile / joint risk, forecast value added, and inventory policy experiments."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import stage3 as s3
from .system_study_data import csv

BASES=("last_qty","mean3","ewm","mean6")
BUDGETS=(.70,.85,1.00,1.15,1.30)
OBJECTIVES=("bottles","equal_sku","dollars")
POLICIES=("last_qty","mean3","ewm","chosen_regression","components_pos_returns","joint_q75")
METRICS=("precision","ndcg","entrant_hits","mae")


def read(c,folder,name):
    return c.execute("SELECT * FROM read_parquet(?)",[str(folder/(name+".parquet"))]).df()


def demand_table(daily):
    return daily.assign(month=pd.to_datetime(daily.day).dt.strftime("%Y-%m")).groupby(
        ["month","item_no"])[["net","positive","returns"]].sum()


def history(demand, month, items,col,months=12):
    time=pd.Period(month,"M")
    keys=pd.MultiIndex.from_product([pd.period_range(time-months,time-1,freq="M").astype(str),items],names=["month","item_no"])
    return demand[col].reindex(keys,fill_value=0).to_numpy().reshape(months,-1)


def joint_draws(base, donor_months, residuals, rand, n=400):
    """One donor month per draw, preserving shared shocks across products."""
    identifiers=base.index
    med=base.to_numpy()
    result=np.empty((n,len(base)))
    for day in set(donor_months):
        which=np.flatnonzero(donor_months==day)
        donor=residuals[day].sort_values("expectation")
        fills=donor.standardized.reindex(identifiers)
        missing=fills.isna().to_numpy()
        if missing.any():
            # Group-proxy draw for an SKU absent in a donor; all donors still use one market month.
            scale=np.log1p(donor.expectation.to_numpy())
            place=np.searchsorted(scale,np.log1p(med[missing]))
            place=np.minimum(place,len(donor)-1)
            fills.iloc[np.flatnonzero(missing)]=donor.standardized.to_numpy()[place]
        result[which]=np.maximum(0,med+np.sqrt(med+1)*fills.to_numpy())
    return result


def risk(forecasts,qraw,demand,origins,out):
    items=sorted(demand.index.get_level_values("item_no").unique())
    residual={}
    joint=[];monthly=[]; reliability=[]
    months=pd.period_range("2023-01","2026-10",freq="M").astype(str)
    weights=np.exp2(-(11-np.arange(12))/3);weights/=weights.sum()
    rng=np.random.default_rng(42)
    for m in months:
        pos=history(demand,m,items,"positive")
        med=pd.Series(weights@pos,index=items)
        time=pd.Period(m,"M")
        prev_truth=demand["positive"].reindex(pd.MultiIndex.from_product([[m],items],names=demand.index.names),fill_value=0).to_numpy()
        pre=pos[-6:].sum(axis=0)>0
        if m in origins:
            point=forecasts[(forecasts.month==m)&forecasts.model.eq("ewm")].set_index("item_no")
            q=qraw[qraw.month.eq(m)].set_index("item_no").reindex(point.index)
            med_test=med.reindex(point.index)
            available=[k for k in residual if str(time-18)<=k<m]
            assert len(available)>=12 and max(available)<m
            samples=joint_draws(med_test,rng.choice(available,size=400),residual,rng)
            net=samples-q.return_forecast.to_numpy()[None,:]
            picks=np.argpartition(net,-10,axis=1)[:,-10:]
            probability=np.bincount(picks.ravel(),minlength=len(point))/len(net)
            truth=point.actual_pos.to_numpy()
            prev=pos[-1][pd.Index(items).get_indexer(point.index)]
            q10,q25,q50,q75,q90=np.quantile(samples,[.1,.25,.5,.75,.9],axis=0)
            # Official net ranks from full-category ranking source, tie-breaking already resolved.
            all_ranks=OFFICIAL_TRUTH.loc[OFFICIAL_TRUTH.month.eq(m)].set_index("item_no")["rank"]
            entered=all_ranks.reindex(point.index).le(10).to_numpy()
            assert np.isclose(probability.sum(),10)
            clipped=np.clip(probability,1e-6,1-1e-6)
            accuracy=dict(brier=np.mean((probability-entered)**2),
                        logloss=np.mean(-(entered*np.log(clipped)+(~entered)*np.log(1-clipped))),
                        top10_true_outside_candidates=int(10-entered.sum()),donor_months=len(available),latest_donor=max(available))
            for label,qs in (("shared_month_residual",(q10,q25,q50,q75,q90)),
                             ("lgb_marginal_quantiles",tuple(q[k].to_numpy() for k in ("q10","q25","q50","q75","q90")))):
                a,b,c,d,e=qs
                pin=[]
                for level,projection in zip((.1,.25,.5,.75,.9),qs,strict=True):
                    error=truth-projection;pin.append(np.maximum(level*error,(level-1)*error).mean())
                monthly.append(dict(month=m,method=label,coverage50=np.mean((truth>=b)&(truth<=d)),
                     coverage80=np.mean((truth>=a)&(truth<=e)),width50=np.mean(d-b),width80=np.mean(e-a),
                     pinball=np.mean(pin),**(accuracy if label=="shared_month_residual" else {})))
            r=pd.DataFrame(dict(item_no=point.index,month=m,prob_top10=probability,actual_top10=entered,
                  prob_growth=(samples-prev[None,:]>0).mean(axis=0),
                  prob_material_growth=(samples>=(prev+np.maximum(.20*prev,24))[None,:]).mean(axis=0),
                  prob_decline=(samples <= (prev-np.maximum(.20*prev,24))[None,:]).mean(axis=0),
                  q10=q10,q25=q25,q50=q50,q75=q75,q90=q90,actual_positive=truth))
            ranks=forecasts[(forecasts.month==m)&forecasts.model.isin(("ewm","ridge_lean","lgb_rank_daily","components_pos_returns"))]
            dispersion=ranks.groupby("item_no").predicted_rank.agg(lambda v:v.max()-v.min()).reindex(point.index)
            r["model_rank_spread"]=dispersion.to_numpy()
            r["risk_band"]=np.select([r.prob_top10.ge(.8),r.prob_top10.ge(.2)&~point.past_top.to_numpy(),
                   r.prob_top10.between(.1,.8),r.prob_decline.ge(.65),r.prob_material_growth.ge(.65),
                   r.model_rank_spread.ge(20)],
                  ["stable_high","potential_entrant","near_cutoff","decline_watch","growth_watch","model_disagreement"],
                  default="other")
            joint.append(r)
            bins=pd.cut(probability,[-.01,.01,.10,.25,.5,.75,1.01],include_lowest=True)
            for bucket,h in r.assign(bin=bins).groupby("bin",observed=True):
                reliability.append(dict(month=m,bucket=str(bucket),n=len(h),predicted=h.prob_top10.mean(),actual=h.actual_top10.mean()))
        residual[m]=pd.DataFrame({"expectation":med[pre],"standardized":((prev_truth-med.to_numpy())/np.sqrt(med.to_numpy()+1))[pre]})
    csv(pd.DataFrame(monthly),out,"probabilistic_forecast_comparison")
    csv(pd.DataFrame(reliability),out,"probability_calibration")
    prob=pd.concat(joint,ignore_index=True)
    csv(prob,out,"probabilistic_product_forecasts")
    csv(prob[prob.risk_band.ne("other")],out,"product_risk_bands")
    return prob


def continuous_plan(prediction, cost, budget, opening, objective):
    """Exact fractional-knapsack allocation for linear capped service value."""
    y=np.asarray(prediction,dtype=float).clip(0)
    c=np.asarray(cost,dtype=float)
    gap=np.maximum(0,y-opening)
    eligible=np.isfinite(c)&(c>0)&(gap>0)
    v=np.zeros_like(c)
    if objective=="bottles": v[eligible]=1/c[eligible]
    if objective=="dollars": v[eligible]=1
    if objective=="equal_sku": v[eligible]=1/(c[eligible]*y[eligible])
    # For tied service value per dollar, allocate the same fraction of the total gap.
    order=np.argsort(-v,kind="stable")
    quantities=np.zeros_like(y)
    if not eligible.any() or budget<=0: return quantities
    for unit in np.unique(v[eligible])[::-1]:
        ix=order[(v[order]==unit)&eligible[order]]
        dollars=np.dot(c[ix],gap[ix])
        frac=min(1,budget/dollars)
        quantities[ix]=gap[ix]*frac
        budget-=dollars*frac
        if budget<1e-8: break
    return quantities


def simulate(forecasts,prob,demand,methods,out):
    records=[];items_detail=[]
    months=sorted(forecasts.month.unique())
    prob=prob.set_index(["month","item_no"])
    for factor in BUDGETS:
        for objective in OBJECTIVES:
            for policy,model in methods.items():
                for carry in (False,True):
                    inventory=pd.Series(dtype=float)
                    for month in months:
                        if policy=="joint_q75":
                            sample=forecasts[(forecasts.month==month)&(forecasts.model=="ewm")].set_index("item_no")
                            forecast=prob.loc[month].q75.reindex(sample.index)
                        else:
                            sample=forecasts[(forecasts.month==month)&(forecasts.model==model)].set_index("item_no")
                            forecast=sample.predicted_positive
                        current_prices=sample.price_latest
                        bids=sample.index
                        actual=demand.xs(month,level="month")["positive"]
                        catalog=bids.union(inventory[inventory.gt(0)].index).union(actual.index).sort_values()
                        opening=inventory.reindex(catalog,fill_value=0).to_numpy() if carry else np.zeros(len(catalog))
                        c=current_prices.combine_first(last_prices if month!=months[0] else pd.Series(dtype=float)).reindex(catalog)
                        p=forecast.reindex(catalog,fill_value=0).to_numpy()
                        actual_now=actual.reindex(catalog,fill_value=0).to_numpy()
                        historical=history(demand,month,bids,"positive",months=3).mean(axis=0)
                        raw_budget=float(np.nansum(current_prices.to_numpy()*historical))
                        budget=raw_budget*factor
                        # Old costs may value carry, but new buys require a legal current known price.
                        purchase_cost=current_prices.reindex(catalog).to_numpy()
                        q=continuous_plan(p,purchase_cost,budget,opening,objective)
                        assert np.nansum(q*purchase_cost)<=budget+1e-6
                        served=np.minimum(opening+q,actual_now)
                        left=opening+q-served
                        assert (left>=-1e-8).all()
                        unmet=actual_now-served
                        unit=c.to_numpy()
                        flow=np.sum(actual_now)
                        active=actual_now>0
                        holding=float(np.nansum((opening+q+left)/2*unit))
                        missing=(~np.isfinite(unit))&active
                        trial="carry_over" if carry else "single_period"
                        row=dict(month=month,policy=policy,trial=trial,objective=objective,budget_ratio=factor,
                             budget=budget,spent=np.nansum(q*purchase_cost),actual_positive=flow,served=served.sum(),
                             shortages=unmet.sum(),fill_weighted=served.sum()/flow,
                             fill_equal_sku=np.mean(served[active]/actual_now[active]),
                             unmet_priced_value=np.nansum(unmet*unit),unpriced_actual_bottles=actual_now[missing].sum(),
                             average_stock_bottles=((opening+q+left)/2).sum(),average_stock_capital=holding,
                             ending_stock_capital=np.nansum(left*unit),ending_stock_bottles=left.sum(),
                             fulfilled_priced_value=np.nansum(served*unit))
                        records.append(row)
                        if carry and factor==1 and objective=="equal_sku":
                            items_detail.append(pd.DataFrame(dict(month=month,policy=policy,item_no=catalog,
                                  forecast=p,actual=actual_now,supplied=q,served=served,end=left,unit_cost=unit)))
                        last_prices=c.dropna()
                        inventory=pd.Series(left,index=catalog) if carry else pd.Series(dtype=float)
    monthly=pd.DataFrame(records)
    csv(monthly[monthly.trial.eq("single_period")],out,"budget_allocation_results")
    inv=monthly[monthly.trial.eq("carry_over")].copy()
    inv["split"]=np.where(inv.month.str.startswith("2025"),"validation","exploratory")
    csv(inv,out,"inventory_simulation_monthly")
    csv(pd.concat(items_detail,ignore_index=True),out,"inventory_sku_distribution")
    result=inv.groupby(["split","policy","objective","budget_ratio"]).agg(
        months=("month","size"),service_equal=("fill_equal_sku","mean"),served=("served","sum"),demand=("actual_positive","sum"),
        unmet=("shortages","sum"),unmet_priced_proxy=("unmet_priced_value","sum"),unpriced_demand=("unpriced_actual_bottles","sum"),
        mean_stock_capital=("average_stock_capital","mean"),mean_stock_bottles=("average_stock_bottles","mean"),
        end_capital=("ending_stock_capital","last"),value_fulfilled=("fulfilled_priced_value","sum"),spend=("spent","sum")).reset_index()
    result["service_weighted"]=result.served/result.demand
    result["period_turnover"]=result.value_fulfilled/result.mean_stock_capital
    result["turnover_days"]=result.months*30.4375/result.period_turnover
    csv(result,out,"inventory_policy_comparison")
    frontier=[]
    for split,f in result.groupby("split"):
        for r in f.itertuples(index=False):
            f_dom=f[(f.mean_stock_capital<=r.mean_stock_capital)&(f.service_weighted>=r.service_weighted)]
            dom=((f_dom.mean_stock_capital<r.mean_stock_capital)|(f_dom.service_weighted>r.service_weighted)).any()
            frontier.append(dict(r._asdict(),pareto=not bool(dom)))
    csv(pd.DataFrame(frontier),out,"service_capital_frontier")


def advanced_errors(forecasts,demand,out):
    qty=forecasts[forecasts.unit.eq("net")].copy()
    frames=[]; warnings=[]; adj=[]; fva=[]
    for month, f in qty.groupby("month"):
        ref=f[f.model.eq("ewm")].set_index("item_no")
        ids=ref.index
        q=history(demand,month,ids,"net",months=24)
        m=pd.Period(month,"M")
        last=OFFICIAL_TRUTH[OFFICIAL_TRUTH.month.eq(str(m-1))].set_index("item_no")
        category_tot=demand.groupby(level="month").net.sum()
        denominator=category_tot.loc[[str(m-i) for i in (1,2,3)]].mean()
        prev_total=category_tot.loc[str(m-1)]
        actual_total=category_tot.loc[month]
        truth=OFFICIAL_TRUTH[OFFICIAL_TRUTH.month.eq(month)].set_index("item_no")["rank"]
        top=truth[truth.le(10)].index
        before=set(last.loc[last["rank"].le(10)].index)
        entrants=set(top)-before
        actual=ref.recorded_bottles
        spread={}
        for lag in (1,12):
            err=q[lag:]-q[:-lag]
            spread[lag]=(np.abs(err).mean(axis=0),np.mean(err**2,axis=0))
        windows={
           "all":np.ones(len(ids),dtype=bool),"previous_top10":ids.isin(before),
           "previous_top20":ids.isin(last[last["rank"].le(20)].index),
           "historical_boundary":ref.th_ratio.between(.8,1.2).to_numpy(),
           "actual_top10_evaluation_only":ids.isin(top),"entrants_evaluation_only":ids.isin(entrants)}
        baselines={k:f[f.model.eq(k)].set_index("item_no").predicted_net.reindex(ids) for k in BASES}
        for model,g in f.groupby("model"):
            g=g.set_index("item_no").reindex(ids)
            score=g.predicted_net
            error=score-actual
            for cohort, mask in windows.items():
                y=actual.to_numpy()[mask];e=error.to_numpy()[mask]
                if not len(e): continue
                row=dict(month=month,model=model,cohort=cohort,n=len(e),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),
                    bias=e.mean(),wape=np.sum(np.abs(e))/np.abs(y).sum() if np.abs(y).sum()>0 else np.nan)
                for lag,(a,b) in spread.items():
                    a=a[mask]; b=b[mask]; valid=a>0
                    mas=np.abs(e[valid])/a[valid]
                    squared=e[valid]**2/b[valid]
                    weights=np.abs(q[-12:,mask]).sum(axis=0)[valid]
                    row[f"mase{lag}"]=mas.mean() if valid.any() else np.nan
                    row[f"rmsse{lag}"]=np.sqrt(squared).mean() if valid.any() else np.nan
                    row[f"weighted_rmsse{lag}"]=np.average(np.sqrt(squared),weights=weights) if weights.sum() else np.nan
                    row[f"zero_denominator{lag}"]=int((~valid).sum())
                    row[f"zero_denominator_mae{lag}"]=np.abs(e[~valid]).mean() if (~valid).any() else np.nan
                frames.append(row)
                for key,value in baselines.items():
                    base=(value-actual).abs().to_numpy()[mask]
                    fore=np.abs(e)
                    fva.append(dict(month=month,model=model,reference=key,cohort=cohort,n=len(e),
                        baseline_mae=base.mean(),forecast_mae=fore.mean(),FVA=base.mean()-fore.mean(),
                        relative=(base.mean()-fore.mean())/base.mean() if base.mean() else np.nan,
                        improved=int((fore<base).sum()),tied=int((fore==base).sum()),worse=int((fore>base).sum())))
            lastq=ref.g1_lag1.to_numpy()
            yt=actual.to_numpy(); pred=score.to_numpy()
            now_rank=last["rank"].reindex(ids)
            actual_threshold=last.loc[last["rank"].eq(10),"qty"].iloc[0]
            for pct in (.1,.2,.3):
                base=np.maximum(lastq*pct,24)
                nonzero=lastq>0
                truth_diff=yt-lastq;pred_diff=pred-lastq
                row=dict(month=month,model=model,percent=pct,absolute_min_bottles=24,
                         direction=np.mean(np.sign(truth_diff[nonzero])==np.sign(pred_diff[nonzero])),
                         market_share_direction=np.mean(np.sign(yt/actual_total-lastq/prev_total)==np.sign(pred/denominator-lastq/prev_total)),
                         threshold_hits=np.sum((yt>=actual_threshold)&(pred>=actual_threshold)),
                         threshold_precision=np.mean(yt[pred>=actual_threshold]>=actual_threshold) if (pred>=actual_threshold).any() else np.nan,
                         threshold_recall=np.mean(pred[yt>=actual_threshold]>=actual_threshold) if (yt>=actual_threshold).any() else np.nan)
                for k,sign in (("grow",1),("decline",-1)):
                    a=(sign*truth_diff>=base)&nonzero; b=(sign*pred_diff>=base)&nonzero
                    row[f"{k}_precision"]=(a&b).sum()/b.sum() if b.any() else np.nan
                    row[f"{k}_recall"]=(a&b).sum()/a.sum() if a.any() else np.nan
                row["recovery_observed"]=int(((lastq==0)&(yt>0)).sum())
                row["recovery_detected"]=int(((lastq==0)&(yt>0)&(pred>=24)).sum())
                warnings.append(row)
        for model,g in forecasts[forecasts.month.eq(month)].groupby("model"):
            selected=set(g.loc[g.predicted_rank.le(10),"item_no"])
            for family in ("last_rank","mean3","ewm"):
                known=before if family=="last_rank" else set(f.loc[f.model.eq(family)&f.predicted_rank.le(10),"item_no"])
                added=selected-known; removed=known-selected
                delta=len(added&set(top))-len(removed&set(top))
                def ndcg(candidate):
                    vals=truth.reindex(candidate).fillna(11).clip(upper=11).to_numpy()
                    return (11-vals)@s3.DISCOUNT/s3.IDCG
                model_order=g.sort_values("predicted_rank").item_no.head(10).tolist()
                ranked=last.sort_values("rank").index[:10].tolist() if family=="last_rank" else f.loc[f.model.eq(family)].sort_values("predicted_rank").item_no.head(10).tolist()
                adj.append(dict(month=month,model=model,baseline=family,added=len(added),removed=len(removed),
                          correct_add=len(added&set(top)),wrong_add=len(added-set(top)),
                          correct_remove=len(removed-set(top)),wrong_remove=len(removed&set(top)),
                          net_hits=delta,ndcg_delta=ndcg(model_order)-ndcg(ranked),
                          added_sku=";".join(sorted(added)),removed_sku=";".join(sorted(removed))))
    for output,data in (("standardized_forecast_errors",frames),("forecast_value_added",fva),
                        ("trend_warning_metrics",warnings),("ranking_adjustment_value",adj)):
        csv(pd.DataFrame(data),out,output)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("cache","output"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args()
    global OFFICIAL_TRUTH
    OFFICIAL_TRUTH=pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    with duckdb.connect() as c:
        forecasts=read(c,a.cache,"predictions");q=read(c,a.cache,"quantiles");daily=read(c,a.cache,"target_daily")
    demand=demand_table(daily)
    bouts=pd.read_csv(a.output/"monthly_experiment_metrics.csv")
    matched=bouts.model.str.fullmatch(r"(ridge|lgb_reg|cat_reg)_(D|daily|weekly|stores|full|lean)")
    eligible=bouts[bouts.split.eq("validation") & (matched | bouts.model.isin(["direct_group_features","week_lightgbm"]))]
    selected=eligible.groupby("model").ndcg.mean().idxmax()
    csv(pd.DataFrame([dict(selection="2025 eligible net forecast for commercial comparison",model=selected,
                          criterion="mean validation NDCG; fixed after 2025"),dict(selection="primary comparator",model="ewm",
                          criterion="previous project validation baseline")]),a.output,"model_selection_evidence")
    print("calculating business metrics",flush=True)
    advanced_errors(forecasts,demand,a.output)
    print("sampling coherent risks",flush=True)
    risk_panel=risk(forecasts,q,demand,sorted(forecasts.month.unique()),a.output)
    print("running stock / budget scenarios",flush=True)
    methods=dict(last_qty="last_qty",mean3="mean3",ewm="ewm",chosen_regression=selected,
                 components_pos_returns="components_pos_returns",joint_q75="joint_q75")
    simulate(forecasts,risk_panel,demand,methods,a.output)
    monthly=pd.read_csv(a.output/"inventory_simulation_monthly.csv")
    rel=monthly[(monthly.objective=="equal_sku")&(monthly.budget_ratio==1)].copy()
    mapping={v:k for k,v in methods.items()}
    joined=bouts[bouts.model.isin(mapping)].assign(policy=lambda f:f.model.map(mapping)).merge(rel,on=["month","policy"])
    csv(pd.DataFrame([dict(key=k,spearman=spearmanr(joined[k],joined[v]).statistic,compared=v,rows=len(joined))
        for k in ("precision","ndcg","mae") for v in ("fill_equal_sku","fill_weighted","average_stock_capital")]),
        a.output,"commercial_metric_relationships")


if __name__=="__main__":
    main()
