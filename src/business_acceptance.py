"""Reconcile measured outputs with original candidates and hard cutoffs."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .business_decisions import read,continuous_plan
from .business_data import ratio
from .deepening_december import check_frozen
from .system_study_data import csv


def main():
    ap=argparse.ArgumentParser()
    for n in ("cache","output","panel"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args()
    rows=[]
    def check(name,value,detail):
        rows.append(dict(check=name,passed=bool(value),evidence=detail))
    with duckdb.connect() as c:
        p=c.execute("SELECT month,item_no,recorded_bottles FROM read_parquet(?)",[str(a.panel)]).df()
        f,g,r,raw,w,m=(read(c,a.cache,k) for k in ("fine","groups","predictions","target_daily","target_weekly","market_daily"))
    check("model rows and keys exactly match prior candidate pool",
          p[["month","item_no"]].sort_values(["month","item_no"]).reset_index(drop=True).equals(
          f[["month","item_no"]].sort_values(["month","item_no"]).reset_index(drop=True)),len(p))
    day_columns=["net","positive","returns","dollars","lines"]
    check("SKU-day reconciles to SKU-week for all flow columns",
          np.allclose(raw[day_columns].sum(),w[day_columns].sum(),rtol=0,atol=.01),len(raw))
    check("SKU-day transaction lines and dollars reconcile to statewide source category",
          raw.lines.sum()==m.category_rows.sum() and np.isclose(raw.dollars.sum(),m.cat_dollars.sum(),rtol=0,atol=.01),
          raw.lines.sum())
    mt=raw.assign(month=pd.to_datetime(raw.day).dt.strftime("%Y-%m")).groupby(["month","item_no"]).net.sum()
    lookup=p.set_index(["month","item_no"])
    check("SKU-month signed labels reconcile exactly",mt.reindex(lookup.index,fill_value=0).eq(lookup.recorded_bottles).all(),len(lookup))
    check("reserved November and December never read as forecast observations",pd.to_datetime(raw.day).max()<pd.Timestamp("2026-11-01"),
          str(raw.day.max()))
    check("duplicate candidate-month predictions",not r.duplicated(["model","item_no","month"]).any(),len(r))
    check("all 53 methods have complete monthly candidate keys",r.groupby(["model","month"]).size().groupby(level="month").nunique().eq(1).all(),
          str(r.groupby("month").model.nunique().value_counts().to_dict()))
    check("finite fine-grained inputs",np.isfinite(f.drop(columns=["month","item_no"])).all().all(),len(f))
    groups=g.groupby(["scheme","month","item_no"]).net.sum()
    for scheme in groups.index.get_level_values("scheme").unique():
        line=groups.xs(scheme)
        check(f"candidate target SKU group totals equal state SKU, {scheme}",line.reindex(lookup.index,fill_value=0).eq(lookup.recorded_bottles).all(),len(line))
    prob=pd.read_csv(a.output/"probabilistic_forecast_comparison.csv").query("method=='shared_month_residual'")
    check("complete same-month residual draw precedes forecast",prob.latest_donor.lt(prob.month).all(),len(prob))
    budget=pd.read_csv(a.output/"inventory_simulation_monthly.csv")
    check("all simulated purchase spends at or below common budget",budget.spent.le(budget.budget+1e-5).all(),len(budget))
    proof=check_frozen()
    check("all original November frozen inputs and outputs equal their hashes",proof.passed.all(),len(proof))
    csv(pd.DataFrame(rows),a.output,"leakage_test_results")
    assert all(z["passed"] for z in rows)
    totals=g.groupby(["scheme","month","item_no"]).s_positive_lag.transform("sum")
    g["prior_positive_share"],g["prior_share_defined"]=ratio(g.s_positive_lag,totals)
    g["prior_growth_direction"]=np.sign(g.growth)
    retain=["scheme","month","item_no","group","lag1","growth","prior_positive_share","prior_share_defined","prior_growth_direction"]
    sample=g[(g.month>="2025-01")&g.item_no.isin(pd.read_csv(a.output/"product_case_evidence.csv",dtype={"item_no":str}).item_no)]
    csv(sample[retain],a.output,"store_group_purchase_patterns")
    previous=pd.read_csv("outputs/ranking_refinement/final_candidate_comparison.csv")
    named=["qty_ewm","ewm_rank","ridge_natural_counts","rank_stores_expanding","lgb_rank_no_undefined"]
    csv(previous[previous.model.isin(named)&previous.split.ne("official_november")],a.output,"prior_candidate_reference")
    day=m.copy()
    day["weekday"]=pd.to_datetime(day.day).dt.day_name()
    day["state_no_orders"]=day.state_rows.eq(0)
    counts=day.groupby("weekday").agg(covered_dates=("day","size"),no_state_order_dates=("state_no_orders","sum"),
                                      statewide_rows=("state_rows","sum"),category_rows=("category_rows","sum"))
    csv(counts.reset_index(),a.output,"daily_calendar_diagnostics")
    csv(day,a.output,"daily_market_totals")
    select=r[r.model.isin(("ewm","ridge_daily","day_lightgbm","day_catboost","week_lightgbm","day_tsb"))].copy()
    select=select.merge(f[["month","item_no","d_active28","s_peak_line_share"]],on=["month","item_no"],validate="many_to_one")
    select["abs_error"]=(select.predicted_net-select.recorded_bottles).abs()
    select["period"]=select.month.str[:4]
    cohorts={
        "previous_top10":select.past_top, "near_prior_threshold":select.th_ratio.between(.8,1.2),
        "intermittent_prior_28_days":select.d_active28.le(4),
        "largest_line_share_at_least_25_percent":select.s_peak_line_share.ge(.25)}
    results=[]
    for label,mask in cohorts.items():
        q=select[mask].groupby(["period","model"]).agg(rows=("item_no","size"),mae=("abs_error","mean")).reset_index()
        results.append(q.assign(prior_history_group=label))
    csv(pd.concat(results,ignore_index=True),a.output,"temporal_product_segments")


if __name__=="__main__":
    main()
