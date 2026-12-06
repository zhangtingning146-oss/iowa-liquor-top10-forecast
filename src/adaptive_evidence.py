"""Forecast value by cohort, retrospective evidence, and frozen-file verification."""
import hashlib
import json

import numpy as np
import pandas as pd

from .adaptive_probability import read_parquet
from .adaptive_inventory import Archive, BUS, CACHE, ROOT

BASE = ("ewm","mean3")


def historic_scale(archive, month):
    prior=(pd.Period(month)-24)
    index=pd.period_range(prior,pd.Period(month)-1,freq="M").astype(str)
    d=read_parquet(BUS/"target_daily.parquet",columns=["day","item_no","net"])
    d["month"]=pd.to_datetime(d.day).dt.strftime("%Y-%m")
    wide=d[d.month.isin(index)].groupby(["month","item_no"]).net.sum().unstack().reindex(index)
    assert not wide.index.isna().any()
    delta=np.diff(wide.reindex(columns=archive.ids).fillna(0).to_numpy(),axis=0)
    return pd.DataFrame({"mase_scale":np.abs(delta).mean(axis=0),"rmsse_scale":(delta**2).mean(axis=0)},index=archive.ids)


def error_study(src, p, truth):
    rows=[]
    for month in src.months:
        profile=src.profile.loc[month]
        data=p[p.month.eq(month)].pivot(index="item_no",columns="model",values="predicted_net")
        act=p[p.month.eq(month)&p.model.eq("ewm")].set_index("item_no").loc[data.index]
        f=profile.reindex(data.index)
        denom=historic_scale(src,month).loc[data.index]
        last=f.last_rank
        actual=truth.loc[month].reindex(data.index)["rank"]
        y=act.actual_net.to_numpy()
        prev=act.prior_net.to_numpy()
        delta=y-prev
        masks={"all":last.notna(),"last5":last.between(1,5),"last10":last.between(1,10),
            "last20":last.between(1,20),"last8_15":last.between(8,15),"last11_30":last.between(11,30),
            "recent_top":f.recent_top10.eq(1),"never_recent_top":f.recent_top10.eq(0),
            "stable":f.active_month_share.ge(.75)&f.cv_positive_sizes.le(.7),"intermittent":f.intermittent.eq(1),
            "recovery":f.prior_recovery.eq(True),"new":f.age_months.le(2),
            "actual_top":actual.le(10),"entering":actual.le(10)&~last.between(1,10),
            "exiting":~actual.le(10)&last.between(1,10),
            "sudden":(abs(delta)>=24)&(abs(delta)>=.2*np.abs(prev))}
        masks.update({"type_"+name:f.regime.eq(name) for name in f.regime.unique()})
        for model, forecast in data.items():
            error=forecast.to_numpy()-y
            ab=np.abs(error)
            for name,mask in masks.items():
                if not mask.any():
                    continue
                used=np.asarray(mask)
                ms=denom.mase_scale.to_numpy()[used];rs=denom.rmsse_scale.to_numpy()[used]
                a=ab[used];e=error[used]
                result=dict(month=month,model=model,cohort=name,n=used.sum(),mae=a.mean(),rmse=np.sqrt(np.mean(a*a)),
                    wape=a.sum()/abs(y[used]).sum() if abs(y[used]).sum()>0 else np.nan,
                    mase=np.mean(a[ms>0]/ms[ms>0]) if (ms>0).any() else np.nan,
                    rmsse=np.sqrt(np.mean(a[rs>0]**2/rs[rs>0])) if (rs>0).any() else np.nan,
                    mase_zero=(ms==0).sum(),rmsse_zero=(rs==0).sum(),
                    sku_equal_scaled=np.mean(a/f.historical_scale.to_numpy()[used]),
                    bias=e.mean(),direction=np.mean(np.sign(delta[used])==np.sign(forecast.to_numpy()[used]-prev[used])))
                for b in BASE:
                    base=abs(data[b].to_numpy()[used]-y[used])
                    result["fva_"+b]=1-a.sum()/base.sum() if base.sum() else np.nan
                    result["gain_bottles_"+b]=np.mean(base-a)
                    result["improved_fraction_"+b]=np.mean(a<base)
                rows.append(result)
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/"priority_product_forecast_errors.csv",index=False)
    frame["period"]=frame.month.str[:4]
    avg=frame.groupby(["period","model","cohort"],as_index=False).agg(months=("month","size"),
         samples=("n","sum"),mae=("mae","mean"),mase=("mase","mean"),rmsse=("rmsse","mean"),zero_scale=("mase_zero","sum"),
         sku_equal_scaled=("sku_equal_scaled","mean"),fva_ewm=("fva_ewm","mean"),fva_mean3=("fva_mean3","mean"),
         worst_month_mae=("mae","max"),improved_fraction_ewm=("improved_fraction_ewm","mean"))
    avg.to_csv(ROOT/"priority_product_summary.csv",index=False)


def cases(src,p,truth):
    allq=read_parquet(CACHE/"probabilities.parquet").query("mode=='nearest' and model=='lgb_reg_daily'")
    r=p[p.model.eq("ridge_lean")].merge(allq.drop(columns="model"),on=["month","item_no"])
    profile=src.profile.reset_index()
    r=r.merge(profile[["month","item_no","item_name","last_rank","prior_net","regime","median_event_gap","new_stores14",
                       "stopped_stores14","late_growth","event_actual","event_prob_renewal","event_actual_bottles"]],
                       on=["month","item_no"],suffixes=("","_profile"))
    rank=truth.reset_index()
    r=r.merge(rank[["month","item_no","rank"]].rename(columns={"rank":"actual_rank"}),on=["month","item_no"],how="left")
    for other in ("ewm","cycle","shrunken_recent_best","lgb_reg_daily"):
        frame=p[p.model.eq(other)][["month","item_no","predicted_net","predicted_rank"]]
        r=r.merge(frame,on=["month","item_no"],suffixes=("",f"_{other}"),validate="1:1")
    r["change_prediction"]=r.predicted_net-r.prior_net
    r["interval_width"]=r.q90-r.q10
    r["commercial_rule"]=np.select([r.regime.eq("cyclical"),r.last_rank.between(8,20),
          r.interval_width.gt(np.maximum(120,1.5*r.q50)),r.change_prediction.gt(np.maximum(24,.25*r.prior_net.abs())),
          r.change_prediction.lt(-np.maximum(24,.25*r.prior_net.abs())),r.regime.eq("stable_priority")],
          ["周期性集中采购","临界入榜","高预测不确定性","潜在增长","潜在衰退","稳定畅销"],default="常规")
    r["manual_review"]=r.commercial_rule.isin(("临界入榜","周期性集中采购","高预测不确定性"))
    stocks=pd.read_csv(ROOT/"inventory_selected_sku_paths.csv",dtype={"item_no":str})
    s=stocks[stocks.policy.eq("ewm:q75")][["month","item_no","purchase","target","opening"]]
    example=r[r.month.eq("2026-10")].merge(s,on=["month","item_no"],how="left")
    example=example.rename(columns={"q10":"lgb_positive_q10","q50":"lgb_positive_q50","q90":"lgb_positive_q90","top10_prob":"lgb_top10_prob"})
    example.sort_values("predicted_rank")[["month","item_no","item_name","predicted_net","predicted_positive","predicted_rank",
        "change_prediction","lgb_positive_q10","lgb_positive_q50","lgb_positive_q90","lgb_top10_prob","new_stores14","stopped_stores14","late_growth",
        "median_event_gap","regime","commercial_rule","manual_review","purchase","target","opening"]].to_csv(
        ROOT/"commercial_forecast_list_example.csv",index=False)
    focus=r[(r.last_rank.between(1,30)|r.actual_rank.le(20))&r.month.ge("2025-01")].copy()
    errors={k:(focus["predicted_net"+suffix]-focus.actual_net).abs() for k,suffix in
            (("ridge",""),("ewm","_ewm"),("adapt","_shrunken_recent_best"))}
    selected=[]
    for label, values in [
        ("adaptive_gain",errors["ewm"]-errors["adapt"]),
        ("simple_gain",errors["ridge"]-errors["ewm"]),
        ("growth_entry",np.where(focus.actual_rank.le(10)&~focus.last_rank.between(1,10),errors["ewm"]-errors["ridge"],np.nan)),
        ("high_uncertainty",focus.interval_width),
        ("market_forecast_miss",errors["ridge"])]:
        idx=pd.Series(values,index=focus.index).nlargest(2).index
        selected.append(focus.loc[idx].assign(case_type=label))
    cyc=r[r.regime.eq("cyclical") & r.event_prob_renewal.notna()].copy()
    if len(cyc):
        cyc["cycle_gain"]=(cyc.predicted_net_ewm-cyc.actual_net).abs()-(cyc.predicted_net_cycle-cyc.actual_net).abs()
        selected.append(cyc.nlargest(2,"cycle_gain").assign(case_type="cycle_gain"))
        selected.append(cyc.nsmallest(2,"cycle_gain").assign(case_type="cycle_error"))
    brands=r[r.item_name.str.contains("KIRKLAND|MEMBER",case=False,na=False)].copy()
    selected.append(brands.sort_values("actual_positive",ascending=False).groupby("item_no").head(2).assign(case_type="club_brand"))
    ss=stocks.pivot(index=["month","item_no"],columns="policy",values=["served","closing_book_value"]).fillna(0)
    ss["allocation_gain"]=ss[("served","ewm:q75")]-ss[("served","ewm:point")]
    ss["allocated_book"]=ss[("closing_book_value","ewm:q75")]
    ref=ss[["allocation_gain","allocated_book"]].copy()
    ref.columns=ref.columns.get_level_values(0)
    for label in ("allocation_gain","allocated_book"):
        chosen=ref.nlargest(3,label).reset_index()
        selected.append(r.merge(chosen,on=["month","item_no"]).assign(case_type=label))
    case=pd.concat(selected,ignore_index=True)
    store=read_parquet(BUS/"orders_day_store.parquet")
    store["day"]=pd.to_datetime(store.day)
    orders=[]
    for x in case.itertuples():
        day=pd.Period(x.month).start_time
        h=store[store.item_no.eq(x.item_no)&store.day.ge(day-pd.Timedelta(days=90))&store.day.lt(day+pd.offsets.MonthBegin(1))&store.positive.gt(0)]
        now=h[h.day.ge(day)].nlargest(3,"positive")
        past=h[h.day.lt(day)]
        fmt=lambda a:";".join(f"{x.day:%Y-%m-%d}/store {x.store_no}/{x.positive:g} bottles (largest line {x.largest_line:g})" for x in a.itertuples())
        orders.append(dict(prior_distinct_stores=past.store_no.nunique(),actual_distinct_stores=h[h.day.ge(day)].store_no.nunique(),
              prior_top_store_days=fmt(past.nlargest(3,"positive")),actual_top_store_days=fmt(now)))
    case.join(pd.DataFrame(orders)).to_csv(ROOT/"product_case_evidence.csv",index=False)


def november():
    manifest=ROOT.parent/"stage3/official_2026_11/manifest.json"
    m=json.loads(manifest.read_text(encoding="utf-8"))
    paths={**m["data_sha256"],m["model_file"]:m["model_sha256"]}
    paths.update({str(manifest.parent/p):v for p,v in m["file_sha256"].items()})
    output=[]
    for path, expected in paths.items():
        with open(path,"rb") as file:
            digest=hashlib.file_digest(file,"sha256").hexdigest()
        output.append(dict(path=path,expected=expected,actual=digest,passed=expected==digest))
    pd.DataFrame(output).to_csv(ROOT/"november_freeze_verification.csv",index=False)
    assert all(r["passed"] for r in output)


def run():
    src=Archive()
    p=read_parquet(CACHE/"points.parquet").query("month>='2025-01'")
    truth=pd.read_csv(ROOT.parent/"forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    truth=truth[truth.month.lt("2026-11")].set_index(["month","item_no"])
    error_study(src,p,truth)
    cases(src,p,truth)
    november()


if __name__=="__main__":
    run()
