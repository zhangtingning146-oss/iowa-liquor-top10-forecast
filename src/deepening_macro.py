"""Transform each macro history using its own archived forecast vintage."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .system_study_data import csv
from .system_study_macro import download, fx_calendar, daily_months, monthly_values

PRIORITY=("CUUR0000SEFW","IAUR","IANA","MRTSSM4453USN","DEXMXUS","DSPIC96","CPIAUCSL","UMCSENT")
FEATURES={"level":"Most recent published observation", "lag":"Calendar months since selected observation",
          "step":"Log change between latest two real observations, divided by their actual month gap",
          "interval":"Calendar month gap between two real observations",
          "m3":"Exact three-calendar-month log change",
          "yoy":"Exact year-over-year log change",
          "accel":"Latest per-month step less exact three-month change divided by three"}
CORE=("CUUR0000SEFW","IAUR","MRTSSM4453USN")


def changes(snapshot, month):
    assert snapshot.index.is_unique and snapshot.index.is_monotonic_increasing
    v=snapshot[snapshot.index<month].where(lambda x:x>0).dropna()
    obs, prev=v.index[-1], v.index[-2]
    gap=obs.ordinal-prev.ordinal
    last=float(v.loc[obs])
    def exact(n):
        return 100*np.log(last/v.loc[obs-n]) if obs-n in v.index else np.nan
    step=100*np.log(last/v.loc[prev])/gap
    three=exact(3)
    return dict(level=last,lag=month.ordinal-obs.ordinal,step=step,interval=gap,m3=three,yoy=exact(12),
                accel=step-three/3),obs,prev


def common_proxies(snapshots, month):
    a=snapshots["CUUR0000SEFW"]
    b=snapshots["CPIAUCSL"]
    c=snapshots["MRTSSM4453USN"]
    paired=pd.concat([a,b,c],axis=1,keys=["alcohol","all","retail"])
    paired=paired[paired.index<month].where(lambda x:x>0)
    relative=np.log(paired.alcohol.dropna()).subtract(np.log(paired["all"].dropna())).dropna()
    real=(100*paired.retail/paired.alcohol).dropna()
    out={"real_retail_level":float(real.iloc[-1])}
    for name, series in (("relative_cpi",relative),("real_retail",np.log(real))):
        t=series.index[-1]
        out[f"{name}_obs"]=str(t)
        for lag in (1,3,12):
            out[f"{name}_{lag}"]=100*(series.loc[t]-series.get(t-lag,np.nan))
    return out


def build(raw, audited, out):
    evidence=pd.read_csv(audited/"macro_point_in_time.csv")
    evidence=evidence[evidence.series.isin(PRIORITY)]
    cells=[];proxies=[];expected=fx_calendar()
    for origin, records in evidence.groupby("month"):
        month=pd.Period(origin,"M"); histories={}
        for r in records.itertuples(index=False):
            assert r.legally_available and r.release_date<=r.macro_vintage
            frame,fact=download(r.series,r.macro_vintage,raw)
            snapshot=(daily_months(frame,expected).value if r.series=="DEXMXUS" else monthly_values(frame)).dropna().sort_index()
            values,obs,prev=changes(snapshot,month)
            assert str(obs)==r.observation_month and np.isclose(values["level"],r.value)
            cells.append(dict(month=origin,series=r.series,observed=str(obs),prior_observed=str(prev),
                              vintage=r.macro_vintage,release_date=r.release_date,vintage_sha256=fact["sha256"],**values))
            histories[r.series]=snapshot
        proxies.append(dict(month=origin,**common_proxies(histories,month)))
    details=pd.DataFrame(cells)
    merged=details.pivot(index="month",columns="series",values=list(FEATURES))
    merged.columns=[f"macro_{s}_{f}" for f,s in merged.columns]
    merged=merged.reset_index()
    related=pd.DataFrame(proxies)
    merged=merged.merge(related.drop(columns=[c for c in related if c.endswith("_obs")]),on="month",validate="1:1")
    assert len(merged)==52
    cols=[c for c in merged if c!="month"]
    quality=pd.DataFrame([dict(feature=c,complete=int(np.isfinite(merged[c]).sum()),origins=len(merged),
            distinct_values=int(merged[c].nunique()),eligible=bool(np.isfinite(merged[c]).all()),
            missing_origins=";".join(merged.loc[~np.isfinite(merged[c]),"month"])) for c in cols])
    csv(details,out,"macro_trend_by_vintage")
    information=details.groupby("series").agg(distinct_selected_months=("observed","nunique"),
        historical_cutoffs=("month","nunique"),mean_month_lag=("lag","mean"),largest_gap=("interval","max"))
    csv(information.reset_index(),out,"macro_temporal_information")
    csv(related,out,"macro_trend_proxy_inputs")
    csv(merged,out,"macro_trend_features")
    csv(quality,out,"macro_trend_quality")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cache","audited","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    build(a.cache,a.audited,a.output)


if __name__=="__main__":
    main()
