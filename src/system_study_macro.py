"""Acquire ALFRED releases and enforce the full coverage gate."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import duckdb
import pandas as pd

from .stage3 import digest
from .system_study_data import csv

SERIES={
    "IAUR":"Iowa unemployment rate","UNRATE":"US unemployment rate",
    "IANA":"Iowa total nonfarm employment","IALEIH":"Iowa leisure and hospitality employment",
    "DSPIC96":"US real disposable personal income","UMCSENT":"University of Michigan consumer sentiment",
    "CUUR0000SEFW":"US alcoholic beverages CPI","CPIAUCSL":"US overall CPI",
    "MRTSSM4453USN":"Beer, wine and liquor store retail sales","DEXMXUS":"USD/MXN daily exchange rate",
}
PREFERRED=("IAUR","UNRATE","IALEIH","IANA","DSPIC96","UMCSENT")
START=pd.Period("2021-01","M")
END=pd.Period("2026-10","M")


def download(series,vintage,raw):
    params=dict(id=series,cosd="2020-01-01",coed="2026-10-31",vintage_date=str(vintage))
    url="https://alfred.stlouisfed.org/graph/alfredgraph.csv?"+urlencode(params)
    f=raw/f"{series}_{vintage}.csv"
    if not f.exists():
        subprocess.run(["curl","-fsSL","--retry","1","--max-time","30","-o",str(f),url],
                       check=True,capture_output=True)
    data=pd.read_csv(f)
    expected=f"{series}_{str(vintage).replace('-','')}"
    if list(data.columns)!=["observation_date",expected]:
        raise ValueError("ALFRED response is not the requested series/vintage")
    result=data.assign(value=pd.to_numeric(data[expected],errors="coerce"),
                      observation=pd.to_datetime(data.observation_date))
    fact=dict(series=series,vintage=str(vintage),url=url,sha256=digest(f),bytes=f.stat().st_size,
              filesystem_download_mtime_utc=pd.Timestamp(f.stat().st_mtime,unit="s",tz="UTC").isoformat())
    return result,fact


def attempt(job):
    series,vintage,raw=job
    try:
        data,fact=download(series,vintage,raw)
        return series,vintage,data,fact
    except Exception as ex:
        return series,vintage,None,dict(series=series,vintage=str(vintage),error=str(ex))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=True)
    raw=out/"alfred_raw";raw.mkdir(exist_ok=True)
    targets=pd.period_range("2022-07","2026-10",freq="M")
    cutoffs=[(m.start_time-pd.Timedelta(days=1)).date() for m in targets]
    latest=pd.Timestamp.now(tz="America/Chicago").date()
    if latest<=cutoffs[-1]: raise RuntimeError("Host clock precedes required vintages")
    with ThreadPoolExecutor(max_workers=4) as pool:
        all_latest=list(pool.map(attempt,[(s,latest,raw) for s in SERIES]))
    priority={s:i for i,s in enumerate(PREFERRED)}
    all_latest.sort(key=lambda row:priority.get(row[0],len(priority)))
    evidence=[];inventory=[];chosen=None
    for series,vintage,result,fact in all_latest:
        evidence.append(fact)
        why="Exploratory inventory; not shortlisted for historical vintage certification"
        complete=0
        daily=series=="DEXMXUS"
        if result is not None and not daily:
            coverage=result.assign(month=result.observation.dt.to_period("M")).set_index("month").value
            complete=int(coverage.reindex(pd.period_range(START,END)).notna().sum())
        n=0;series_rows=[]
        if result is None: why="Export failed or returned unexpected vintage schema"
        elif daily: why="Daily series; business-day publication and vintage completeness not certified"
        elif complete!=70: why="Latest published vintage not complete over all 70 required months"
        elif series in PREFERRED and chosen is None:
            with ThreadPoolExecutor(max_workers=4) as pool:
                versions=list(pool.map(attempt,[(series,d,raw) for d in cutoffs]))
            for month,(_,date,frame,entry) in zip(targets,versions,strict=True):
                evidence.append(entry)
                if frame is None: continue
                valid=frame[(frame.observation.dt.to_period("M")<month)&frame.value.notna()]
                if valid.empty: continue
                v=valid.iloc[-1]
                obs=v.observation.to_period("M")
                series_rows.append(dict(month=str(month),g5_level=v.value,macro_vintage=str(date),
                                        observation_month=str(obs),lag_months=month.ordinal-obs.ordinal,series=series))
            n=len(series_rows)
            why="Pass; value was retrievable in cutoff-date vintage" if n==52 else "At least one cutoff vintage unusable"
            if n==52: chosen=pd.DataFrame(series_rows)
        inventory.append(dict(series=series,meaning=SERIES[series],required_months=70,
                              observed_months=complete if not daily else None,cutoff_months=52,
                              verified_cutoffs=n,accepted=n==52,reason=why,
                              source=f"https://alfred.stlouisfed.org/series?seid={series}"))
    csv(pd.DataFrame(inventory),out,"macro_data_inventory")
    csv(pd.DataFrame(evidence),out,"macro_download_hashes")
    if chosen is not None:
        csv(chosen,out,"macro_point_in_time")
        with duckdb.connect() as c:
            c.register("pit",chosen[["month","g5_level","macro_vintage","observation_month","lag_months","series"]])
            c.execute("COPY pit TO ? (FORMAT parquet)",[str(out/"macro_point_in_time.parquet")])


if __name__=="__main__":
    main()
