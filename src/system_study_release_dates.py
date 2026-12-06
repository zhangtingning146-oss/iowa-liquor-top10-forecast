"""Find and verify first archive visibility for each selected observation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import date, timedelta

import pandas as pd

from .system_study_macro import download
from .system_study_data import csv


def first_visible(row, raw):
    month=pd.Period(row.observation_month,freq="M")
    low=month.start_time.date()-timedelta(days=1)
    high=date.fromisoformat(row.macro_vintage)
    evidence={}
    def exists(day):
        if day not in evidence:
            frame,fact=download(row.series,day,raw)
            observed=frame.loc[frame.observation.dt.to_period("M").eq(month),"value"].notna().any()
            evidence[day]=dict(fact,observation_month=str(month),visible=bool(observed))
        return evidence[day]["visible"]
    try:
        if exists(low) or not exists(high):
            raise ValueError("Archive visibility bounds invalid")
        while (high-low).days>1:
            mid=low+(high-low)//2
            if exists(mid):
                high=mid
            else:
                low=mid
        assert exists(high) and not exists(high-timedelta(days=1))
        result=dict(series=row.series,observation_month=str(month),first_archive_visible=str(high),
                    previous_archive_date=str(low),verified=True,error="")
    except Exception as ex:
        result=dict(series=row.series,observation_month=str(month),first_archive_visible="",
                    previous_archive_date="",verified=False,error=str(ex))
    return result,list(evidence.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--macro",type=Path,required=True)
    args=parser.parse_args()
    pit=pd.read_csv(args.macro/"macro_point_in_time.csv")
    rows=pit.sort_values("macro_vintage").drop_duplicates(["series","observation_month"]).itertuples(index=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(lambda r:first_visible(r,args.macro/"alfred_raw"),rows))
    dates=pd.DataFrame([r for r,_ in records])
    csv(dates,args.macro,"macro_archive_first_visibility")
    csv(pd.DataFrame([k for _,facts in records for k in facts]),args.macro,"macro_archive_date_probes")
    print(dates.verified.value_counts().to_dict())


if __name__=="__main__":
    main()
