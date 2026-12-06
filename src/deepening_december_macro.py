"""Check two December macro cutoffs without using December observations."""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from .deepening_macro import PRIORITY,changes
from .system_study_data import csv
from .system_study_macro import download,fx_calendar,daily_months,monthly_values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--as-of",type=date.fromisoformat,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.cache.mkdir(exist_ok=True,parents=True)
    origin=pd.Period("2026-12","M")
    rows=[]
    for mode,vintage in (("month_start",date(2026,11,30)),("after_november_release",a.as_of)):
        for series in PRIORITY:
            try:
                frame,proof=download(series,vintage,a.cache,through="2026-11-30")
                values=daily_months(frame,fx_calendar(origin-1)).value if series=="DEXMXUS" else monthly_values(frame)
                metrics,observed,prior=changes(values,origin)
                rows.append(dict(mode=mode,observed=str(observed),previous=str(prior),**proof,**metrics,status="ok"))
            except Exception as ex:
                rows.append(dict(mode=mode,vintage=str(vintage),series=series,status="unavailable",
                                 reason=f"{type(ex).__name__}: {ex}"))
    csv(pd.DataFrame(rows),a.output,"december_macro_readiness")


if __name__=="__main__":
    main()
