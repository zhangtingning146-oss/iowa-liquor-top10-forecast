"""Build a one-row-per-series digest of all macro contrast effects."""
import argparse
from pathlib import Path

import pandas as pd

from .system_study_data import csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    inv=pd.read_csv(args.output/"macro_data_inventory.csv")
    paired=pd.read_csv(args.output/"macro_paired_contrasts.csv")
    rows=[]
    for entry in inv.itertuples(index=False):
        record=dict(series=entry.series,latest_months=entry.observed_months,legal_cutoffs=entry.verified_cutoffs,
                    exact_release_cutoffs=entry.exact_release_cutoffs,min_lag=entry.min_lag,
                    median_lag=entry.median_lag,max_lag=entry.max_lag)
        for split, year in (("validation",2025),("exploratory",2026)):
            for family in ("ridge","lgb_reg","lgb_rank"):
                s=paired[paired.split.eq(split)&paired.family.eq(family)]
                contrasts=[
                    ("single",f"single:{entry.series}","base:D"),
                    ("interaction",f"interaction:{entry.series}","base:D"),
                    ("interaction_vs_single",f"interaction:{entry.series}",f"single:{entry.series}"),
                    ("drop_from_joint",f"remove:{entry.series}","joint:interactions")]
                for name, config, comparator in contrasts:
                    matched=s[s.configuration.eq(config)&s.reference.eq(comparator)]
                    for r in matched.itertuples(index=False):
                        key=f"{year}_{family}_{name}_{r.metric}"
                        record[key]=0 if abs(r.mean_delta)<1e-12 else r.mean_delta
        rows.append(record)
    csv(pd.DataFrame(rows),args.output,"macro_variable_effects")


if __name__=="__main__":
    main()
