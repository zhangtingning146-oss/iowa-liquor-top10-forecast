"""Match inputs and missing-state flags when testing the flow fill policy."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .stage3 import evaluate, rank
from .system_study_data import csv


PAIRS = {**{f"d_qty_lag{i}":f"g1_lag{i}" for i in (1,2,3,6)},
         "s_stores":"g1_stores1","d_share":"g1_share1",
         "d_avg3":"g1_mean3","d_avg6":"g1_mean6","s_mean3":"g1_stores3"}


def compare(data):
    old=data[list(PAIRS)].copy()
    new=data[list(PAIRS.values())].copy()
    new.columns=old.columns
    flags=old.isna().astype(int).add_prefix("missing_")
    assert np.isclose(old.to_numpy(),new.to_numpy())[old.notna().to_numpy()].all()
    assert (new.to_numpy()[old.isna().to_numpy()]==0).all()
    rows=[]
    for month in sorted(data.loc[data.month.ge("2025-01"),"month"].unique()):
        start=str(pd.Period(month,freq="M")-24)
        train=data.month.ge(start)&data.month.lt(month)
        test=data.month.eq(month)
        assert data.loc[train,"month"].nunique()==24
        for name,values in (("median",old),("zero flow",new)):
            matrix=pd.concat([values,flags],axis=1)
            prep=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler()) if name=="median" else StandardScaler()
            x=prep.fit_transform(matrix[train])
            z=prep.transform(matrix[test])
            scores=Ridge(alpha=30).fit(x,data.loc[train,"recorded_bottles"]).predict(z)
            rows.append(dict(month=month,scheme=name,train_start=start,train_end=data.loc[train,"month"].max(),
                n_train=int(train.sum()),n_test=int(test.sum()),split="validation" if month.startswith("2025") else "exploratory",
                **evaluate(rank(data[test],scores),"ridge")))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with duckdb.connect() as c:
        data=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(args.data/"features.parquet")]).df()
    with threadpool_limits(limits=2):
        detail=compare(data)
    csv(detail,args.output,"matched_imputation_by_month")
    csv(detail.groupby(["split","scheme"]).agg(
        precision=("precision","mean"),ndcg=("ndcg","mean"),entrants=("entrant_hits","sum")).reset_index(),
        args.output,"matched_imputation_comparison")


if __name__=="__main__":
    main()
