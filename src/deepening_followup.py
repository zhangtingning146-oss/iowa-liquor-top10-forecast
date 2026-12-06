"""Limited planned follow-up windows and held-out permutation diagnostics."""
import argparse
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import stage3 as s3
from .deepening_models import fit_predict, identifier, score_rows, split_for
from .system_study_data import csv
from .system_study_models import choose_columns, train_slice


def run(a):
    with duckdb.connect() as c:
        panel=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
    panel["past_top"]=panel.state_last_top.eq(1)
    full=pd.read_csv(a.output/"full_category_item_ranks.csv",dtype={"item_no":str})
    truth={m:z.sort_values("rank") for m,z in full.groupby("month")}
    configs=pd.read_csv(a.output/"experiment_configurations.csv")
    monthly=pd.read_csv(a.output/"monthly_experiment_metrics.csv")
    generated=[];scores=[];new=[];permutation=[]
    rng=np.random.default_rng(42)
    origins=sorted(panel.loc[panel.month.ge("2025-01"),"month"].unique())
    for family,group,prefix in (("ridge","intensity","int_"),("lgb_rank","stores","store_")):
        predictors=choose_columns(panel,"D")+[k for k in panel if k.startswith(prefix)]
        template=configs.loc[configs.model.eq(identifier(family,group,"standard",24))].iloc[0].to_dict()
        for objective,window in (("standard",36),("standard","expanding"),("recent","expanding")):
            name=identifier(family,group,objective,window)
            new.append(dict(template,model=name,objective=objective,window=window))
            for m in origins:
                train=train_slice(panel,m,window)
                if train is None:
                    generated.append(dict(month=m,model=name,split=split_for(m),window=window,status="unavailable",
                                          reason="complete fixed window unavailable"))
                    continue
                target=panel[panel.month.eq(m)]
                start=perf_counter()
                score,_,_,_=fit_predict(family,objective,train,target,predictors,m)
                row,detail=score_rows(target,score,name,split_for(m),truth[m],truth[str(pd.Period(m,"M")-1)],
                                      perf_counter()-start,len(train),window)
                generated.append(row);scores.append(detail)
        for m in origins:
            target=panel[panel.month.eq(m)]
            train=train_slice(panel,m,24)
            base,_,transformer,model=fit_predict(family,"standard",train,target,predictors,m)
            expected=s3.evaluate(s3.rank(target,base),"lgb_rank")["ndcg"]
            for prefixes,label in ((("g1_",),"sku_history"),(("g2_",),"historical_attributes"),((prefix,),"added_group")):
                cols=[k for k in predictors if k.startswith(prefixes)]
                original=target[predictors].copy()
                for iteration in range(12):
                    reordered=rng.permutation(len(target))
                    perturbed=original.copy()
                    perturbed[cols]=original[cols].iloc[reordered].to_numpy()
                    z=transformer.transform(perturbed)
                    y=model.booster_.predict(z,num_threads=2) if family=="lgb_rank" else model.predict(z)
                    actual=s3.evaluate(s3.rank(target,y),"lgb_rank")["ndcg"]
                    permutation.append(dict(month=m,split=split_for(m),model=template["model"],group=label,
                        repeat=iteration,baseline_ndcg=expected,permuted_ndcg=actual,ndcg_loss=expected-actual))
    ids={r["model"] for r in new}
    csv(pd.concat([configs[~configs.model.isin(ids)],pd.DataFrame(new)],ignore_index=True),a.output,"experiment_configurations")
    csv(pd.concat([monthly[~monthly.model.isin(ids)],pd.DataFrame(generated)],ignore_index=True),a.output,"monthly_experiment_metrics")
    diag=pd.DataFrame(permutation)
    csv(diag,a.output,"heldout_group_permutation")
    csv(diag.groupby(["split","model","group"]).ndcg_loss.agg(["mean","median"]).reset_index(),
        a.output,"heldout_group_permutation_summary")
    temp=a.rankings.with_name(a.rankings.stem+"_combined.parquet")
    with duckdb.connect() as c:
        c.register("added",pd.concat(scores,ignore_index=True))
        c.register("replaced",pd.DataFrame({"model":sorted(ids)}))
        c.execute("""CREATE TEMP TABLE merged AS
               SELECT * FROM read_parquet(?) WHERE model NOT IN (SELECT model FROM replaced)
               UNION ALL SELECT * FROM added""",[str(a.rankings)])
        c.execute("COPY merged TO ? (FORMAT parquet, COMPRESSION ZSTD)",[str(temp)])
    temp.replace(a.rankings)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("output","panel","rankings"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=2):run(a)


if __name__=="__main__":
    main()
