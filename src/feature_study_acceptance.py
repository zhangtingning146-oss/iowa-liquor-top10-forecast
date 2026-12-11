"""Validate exported evidence and preserve the study's input provenance."""
import hashlib
import json
import platform
import sys
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .feature_study_data import CACHE,OUT,CODES,MONTHS,SOURCE
from .feature_study_search import Study,cfg,identity


def read(name):
    return pd.read_csv(OUT/(name+".csv"),dtype={"code":str})


def run():
    a=read("complete_trial_ledger")
    b=read("experiment_configurations")
    z=a[a.status.eq("ok")]
    c=read("category_final_model_comparison")
    nested=read("nested_rolling_validation")
    gates=read("gate_parameter_search")
    freeze=read("november_freeze_verification")
    f=read("single_feature_ablation")
    official=OUT.parent/"cross_category_study/category_candidate_coverage.csv"
    cov=pd.read_csv(official,dtype={"code":str})
    m=z[z.month.isin(MONTHS)].merge(cov[cov.window.eq(6)][["code","month","n","hits"]],on=["code","month"],validate="many_to_one")
    standard=[(code,family,year) for code in CODES for family in ("ridge","lgb_reg","lgb_rank") for year in (2025,2026)]
    standard += [("1031100","cat_reg",year) for year in (2025,2026)]
    single=(f[f.n.eq(np.where(f.split.eq(2025),12,10))].groupby(["code","family","split"]).hash.nunique())
    ablation_complete=all(single.get(k,0)==44 for k in standard)
    checks={
       "All model label dates before origin":(z.train_last<z.month).all(),
       "Cutoff excludes November and later":z.month.max()=="2026-10",
       "All evaluation pools match the category archive":(m.n==m.candidates).all() and (m.hits==m.candidate_hits).all(),
       "Rank scores absent from bottle error tables":z[z.family.isin(("lgb_rank","xgb_rank"))].mae.isna().all(),
       "Candidate misses retained":(m.candidate_hits>=m.precision*10-1e-8).all() and (m.candidate_hits<10).any(),
       "Nested selections use earlier inner folds":(nested.inner_latest<nested.month).all(),
       "All gate donor labels precede origin":(gates.last_label<gates.month).all(),
       "Original 44 runs have 44 group features":z[z.hash.eq(identity(cfg("ridge")))].raw_features.eq(44).all(),
       "Unique config identifiers by category":not b.duplicated(["code","hash"]).any(),
       "All reported candidate selection finalists cover 12 development and 10 exploration origins":
            c.months.eq(np.where(c.split.eq(2025),12,10)).all(),
       "44 individual ablations complete in both periods by declared family":ablation_complete,
       "All six frozen files match":len(freeze)==6 and freeze.passed.all(),
    }
    frame=pd.DataFrame([dict(check=k,passed=bool(v)) for k,v in checks.items()])
    frame.to_csv(OUT/"leakage_test_results.csv",index=False)
    assert frame.passed.all()
    paths=[SOURCE/f"panel_{code}.parquet" for code in CODES]+[SOURCE/"truth.parquet",Path("data/processed/forecast_deepening_panel.parquet")]
    vals=[]
    for p in paths:
        with open(p,"rb") as file:
            sha=hashlib.file_digest(file,"sha256").hexdigest()
        vals.append(dict(path=p.as_posix(),sha256=sha,bytes=p.stat().st_size,role="archived input"))
    pd.DataFrame(vals).to_csv(OUT/"input_manifest.csv",index=False)
    stats=z[z.month.str.startswith("2025")&z.family.eq("ridge")&z.all_stages.str.contains("complexity|original|select_")].groupby(
        ["code","hash","set"],as_index=False).agg(months=("month","nunique"),ndcg=("ndcg","mean"),
        feature_count=("raw_features","mean"),mae=("mae","mean"))
    rows=[]
    for code,g in stats[stats.months.eq(12)].groupby("code"):
        wide=g[g.hash.eq(identity(cfg("ridge")))].ndcg.iloc[0]
        close=g[g.ndcg>=wide-.002].sort_values(["feature_count","ndcg","hash"],ascending=[True,False,True]).iloc[0]
        rows.append(dict(code=code,reference_ndcg=wide,**close.drop("code").to_dict(),criterion="<=0.002 NDCG below original in 2025"))
    pd.DataFrame(rows).merge(b[["code","hash","columns","params","all_stages"]],on=["code","hash"]).to_csv(
        OUT/"final_feature_recommendations.csv",index=False)
    caps=f[(f.split.eq(2025))&f.n.eq(12)].groupby(["code","family"]).hash.nunique()
    pd.DataFrame(caps.rename("complete_single_deletions")).reset_index().to_csv(OUT/"ablation_coverage.csv",index=False)
    selected=read("final_model_recommendations")[["code","family","hash"]].drop_duplicates()
    predictions=[]
    for code,g in selected.groupby("code"):
        study=Study(code)
        shards=[sqlite3.connect(p) for p in CACHE.glob(f"trials_{code}*.sqlite")]
        try:
            for row in g.itertuples(index=False):
                for month in MONTHS:
                    candidate=study.groups[month]
                    ids=candidate.item_no.to_numpy()
                    v=None
                    for db in shards:
                        result=db.execute("SELECT pred FROM trials WHERE hash=? AND month=?",(row.hash,month)).fetchone()
                        if result is not None and result[0] is not None:
                            v=np.frombuffer(result[0],dtype="<f8")
                            break
                    assert v is not None and len(v)==len(ids)
                    order=np.lexsort((ids,-v))
                    true={sku:i+1 for i,sku in enumerate(study.y[month][:10])}
                    predicted=set(ids[order[:20]])
                    for k in list(order[:20])+[i for i in order[20:] if ids[i] in true]:
                        sku=ids[k]
                        predictions.append(dict(code=code,month=month,family=row.family,hash=row.hash,item_no=sku,
                             pred_rank=int(np.where(order==k)[0][0])+1,actual_rank=true.get(sku),score=v[k],
                             unit="rank_score" if row.family in ("lgb_rank","xgb_rank") else "net_bottles"))
                    for sku in sorted(set(true)-set(ids)):
                        predictions.append(dict(code=code,month=month,family=row.family,hash=row.hash,item_no=sku,
                             pred_rank=None,actual_rank=true.get(sku),score=None,unit="outside_candidate"))
        finally:
            for db in shards:
                db.close()
    pd.DataFrame(predictions).to_csv(OUT/"finalists_top20_predictions.csv",index=False)
    ridge=read("ridge_alpha_search")
    ridge=ridge[ridge.family.eq("ridge")&ridge.set.eq("original")&ridge.split.eq(2025)&ridge.n.eq(12)&ridge.window.astype(str).eq("24")&~ridge.normalized]
    ridge=ridge.assign(alpha=ridge.params.map(lambda v:json.loads(v).get("alpha"))).dropna(subset=["alpha"])
    ridge["within_002_of_best"]=ridge.groupby("code").ndcg.transform("max")-ridge.ndcg<=.002
    ridge[["code","alpha","ndcg","precision","within_002_of_best"]].to_csv(OUT/"ridge_alpha_stability_band.csv",index=False)
    observed=list(CACHE.glob("trials_*.sqlite"))
    stamps=[getattr(p.stat(),"st_birthtime",p.stat().st_ctime) for p in observed]
    latest=max(p.stat().st_mtime for p in [*observed,*CACHE.glob("trials_*.sqlite-wal")])
    pd.DataFrame([dict(earliest_checkpoint=pd.Timestamp(min(stamps),unit="s",tz="UTC").isoformat(),
       last_checkpoint_write=pd.Timestamp(latest,unit="s",tz="UTC").isoformat(),elapsed_span_seconds=latest-min(stamps),
       note="Overlapping search interval based on checkpoint timestamps; excludes data audit before first checkpoint and final export")
       ]).to_csv(OUT/"execution_interval.csv",index=False)
    old=json.loads((OUT.parent/"cross_category_study/computation_environment.json").read_text(encoding="utf-8"))
    memory=OUT/"runtime_resource_samples.csv"
    observed_memory=pd.read_csv(memory).available_bytes.min() if memory.exists() else None
    old.update(os=platform.platform(),python=sys.version,model_threads=1,selection_months="2025",evaluation_end="2026-10",
         memory_available_bytes_when_recorded=int(observed_memory) if observed_memory is not None else None,rss_peak=None)
    (OUT/"computation_environment.json").write_text(json.dumps(old,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
