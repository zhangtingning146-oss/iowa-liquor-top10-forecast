"""Evaluate the completed retrospective freeze on the already validated Iowa archive."""
import json

import duckdb
import numpy as np
import pandas as pd

from .advanced_forecast_models import CODES,OUT,truth_for
from .advanced_forecast_report import RETRO,digest,verify_original
from .cross_category_screen import score

ORIGINAL=OUT.parent/"official_validation_2026_11"
EVAL=OUT/"retrospective_validation_2026_11"


def run():
    if EVAL.exists():
        raise FileExistsError(EVAL)
    manifest=json.loads((RETRO/"manifest.json").read_text(encoding="utf-8"))
    if manifest["forecast_type"]!="retrospective_post_release":
        raise ValueError("Incorrect forecast freeze class")
    for f,expected in manifest["files"].items():
        if digest(RETRO/f)!=expected:
            raise ValueError(f"Retrospective freeze checksum mismatch: {f}")
    for group in manifest["configurations"].values():
        for m in group["tasks"].values():
            if digest(m["fitted_artifact"])!=m["model_sha256"]:
                raise ValueError(f"Model checksum mismatch: {m['fitted_artifact']}")
    verify_original()
    provenance=json.loads((ORIGINAL/"audit_provenance.json").read_text(encoding="utf-8"))
    original=json.loads((ORIGINAL/"validation_manifest.json").read_text(encoding="utf-8"))
    from pathlib import Path
    archive=Path(provenance["archive_path"])
    if digest(archive)!=original["archive_sha256"]:
        raise ValueError("Official ZIP checksum mismatch")
    with duckdb.connect(str(archive.with_name("official_export.duckdb")),read_only=True) as con:
        annual,first,end,bad=con.sql("""SELECT count(*),min(order_date),max(order_date),
           count(*) FILTER(WHERE order_date IS NULL OR bottles IS NULL OR dollars IS NULL
                                  OR NOT isfinite(dollars)) FROM official""").fetchone()
        lines,days,unknown=con.sql("""SELECT count(*),count(distinct order_date),
           count(*) FILTER(WHERE category_code IS NULL OR trim(category_code)='')
           FROM official WHERE order_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30'""").fetchone()
        if (annual,str(first),str(end),bad,lines,days,unknown)!=(original["snapshot"]["numRows"],
           "2026-01-01","2026-11-30",0,original["data_checks"]["november_rows"],30,0):
            raise ValueError("Official row counts, dates or amounts failed reconciliation")
        results=[]
        details=[]
        metrics=[]
        for code in CODES:
            actual=con.execute("""SELECT item_no,mode(im_desc ORDER BY im_desc) AS actual_name,
                sum(bottles) net_bottles,sum(dollars) dollars,
                count(distinct store_no) FILTER(WHERE bottles>0) stores,
                median(dollars/bottles) FILTER(WHERE bottles>0 AND dollars>0) paid_price
                FROM official WHERE order_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30'
                AND category_code=? GROUP BY 1 ORDER BY net_bottles DESC,item_no""",[code]).df()
            if len(actual)<10 or actual.item_no.isna().any():
                raise ValueError(f"Incomplete official category {code}")
            actual["actual_rank"]=np.arange(1,len(actual)+1)
            if code=="1022200":
                official_top=pd.read_csv(ORIGINAL/"actual_top10_2026_11.csv",dtype={"item_no":str})
                assert sorted(official_top.item_no)==sorted(actual.item_no.head(10))
            results.append(actual.assign(code=code))
            old=truth_for(code)["2026-10"].index.to_list()
            base=pd.read_csv(RETRO/f"{code}_baselines.csv",dtype={"item_no":str})
            group=manifest["configurations"][code]["tasks"]
            named=[]
            for task in group:
                f=pd.read_csv(RETRO/f"{code}_{task}_all.csv",dtype={"item_no":str})
                named.append((task,f.model.iloc[0],f))
            for k in base.columns.drop("item_no"):
                f=base[["item_no",k]].rename(columns={k:"score"}).sort_values(["score","item_no"],ascending=[False,True])
                named.append(("baseline",k,f.assign(predicted_rank=np.arange(1,len(f)+1),score_type="predicted_net_bottles")))
            for task,model,f in named:
                ss=score(f.item_no.to_numpy(),f.score.to_numpy(),actual.item_no.to_list(),old,len(f))
                comp=f.merge(actual,on="item_no",how="outer",validate="one_to_one")
                comp["rank_difference"]=comp.predicted_rank-comp.actual_rank
                if task=="probability":
                    y=comp.actual_rank.le(10)
                    ss["brier"]=((comp.p_top10.fillna(0)-y)**2).mean()
                    ss["coverage80"]=comp.net_bottles.fillna(0).between(comp.lo80,comp.hi80)[comp.predicted_rank.notna()].mean()
                if f.score_type.iloc[0]=="predicted_net_bottles":
                    legal=comp.predicted_rank.notna()
                    e=(comp.score-comp.net_bottles.fillna(0)).abs()
                    ss["mae"]=e[legal].mean()
                    ss["top5_historical_mae"]=e[legal&comp.item_no.isin(old[:5])].mean()
                metrics.append(dict(code=code,task=task,model=model,**ss))
                if task!="baseline" or model in ("last","mean3","weighted6","ewm","season75"):
                    details.append(comp.assign(code=code,task=task,method=model))
    EVAL.mkdir(exist_ok=False)
    pd.concat(results,ignore_index=True).to_csv(EVAL/"official_actual_rankings.csv",index=False)
    pd.concat(details,ignore_index=True).to_csv(EVAL/"forecast_vs_actual.csv",index=False)
    pd.DataFrame(metrics).to_csv(EVAL/"metrics.csv",index=False)
    original_metrics=pd.read_csv(ORIGINAL/"metrics.csv")
    original_metrics.to_csv(EVAL/"original_tequila_prospective_reference.csv",index=False)
    (EVAL/"manifest.json").write_text(json.dumps({"official_source":original["export_url"],
       "official_snapshot":original["snapshot"],"download_evidence":provenance,
       "verified_db_rows":annual,"november_rows":lines,"november_days":days,
       "new_forecast_manifest_sha256":digest(RETRO/"manifest.json"),
       "validator_sha256":digest(__file__), "ranking_tiebreak":"net bottles descending, item ID ascending, consistent with current backtest"},
       ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    run()
