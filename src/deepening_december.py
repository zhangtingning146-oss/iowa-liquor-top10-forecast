"""Prepare and, only after explicit choice, freeze/validate a December forecast."""
import argparse
from datetime import date, datetime
import json
from pathlib import Path
import subprocess

import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from zoneinfo import ZoneInfo

from . import stage3 as s3
from .config import ROOT
from .deepening_orders import read_history,history_tables,values_for
from .deepening_models import fit_predict,ranking_vectors
from .system_study_data import csv,feature_block
from .system_study_models import choose_columns,train_slice
from .validate_november import metadata,signature,read_export,download_export

ORIGIN="2026-12"
IOWA=ZoneInfo("America/Chicago")
NOV_MANIFEST=ROOT/"outputs/official_validation_2026_11/validation_manifest.json"


def check_frozen():
    frozen=ROOT/"outputs/stage3/official_2026_11"
    meta=json.loads((frozen/"manifest.json").read_text(encoding="utf-8"))
    proof={**{ROOT/f:h for f,h in meta["data_sha256"].items()},
           **{frozen/f:h for f,h in meta["file_sha256"].items()},ROOT/meta["model_file"]:meta["model_sha256"]}
    rows=[dict(path=str(f.relative_to(ROOT)),expected=h,actual=s3.digest(f)) for f,h in proof.items()]
    for r in rows: r["passed"]=r["expected"]==r["actual"]
    if not all(r["passed"] for r in rows): raise ValueError("Frozen November evidence hash changed")
    return pd.DataFrame(rows)


def origins(out, archive, actual, features, market):
    official=json.loads(NOV_MANIFEST.read_text(encoding="utf-8"))
    zip_path=actual.parent/"official_2026.zip"
    if s3.digest(zip_path)!=official["archive_sha256"]:
        raise ValueError("November official archive mismatch")
    with duckdb.connect() as c:
        rows,stores,_=read_history(c,archive,actual)
        summary=c.sql("""SELECT count(*) AS annual_rows,min(order_date) AS first_day,max(order_date) AS last_day,
                 count(*) FILTER(WHERE order_date>=DATE '2026-11-01' AND order_date<DATE '2026-12-01') AS november_rows,
                 count(DISTINCT order_date) FILTER(WHERE order_date>=DATE '2026-11-01' AND order_date<DATE '2026-12-01') AS november_days,
                 count(*) FILTER(WHERE order_date>=DATE '2026-12-01') AS december_rows FROM released.official""").fetchone()
        proof=official["data_checks"]
        if summary!=(proof["annual_rows"],date(2026,1,1),date(2026,11,30),proof["november_rows"],proof["november_order_days"],0):
            raise ValueError(f"Unexpected November snapshot coverage: {summary}")
        spec=c.sql("""SELECT strftime(order_day,'%Y-%m') AS mon,item_no,pack,bottle_volume_ml,
          mode(vendor_number ORDER BY vendor_number) AS vendor,count(*) AS lines,max(order_day) AS day
          FROM target_orders GROUP BY ALL""").df()
        prices=c.sql("""SELECT strftime(order_day,'%Y-%m') AS mon,item_no,pack,bottle_volume_ml,
             dollars/bottles AS price FROM target_orders
             WHERE bottles>0 AND dollars>0 AND isfinite(dollars/bottles)""").df()
        original=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(features)]).df()
        november_raw=c.sql("""SELECT * FROM released.official
                    WHERE order_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30'""").df()
    markets=pd.read_csv(market)
    markets.index=pd.PeriodIndex(markets.month,freq="M")
    tables=history_tables(rows,stores)
    item=rows.rename(columns={"qty":"bottles","net_dollars":"dollars"}).copy()
    item.month=pd.PeriodIndex(item.month,freq="M")
    store_counts=stores.groupby(["month","item_no"]).store_no.nunique()
    keys=pd.MultiIndex.from_arrays([item.month.astype(str),item.item_no])
    item["stores"]=store_counts.reindex(keys,fill_value=0).to_numpy()
    history=item.set_index(["month","item_no"])
    results={}
    for observed in ("2026-10","2026-11","2026-12"):
        m=pd.Period(observed,freq="M")
        idx=pd.Index(sorted(item.loc[item.month.between(m-6,m-1),"item_no"].unique()),name="item_no")
        x,_,q,_=feature_block(m,idx,item,history,spec,prices,markets)
        x=x.reset_index()
        x["month"]=str(m)
        old_month=item[item.month.eq(m-1)].set_index("item_no")
        last_rank=x.item_no.map(old_month["rank"])
        x["base_last"]=-last_rank.fillna(100000)
        x["base_weight6"]=q[:,-6:] @ (np.arange(1,7)/21)
        x["past_top"]=last_rank.le(10)
        last_name=item[item.month.lt(m)].sort_values("month").drop_duplicates("item_no",keep="last").set_index("item_no").item_name
        x["item_name"]=x.item_no.map(last_name)
        ext=pd.DataFrame([values_for(m,sku,tables) for sku in idx])
        x=pd.concat([x,ext],axis=1)
        if observed!="2026-12":
            target=item[item.month.eq(m)].set_index("item_no")
            x["actual_rank"]=x.item_no.map(target["rank"])
            x["recorded_bottles"]=x.item_no.map(target["bottles"]).fillna(0)
        for k in ["D","A"]:
            for col in choose_columns(x,k):
                assert x[col].notna().all()
                if pd.api.types.is_numeric_dtype(x[col]): assert np.isfinite(x[col]).all()
        assert np.isfinite(ext.to_numpy()).all()
        results[observed]=x
    october=original[original.month.eq("2026-10")].reset_index(drop=True)
    new_oct=results["2026-10"]
    columns=["month","item_no","base_last","base_ewm","base_weight6",*choose_columns(october,"D")]
    pd.testing.assert_frame_equal(new_oct[columns].reset_index(drop=True),october[columns],check_dtype=False,
                                  check_exact=False,rtol=1e-9,atol=1e-12)
    original["past_top"]=original.state_last_top.eq(1)
    train=pd.concat([original,results["2026-11"]],ignore_index=True).sort_values(["month","item_no"])
    target=results[ORIGIN].drop(columns=["optional_price","optional_price_reason"])
    cols=choose_columns(target,"D")+[c for c in target if c.startswith(("store_","int_","th_","state_"))]
    assert train[cols].notna().all().all()
    assert train.month.max()=="2026-11" and target.month.eq(ORIGIN).all()
    out.mkdir(parents=True,exist_ok=False)
    with duckdb.connect(str(out/"december_ready.duckdb")) as c:
        for name,df in (("train_panel",train),("forecast_inputs",target),("orders_november",november_raw)):
            c.register("frame",df)
            c.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
            c.unregister("frame")
    details=dict(source=official["export_url"],snapshot_published=official["snapshot"]["lastUpdated"],
                 order_cutoff="2026-11-30",month_start_information="2026-11-30 end of day, Iowa time. November full export not yet available.",
                 earliest_delayed_information=official["snapshot"]["lastUpdated"],
                 source_archive_sha256=official["archive_sha256"],local_official_database_sha256=s3.digest(actual),
                 local_preparation_database_sha256=s3.digest(out/"december_ready.duckdb"),
                 archive_rows=summary[0],november_rows=summary[3],november_days=summary[4],
                 december_actual_inputs=0,training_rows=len(train),training_end="2026-11",december_candidates=len(target),
                 november_training_candidates=len(results["2026-11"]),prepared_at=datetime.now(IOWA).isoformat(),
                 october_reference_values_reproduced=True)
    (out/"prepared_manifest.json").write_text(json.dumps(details,indent=2),encoding="utf-8")
    print(json.dumps(details,indent=2))


def config_columns(panel, group):
    base=choose_columns(panel,"D" if group!="core" else "A")
    if group=="natural_intensity":
        return base+["int_positive","int_lines"]
    prefixes={"extended":("store_","int_","th_","state_"), "stores":("store_",),
              "threshold":("th_",),"activity":("state_",),"intensity":("int_",)}.get(group,())
    return base+[c for c in panel if prefixes and c.startswith(prefixes)]


def predict_component(config, train, target):
    family=config["family"]
    if family in ("ewm","mean3","weighted6"):
        field={"ewm":"base_ewm","mean3":"g1_mean3","weighted6":"base_weight6"}[family]
        return target[field].to_numpy(),[],None,{"window":"none"}
    columns=config_columns(target,config["group"])
    window=config["window"]
    folded=train_slice(train,ORIGIN,window)
    if folded is None: raise ValueError("Insufficient complete training history")
    values,_,preprocess,model=fit_predict(family,config["objective"],folded,target,columns,ORIGIN)
    params=([m.get_params() for _,m in model] if isinstance(model,list) else model.get_params())
    return values,columns,(preprocess,model),dict(window=window,objective=config["objective"],
              trained_rows=len(folded),train_first=folded.month.min(),train_last=folded.month.max(),params=params)


def run_forecast(prepared, config, candidate, release_dir, freeze):
    approved=json.loads(config.read_text(encoding="utf-8"))
    if candidate not in approved["candidates"]: raise ValueError("Choose a configured candidate")
    with duckdb.connect(str(prepared/"december_ready.duckdb"),read_only=True) as c:
        train=c.sql("SELECT * FROM train_panel ORDER BY month,item_no").df()
        target=c.sql("SELECT * FROM forecast_inputs ORDER BY item_no").df()
    aux=approved["candidates"][candidate]
    binaries={}; traces={}; scores={}
    with threadpool_limits(limits=2):
        for name,spec in {**aux["components"],**approved["baselines"]}.items():
            values,columns,bundle,trace=predict_component(spec,train,target)
            assert np.isfinite(values).all()
            scores[name]=pd.Series(values,index=target.item_no)
            binaries[name]=bundle
            traces[name]=dict(trace,columns=columns)
    model_names=tuple(aux["components"])
    rank_score=scores[model_names[0]].to_numpy() if len(model_names)==1 else ranking_vectors(target,model_names,scores)
    def selected(pred,name):
        ordered=s3.rank(target,pred)
        return ordered[["item_no","item_name","g2_ml","g2_pack","predicted_rank","score"]].assign(model=name)
    prediction=selected(rank_score,candidate)
    baselines=pd.concat([selected(scores[x].to_numpy(),x) for x in approved["baselines"]],ignore_index=True)
    if not freeze:
        print(f"Dry run passed for {candidate}: {len(target)} candidates; no rankings or models written.")
        return
    released_at=datetime.now(IOWA)
    if released_at.date()>date(2026,12,31):
        raise ValueError("December prospective freeze window has elapsed")
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no","--","src/deepening_december.py",
            "src/deepening_models.py","src/system_study_data.py","src/deepening_orders.py"],cwd=ROOT,text=True).strip():
        raise ValueError("Commit the forecasting implementation before freezing")
    info=json.loads((prepared/"prepared_manifest.json").read_text(encoding="utf-8"))
    if s3.digest(prepared/"december_ready.duckdb")!=info["local_preparation_database_sha256"]:
        raise ValueError("Prepared database hash mismatch")
    if released_at<datetime.fromisoformat(info["snapshot_published"]):
        raise ValueError("Cannot freeze before the data snapshot publication")
    release_dir.mkdir(parents=True,exist_ok=False)
    import joblib
    csv(prediction,release_dir,"prediction_all_2026_12")
    csv(prediction.head(10),release_dir,"prediction_top10_2026_12")
    csv(baselines,release_dir,"baseline_predictions_2026_12")
    joblib.dump(binaries,release_dir/"model_components.joblib")
    meta=dict(generated_at=released_at.isoformat(),information_cutoff=released_at.isoformat(),
              order_cutoff=info["order_cutoff"],snapshot_published=info["snapshot_published"],candidate=candidate,
              git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),seed=42,
              prep_hash=info["local_preparation_database_sha256"],config_sha256=s3.digest(config),components=traces,
              files_sha256={p.name:s3.digest(p) for p in release_dir.iterdir() if p.is_file()})
    (release_dir/"manifest.json").write_text(json.dumps(meta,indent=2,default=str),encoding="utf-8")


def official_validation(frozen, output, archive):
    meta=json.loads((frozen/"manifest.json").read_text(encoding="utf-8"))
    for filename, h in meta["files_sha256"].items():
        if s3.digest(frozen/filename)!=h:
            raise ValueError(f"Freeze hash mismatch for {filename}")
    source=metadata()
    first,last,updated,expected=signature(source)
    if last<date(2026,12,31) or updated.date()<date(2027,1,1):
        raise ValueError("Complete 2026 December export is not available")
    output.mkdir(parents=True,exist_ok=False)
    if archive is None:
        archive=output/"official_export.zip"
        download_export(archive)
    with duckdb.connect() as c:
        read_export(archive,output/"members",c,source)
        n,days,missing=c.sql("""SELECT count(*),count(DISTINCT order_date),
            count(*) FILTER(WHERE category_code IS NULL OR trim(category_code)='' OR
                (category_code='1022200' AND (item_no IS NULL OR trim(item_no)='')))
            FROM official WHERE order_date BETWEEN DATE '2026-12-01' AND DATE '2026-12-31'""").fetchone()
        if days!=31 or missing: raise ValueError("December day or category completeness check failed")
        truth=c.sql("""SELECT item_no,mode(im_desc ORDER BY im_desc) AS actual_name,sum(bottles) actual_bottles,
                    round(sum(dollars),2) net_dollars FROM official
                    WHERE order_date BETWEEN DATE '2026-12-01' AND DATE '2026-12-31'
                    AND category_code='1022200' GROUP BY 1 ORDER BY actual_bottles DESC,net_dollars DESC,item_no""").df()
    truth["actual_rank"]=np.arange(1,len(truth)+1)
    rows=[]; ranks=[]
    for name in ("prediction_all_2026_12","baseline_predictions_2026_12"):
        f=pd.read_csv(frozen/(name+".csv"),dtype={"item_no":str})
        for model,pred in f.groupby("model"):
            match=pred.merge(truth,on="item_no",how="outer",validate="1:1")
            top=match[match.predicted_rank.le(10)].sort_values("predicted_rank")
            hits=int(top.actual_rank.le(10).sum())
            rows.append(dict(model=model,hits=hits,precision=hits/10,ndcg=s3.labels(top).to_numpy() @ s3.DISCOUNT / s3.IDCG))
            ranks.append(match[match.predicted_rank.le(10)|match.actual_rank.le(10)].assign(model=model))
    csv(pd.DataFrame(rows),output,"actual_metrics")
    csv(pd.concat(ranks,ignore_index=True),output,"prediction_vs_actual")
    csv(truth.head(10),output,"actual_top10")
    proof=dict(annual_rows=expected,december_rows=n,december_days=days,publication=updated.isoformat(),
               source_sha256=s3.digest(archive),frozen_manifest_sha256=s3.digest(frozen/"manifest.json"))
    (output/"validation_manifest.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    prep=sub.add_parser("prepare")
    for n in ("archive","actual","features","market","output"):
        prep.add_argument("--"+n,type=Path,required=True)
    forecast=sub.add_parser("forecast")
    for n in ("prepared","config"):
        forecast.add_argument("--"+n,type=Path,required=True)
    forecast.add_argument("--candidate",required=True)
    forecast.add_argument("--output",type=Path)
    forecast.add_argument("--freeze",action="store_true")
    verify=sub.add_parser("validate")
    for n in ("frozen","output","archive"):
        verify.add_argument("--"+n,type=Path,required=n!="archive")
    a=p.parse_args()
    check_frozen()
    if a.action=="prepare": origins(a.output,a.archive,a.actual,a.features,a.market)
    if a.action=="forecast":
        if a.freeze and a.output is None: p.error("--freeze requires a new --output directory")
        run_forecast(a.prepared,a.config,a.candidate,a.output,a.freeze)
    if a.action=="validate": official_validation(a.frozen,a.output,a.archive)


if __name__=="__main__":
    main()
