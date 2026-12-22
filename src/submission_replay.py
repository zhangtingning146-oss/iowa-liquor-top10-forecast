"""Replay the submitted frozen forecast and final research scorecards."""
import hashlib
import json
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from . import stage3
from . import final_research_evaluation as final
from .advanced_forecast_models import read_parquet, truth_for
from .final_research_models import CODES,MONTHS

ROOT=Path.cwd()
FROZEN=ROOT/"outputs/stage3/official_2026_11"
OUTPUT=ROOT/"replayed"
TOL=1e-8


def hash_file(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def frozen_replay():
    m=json.loads((FROZEN/"manifest.json").read_text(encoding="utf-8"))
    hashes={}
    for name,expected in {**m["data_sha256"],m["model_file"]:m["model_sha256"]}.items():
        path=ROOT/name.replace("\\","/")
        if path.exists():
            hashes[name]=hash_file(path)==expected
    for name,expected in m["file_sha256"].items():
        hashes[name]=hash_file(FROZEN/name)==expected
    assert all(hashes.values())
    p=read_parquet(ROOT/"data/processed/stage3/panel_v3.parquet")
    assert p.source_max_month.lt(p.month).all()
    t=p[p.month.eq("2026-11")].copy()
    assert len(t)==m["candidates"] and t.actual_rank.isna().all()
    train=p[p.month.lt("2026-11")]
    assert len(train)==m["training_rows"]
    f=joblib.load(ROOT/m["model_file"].replace("\\","/"))
    transform,estimator=f["fitted"]
    previous=estimator.predict(transform.transform(t[f["columns"]]))
    refit,_,_=stage3.fit_score("ridge",train,t)
    expected=pd.read_csv(FROZEN/"prediction_all_2026_11.csv",dtype={"item_no":str})
    errors={}
    for name,z in (("saved_model",previous),("refit",refit)):
        orig=stage3.rank(t,z)
        assert orig.item_no.astype(str).tolist()==expected.item_no.tolist()
        errors[name]=float(np.max(np.abs(orig.score.to_numpy()-expected.predicted_net_bottles.to_numpy())))
        assert errors[name]<=TOL
        orig[["predicted_rank","item_no","item_name","score"]].head(10).to_csv(OUTPUT/f"{name}_top10.csv",index=False)
    actual=pd.read_csv(ROOT/"outputs/official_validation_2026_11/actual_top10_2026_11.csv",dtype={"item_no":str})
    top=expected.head(10).merge(actual,on="item_no",how="left")
    p10=float(top.actual_rank.le(10).mean())
    ndcg=float(stage3.labels(top).to_numpy()@stage3.DISCOUNT/stage3.IDCG)
    np.testing.assert_allclose([p10,ndcg],[1,0.9585798592246082],rtol=0,atol=TOL)
    historical=pd.read_csv(ROOT/"outputs/stage3/monthly_metrics.csv",dtype={"month":str})
    expected_history=pd.read_csv(ROOT/"outputs/stage3/model_comparison.csv").set_index("model")
    test=historical[historical.split.eq("test")]
    replay=[]
    for cfg in test.itertuples(index=False):
        origin=cfg.month
        subset=train[train.month.lt(origin)]
        if cfg.window!="all":
            subset=subset[subset.month.ge(str(pd.Period(origin)-int(cfg.window)))]
        target=train[train.month.eq(origin)]
        estimate,_,_=stage3.fit_score(cfg.model,subset,target,cfg.variant)
        result=stage3.evaluate(stage3.rank(target,estimate),cfg.model)
        np.testing.assert_allclose([result["precision"],result["ndcg"]],
                                   [cfg.precision,cfg.ndcg],rtol=0,atol=TOL)
        replay.append(dict(month=origin,model=cfg.model,**result))
    hist=pd.DataFrame(replay)
    hist.to_csv(OUTPUT/"historical_refit.csv",index=False)
    for name,v in hist.groupby("model"):
        np.testing.assert_allclose(v[["precision","ndcg"]].mean(),
                                   expected_history.loc[name,["precision","ndcg"]].astype(float),rtol=0,atol=TOL)
    return {"hashes":hashes,"scores":len(t),"historical_refit_folds":len(hist),"max_error":errors,"precision":p10,"ndcg":ndcg}


def final_replay():
    scores=pd.read_csv(ROOT/"outputs/final_research/monthly_metrics.csv",dtype={"code":str})
    sku=ROOT/"outputs/final_research/sku_predictions.parquet"
    result=[]
    total_rows=0
    with duckdb.connect() as con:
        for c in CODES:
            truth=truth_for(c)
            data=con.execute("SELECT * FROM read_parquet(?) WHERE code=?",[str(sku),c]).df()
            total_rows+=len(data)
            for (month,name),g in data.groupby(["month","model"]):
                observed=g.set_index("item_no")
                ranked=observed.market_predicted_rank.sort_values()
                actual=truth[month].actual_rank
                past=truth[str(pd.Period(month)-1)].actual_rank
                metrics=stage3.evaluate(pd.DataFrame({"actual_rank":actual.reindex(ranked.index),"base_last":0,"predicted_rank":ranked.to_numpy()}),"rank")
                scope=past[past.between(6,20)].index
                mae,_=final.ranks(actual,ranked,scope,observed.decision_weight)
                pairs,_=final.direct_pairs(actual,ranked,scope)
                result.append(dict(code=c,month=month,model=name,precision=metrics["precision"],ndcg=metrics["ndcg"],
                                   weighted_rank_mae=mae,boundary_accuracy=pairs))
    derived=pd.DataFrame(result)
    joined=scores.merge(derived,on=["code","month","model"],validate="one_to_one",suffixes=("_published","_replay"))
    assert len(joined)==len(scores)==len(derived)
    errors={}
    for name in ("precision","ndcg","weighted_rank_mae","boundary_accuracy"):
        z=joined[name+"_published"]-joined[name+"_replay"]
        errors[name]=float(z.abs().max())
        assert errors[name]<=TOL
    final.OUT=OUTPUT
    replay=final.select(scores)
    final.paired(replay)
    expected=pd.read_csv(ROOT/"outputs/final_research/selection_replay.csv",dtype={"code":str})
    pd.testing.assert_frame_equal(replay,expected,check_dtype=False,atol=TOL,rtol=0)
    ci=pd.read_csv(OUTPUT/"paired_block_bootstrap.csv")
    reference_ci=pd.read_csv(ROOT/"outputs/final_research/paired_block_bootstrap.csv")
    pd.testing.assert_frame_equal(ci,reference_ci,check_dtype=False,atol=TOL,rtol=0)
    return {"model_months":len(derived),"sku_prediction_rows":total_rows,"selected_rows":len(replay),"max_metric_error":errors}


def main():
    OUTPUT.mkdir(exist_ok=True)
    result={"tolerance":TOL,"frozen":frozen_replay(),"final":final_replay()}
    (OUTPUT/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
