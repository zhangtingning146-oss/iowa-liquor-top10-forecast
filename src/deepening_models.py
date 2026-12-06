"""Matched rolling experiments for the prediction deepening study."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from . import stage3 as s3
from .deepening_macro import CORE, PRIORITY
from .system_study_data import csv
from .system_study_models import choose_columns, model_for, train_slice

SEED=42
CLASSES=("logit","lgb_class","xgb_class","cat_class","split_logit")
BASES=("ewm","mean3","weighted6")


def registry(panel, macro, quality):
    base=choose_columns(panel,"D")
    groups={
        "D":base,
        "core":choose_columns(panel,"A"),
        **{name:base+[c for c in panel if c.startswith(prefixes)] for name,prefixes in {
            "stores":("store_",),"intensity":("int_",),"threshold":("th_",),"activity":("state_",)}.items()},
        "extended":base+[c for c in panel if c.startswith(("store_","int_","th_","state_"))],
    }
    for omit,prefix in (("stores","store_"),("intensity","int_"),("threshold","th_"),("activity","state_")):
        groups["without_"+omit]=[c for c in groups["extended"] if not c.startswith(prefix)]
    eligible=set(quality.loc[quality.eligible,"feature"])
    macro_groups={"m_level": [f"macro_{s}_level" for s in PRIORITY]}
    step=[f"macro_{s}_step" for s in PRIORITY]
    macro_groups["m_trend"]=step+[c for c in macro if c in eligible and
          (c.endswith(("_m3","_yoy","_accel")) or (c.startswith(("relative_cpi_","real_retail_")) and c!="real_retail_level"))]
    macro_groups["m_both"]=macro_groups["m_level"]+macro_groups["m_trend"]
    macro_groups["m_interval"]=[f"macro_{s}_{key}" for s in PRIORITY for key in ("lag","interval") if f"macro_{s}_{key}" in eligible]
    macro_groups["m_focus"]=[f"macro_{s}_step" for s in CORE]
    for s in PRIORITY:
        macro_groups[f"m_step_{s}"]=[f"macro_{s}_step"]
    for c in step:
        panel["mc_"+c]=panel[c]*np.log1p(panel.g2_ml)
        panel["mh_"+c]=panel[c]*np.arcsinh(panel.g1_mean3/50)
    groups.update({k:base+v for k,v in macro_groups.items()})
    groups["m_int_capacity"]=groups["m_focus"]+["mc_macro_"+s+"_step" for s in CORE]
    groups["m_int_history"]=groups["m_focus"]+["mh_macro_"+s+"_step" for s in CORE]
    for columns in groups.values():
        for col in columns:
            assert panel[col].notna().all()
            if pd.api.types.is_numeric_dtype(panel[col]):
                assert np.isfinite(panel[col]).all()
    return groups


def classification(family):
    common=dict(n_estimators=60,max_depth=5,learning_rate=.07,random_state=SEED,n_jobs=2,reg_lambda=3)
    if family in ("logit","split_logit"):
        return LogisticRegression(C=.4,max_iter=400,random_state=SEED)
    if family=="lgb_class":
        return lgb.LGBMClassifier(**common,num_leaves=15,min_child_samples=35,verbosity=-1,
                                  deterministic=True,force_col_wise=True)
    if family=="xgb_class":
        return XGBClassifier(**common,tree_method="hist",min_child_weight=5,eval_metric="logloss")
    return CatBoostClassifier(iterations=60,depth=5,learning_rate=.07,l2_leaf_reg=3,random_seed=SEED,
                              thread_count=2,verbose=False,allow_writing_files=False)


def representation(family, columns):
    nums=[c for c in columns if c!="g2_vendor"]
    cats=[c for c in columns if c=="g2_vendor"]
    return ColumnTransformer([
        ("numeric", StandardScaler() if family in ("ridge","logit","split_logit") else "passthrough",nums),
        ("vendor",OneHotEncoder(handle_unknown="ignore",min_frequency=5,sparse_output=False),cats)])


def losses(train, objective):
    target=train.actual_rank
    if objective=="weight10":
        return 1+2*target.le(10).to_numpy(dtype=float)
    if objective=="weight20":
        return 1+target.le(20).to_numpy(dtype=float)
    if objective=="weightnear":
        return 1+train.th_ratio.between(.8,1.2).to_numpy(dtype=float)
    if objective=="weightentrant":
        return 1+2*(target.le(10)&~train.past_top).to_numpy(dtype=float)
    return np.ones(len(train))


def gains(train, objective):
    rank=train.actual_rank
    if objective=="binary":
        return rank.le(10).to_numpy(dtype=int)
    if objective=="grade20":
        return (21-rank).clip(0,20).fillna(0).to_numpy(dtype=int)
    if objective=="boundary":
        # ranks 1–7 share gain 9, 8–15 receive 8 through 1, others 0
        return (16-rank).clip(0,9).fillna(0).to_numpy(dtype=int)
    return s3.labels(train).to_numpy()


def fit_predict(family,objective,train,target,columns,origin):
    assert len(train)>0 and train.month.max()<origin
    assert target.month.eq(origin).all()
    rep=representation(family,columns)
    x=rep.fit_transform(train[columns]); z=rep.transform(target[columns])
    elapsed_start=perf_counter()
    fit_parts=[]
    if family=="split_logit":
        score=np.empty(len(target),dtype=float)
        for was_top in (False,True):
            t=train.past_top.eq(was_top).to_numpy()
            e=target.past_top.eq(was_top).to_numpy()
            y=train.actual_rank.le(10).to_numpy()[t]
            assert len(np.unique(y))==2
            m=classification(family).fit(x[t],y)
            if e.any(): score[e]=m.predict_proba(z[e])[:,1]
            fit_parts.append((was_top,m))
        return score,elapsed_start,rep,fit_parts
    if family in CLASSES:
        y=train.actual_rank.le(10).to_numpy()
        w=np.where(y, np.sqrt((~y).sum()/y.sum()),1) if objective=="sqrt_balance" else None
        m=classification(family).fit(x,y,sample_weight=w)
        prob=m.booster_.predict(z,num_threads=2) if family=="lgb_class" else m.predict_proba(z)[:,1]
        return prob,elapsed_start,rep,m
    m=model_for(family)
    w=losses(train,objective)
    if objective=="recent":
        age=pd.Period(origin,"M").ordinal-pd.PeriodIndex(train.month,freq="M").asi8
        w*=np.exp2(-(age-1)/12)
    if family=="lgb_rank":
        y=gains(train,objective)
        m.set_params(label_gain=list(range(max(20,int(y.max()))+1)))
        group=train.groupby("month",sort=False).size().tolist()
        assert sum(group)==len(x) and train.month.is_monotonic_increasing
        m.fit(x,y,group=group,sample_weight=w)
    else:
        m.fit(x,train.recorded_bottles,sample_weight=w)
    return (m.booster_.predict(z,num_threads=2) if family.startswith("lgb") else m.predict(z)),elapsed_start,rep,m


def definitions():
    configs=[]
    for family in ("ridge","lgb_reg","lgb_rank"):
        for group in ("D","core","stores","intensity","threshold","activity","extended",
                      "without_stores","without_intensity","without_threshold","without_activity",
                      "m_level","m_trend","m_both","m_interval","m_focus","m_int_capacity","m_int_history",
                      *[f"m_step_{s}" for s in PRIORITY]):
            configs.append((family,group,"standard",24))
    for family in CLASSES:
        configs.append((family,"extended","standard",24))
    for family in ("logit","lgb_class"):
        configs.append((family,"extended","sqrt_balance",24))
    configs += [("lgb_rank","extended",obj,24) for obj in ("binary","grade20","boundary")]
    configs += [("ridge","extended",obj,24) for obj in ("weight10","weight20","weightnear","weightentrant")]
    for family,group in (("ridge","extended"),("lgb_rank","extended"),("lgb_class","extended"),
                         ("lgb_reg","m_focus")):
        configs += [(family,group,"standard",36),(family,group,"standard","expanding"),(family,group,"recent","expanding")]
    return configs


def identifier(family,group,objective,window):
    return f"{family}/{group}/{objective}/{window}"


def score_rows(target, score, model, split, truth, old, duration, n_train, window):
    assert len(score)==len(target) and np.isfinite(score).all()
    ordered=s3.rank(target,score)
    actual=set(truth.head(10).item_no); top_old=set(old.head(10).item_no)
    true_entries=actual-top_old
    exits=top_old-actual
    top=set(ordered.head(10).item_no)
    pred_entries=top-top_old
    retained=actual&top_old
    entrant_ranks=ordered.set_index("item_no").predicted_rank.reindex(sorted(true_entries))
    near=set(truth.loc[truth["rank"].between(8,15),"item_no"])
    precision,ndcg=s3.evaluate(ordered,"lgb_rank")["precision"],s3.evaluate(ordered,"lgb_rank")["ndcg"]
    row=dict(month=target.month.iloc[0],model=model,split=split,window=window,candidates=len(target),
        training_rows=n_train,seconds=duration,precision=precision,ndcg=ndcg,hits=len(top&actual),
        entrants=len(true_entries),entrant_hits=len(top&true_entries),predicted_entrants=len(pred_entries),
        entrant_recall=len(top&true_entries)/len(true_entries) if true_entries else np.nan,
        entrant_precision=len(top&true_entries)/len(pred_entries) if pred_entries else np.nan,
        retained=len(retained),retained_hits=len(top&retained),retention_recall=len(top&retained)/len(retained) if retained else np.nan,
        exits=len(exits),exits_identified=len(exits-top),exit_recall=len(exits-top)/len(exits) if exits else np.nan,
        entrant_observed_mean_rank=entrant_ranks.mean(),entrant_missing=int(entrant_ranks.isna().sum()),
        entrant_mean_rank_with_penalty=entrant_ranks.fillna(len(target)+1).mean(),
        entrants_top15=int(entrant_ranks.le(15).sum()),entrants_top20=int(entrant_ranks.le(20).sum()),
        entrant_top15_coverage=entrant_ranks.le(15).sum()/len(true_entries) if true_entries else np.nan,
        entrant_top20_coverage=entrant_ranks.le(20).sum()/len(true_entries) if true_entries else np.nan,
        near_truth_count=len(near),near_truth_top15_hits=len(near&set(ordered.head(15).item_no)),
        covered=len(set(target.item_no)&actual),status="ok")
    cols=["item_no","predicted_rank","score","actual_rank","recorded_bottles","past_top"]
    return row,ordered[cols].assign(month=row["month"],model=model,split=split)


def split_for(origin):
    return "validation" if origin.startswith("2025") else "exploratory"


def ranking_vectors(target, methods, combination):
    vectors=[]
    for method in methods:
        score=combination[method].reindex(target.item_no).to_numpy()
        assert np.isfinite(score).all()
        rank=s3.rank(target,score).set_index("item_no").predicted_rank.reindex(target.item_no).to_numpy()
        vectors.append(rank)
    return -np.mean(vectors,axis=0)


def ensembles():
    ridge=identifier("ridge","D","standard",24)
    rank=identifier("lgb_rank","D","standard",24)
    reg=identifier("lgb_reg","D","standard",24)
    classifier=identifier("lgb_class","extended","standard",24)
    split=identifier("split_logit","extended","standard",24)
    return {"ewm_ridge":("ewm",ridge),"ewm_rank":("ewm",rank),"mean3_rank":("mean3",rank),
            "ridge_rank":(ridge,rank),"reg_class":(reg,classifier),"reg_split":(reg,split),
            "ewm_ridge_rank":("ewm",ridge,rank)}


def shortlist_models(panel, state, group, months):
    """Use OOF first-stage rows only, then re-rank the highest 30."""
    results={}
    for month in months:
        target=panel[panel.month.eq(month)]
        train=panel[panel.month.lt(month)]
        if train.month.nunique()<12: continue
        if len(train.month.unique())>24:
            train=train_slice(panel,month,24)
        score,_,_,_=fit_predict("lgb_reg","standard",train,target,group,month)
        order=s3.rank(target,score)
        results[month]=order.assign(stage1_score=order.score,stage1_rank=order.predicted_rank)
        state[month]=train.month.max()
    return results


def shortlist_rerank(month, history, stage_train, columns):
    months=[m for m in sorted(history) if m<month and m>=str(pd.Period(month,"M")-24)]
    assert months and all(stage_train[m]<m for m in months+[month])
    train=pd.concat([history[m].head(30) for m in months],ignore_index=True)
    candidate=history[month].head(30)
    predictors=columns+["stage1_score","stage1_rank"]
    score,_,_,_=fit_predict("lgb_rank","standard",train,candidate,predictors,month)
    sorted_candidate=s3.rank(candidate,score)
    target=history[month]
    remaining=target.loc[~target.item_no.isin(candidate.item_no),"item_no"]
    item_order=pd.Index([*sorted_candidate.item_no,*remaining])
    rank=pd.Series(-np.arange(len(item_order),dtype=float),index=item_order).reindex(target.item_no)
    return target,rank.to_numpy(),len(train),len(months)


def experiments(panel, full, groups, out, cache):
    months=sorted(panel.month.unique())
    origins=[m for m in months if m>="2025-01"]
    truth={m:f.sort_values("rank") for m,f in full.groupby("month")}
    histories={}; records=[]; saved=[]; calibration=[]
    scores_by_month={m:{} for m in origins}
    def save_result(target,score,name,elapsed,count,window,probability=False):
        m=target.month.iloc[0]
        row,detail=score_rows(target,score,name,split_for(m),truth[m],truth[str(pd.Period(m,"M")-1)],elapsed,count,window)
        if probability:
            y=target.actual_rank.le(10).to_numpy()
            row["brier"]=np.mean((y-score)**2)
            row["log_loss"]=-np.mean(y*np.log(np.clip(score,1e-9,1))+(~y)*np.log(np.clip(1-score,1e-9,1)))
            bins=pd.cut(score,[-np.inf,.01,.025,.05,.10,.2,.4,.6,.8,np.inf],include_lowest=True)
            cal=pd.DataFrame(dict(bucket=bins,probability=score,truth=y))
            calibration.append(cal.groupby("bucket",observed=True).agg(n=("truth","size"),
                total_score=("probability","sum"),events=("truth","sum")).reset_index().assign(model=name,month=m,split=split_for(m)))
        records.append(row); saved.append(detail)
        scores_by_month[m][name]=pd.Series(score,index=target.item_no)
    def snapshot():
        csv(pd.DataFrame(records),out,"monthly_experiment_metrics")
    for group,f in panel[panel.month.isin(origins)].groupby("month"):
        for family,field in (("ewm","base_ewm"),("mean3","g1_mean3"),("weighted6","base_weight6")):
            save_result(f,f[field].to_numpy(),family,0,0,"none")
    configs=[]
    for family,group,objective,window in definitions():
        name=identifier(family,group,objective,window)
        columns=groups[group]
        model=classification(family) if family in CLASSES else model_for(family)
        configs.append(dict(model=name,family=family,group=group,objective=objective,window=window,seed=SEED,
            columns=";".join(columns),parameters=json.dumps(model.get_params(),default=str)))
        print(name,flush=True)
        for origin in origins:
            target=panel[panel.month.eq(origin)]
            train=train_slice(panel,origin,window)
            if train is None:
                records.append(dict(month=origin,model=name,split=split_for(origin),window=window,
                                    status="unavailable",reason="complete fixed window unavailable"))
                continue
            try:
                start=perf_counter()
                score,_,_,_=fit_predict(family,objective,train,target,columns,origin)
                save_result(target,score,name,perf_counter()-start,len(train),window,family in CLASSES)
            except Exception as ex:
                records.append(dict(month=origin,model=name,split=split_for(origin),window=window,
                                    status="failed",reason=f"{type(ex).__name__}: {ex}"))
        snapshot()
    csv(pd.DataFrame(configs),out,"experiment_configurations")
    history=shortlist_models(panel,histories,groups["D"],months)
    for origin in origins:
        for name,keys in ensembles().items():
            target=panel[panel.month.eq(origin)]
            start=perf_counter()
            vectors=scores_by_month[origin]
            if not set(keys)<=set(vectors):
                records.append(dict(month=origin,model=name,split=split_for(origin),status="unavailable",reason="constituent missing"))
                continue
            score=ranking_vectors(target,keys,vectors)
            save_result(target,score,name,perf_counter()-start,0,"ensemble")
        start=perf_counter()
        target,score,n_train,months_available=shortlist_rerank(origin,history,histories,groups["D"])
        save_result(target,score,"two_stage",perf_counter()-start,n_train,f"OOF_{months_available}")
    snapshot()
    csv(pd.DataFrame([dict(month=m,train_last=last) for m,last in histories.items()]),out,"two_stage_oof_cutoffs")
    cals=pd.concat(calibration,ignore_index=True)
    csv(cals,out,"classification_calibration_bins")
    with duckdb.connect() as c:
        c.register("rankings",pd.concat(saved,ignore_index=True))
        c.execute("COPY rankings TO ? (FORMAT parquet, COMPRESSION ZSTD)",[str(cache)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("panel","output","cache"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    with duckdb.connect() as c:
        panel=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
    truth=pd.read_csv(a.output/"full_category_item_ranks.csv",dtype={"item_no":str})
    identity=truth[truth["rank"].le(10)].copy()
    identity["month"]=(pd.PeriodIndex(identity.month,freq="M")+1).astype(str)
    panel=panel.merge(identity[["month","item_no"]].assign(past_top=True),on=["month","item_no"],how="left",validate="1:1")
    panel["past_top"]=panel.past_top.eq(True)
    assert panel.past_top.eq(panel.state_last_top.eq(1)).all()
    observed=panel[panel.actual_rank.notna()]
    checks=observed.merge(truth,on=["item_no","month"],validate="1:1")
    assert len(checks)==len(observed) and checks.actual_rank.eq(checks["rank"]).all()
    macro=pd.read_csv(a.output/"macro_trend_features.csv")
    panel=panel.merge(macro,on="month",validate="many_to_one")
    groups=registry(panel,macro,pd.read_csv(a.output/"macro_trend_quality.csv"))
    with threadpool_limits(limits=2):
        experiments(panel,truth,groups,a.output,a.cache)


if __name__=="__main__":
    main()
