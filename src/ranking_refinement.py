"""Historical rank baselines and exact-position metrics on unchanged candidates."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import stage3 as s3
from .config import ROOT
from .deepening_december import check_frozen
from .deepening_models import fit_predict, ranking_vectors, representation, split_for
from .stage3_data import LOCAL
from .system_study_data import csv
from .system_study_models import choose_columns, train_slice

STATES={
    "int_each":"int_defined","int_median":"int_defined","int_sd":"int_defined",
    "int_top_one":"int_defined","int_top_five":"int_defined","int_hhi":"int_defined",
    "int_large_share":"int_line_defined","int_order_average":"int_line_defined",
    "store_overlap":"store_overlap_defined","int_hhi_change":"int_hhi_change_defined",
}
ARCHIVED={
    "ewm":"qty_ewm","mean3":"qty_mean3","weighted6":"qty_weighted6",
    "ridge/core/standard/24":"ridge_core","ridge/intensity/standard/24":"ridge_intensity",
    "lgb_rank/stores/standard/expanding":"rank_stores_expanding",
    "lgb_rank/extended/standard/24":"rank_extended",
    "lgb_rank/without_activity/standard/24":"rank_without_activity",
    "ewm_rank":"ewm_rank","two_stage":"two_stage",
}
RANK_RECIPES={
    "last":(1,"last"), "mean3":(3,"mean"),"mean6":(6,"mean"),"mean12":(12,"mean"),
    "median3":(3,"median"),"median6":(6,"median"),"weighted6":(6,"linear"),
    "ewm":(12,"exponential"),"year":(12,"year"),
}
PAIR={"mean3":"qty_mean3","mean6":"qty_mean6","weighted6":"qty_weighted6","ewm":"qty_ewm","year":"qty_year"}
METRIC_COLS=("precision","ndcg","exact_rate","leader_hit","top3_members","top5_members","exact_top3",
    "within1","within2","common_rank_mae","full_rank_mae","capped_rank_mae","spearman_common","entrant_hits",
    "retained_hits","exits_identified","net_hits_vs_last")


def rank_inputs(history, origin, items):
    m=pd.Period(origin,"M")
    dates=pd.period_range(m-12,m-1,freq="M").astype(str)
    month_sizes=history.groupby("month").size().reindex(dates)
    assert month_sizes.notna().all()
    idx=pd.MultiIndex.from_product([dates,items],names=["month","item_no"])
    true=history.set_index(["month","item_no"])["rank"].reindex(idx).to_numpy().reshape(12,-1).T
    total=month_sizes.to_numpy()[None,:]
    missing=np.isnan(true)
    score=np.where(missing,0,(total-true+1)/total)
    penalty=np.where(missing,total+1,true)
    return score, penalty, missing, true, int(total.min()),int(total.max())


def aggregate(x, method, size):
    x=x[:,-size:]
    if method=="last": return x[:,-1]
    if method=="year": return x[:,0]
    if method=="mean": return x.mean(axis=1)
    if method=="median": return np.median(x,axis=1)
    if method=="linear":
        w=np.arange(1,size+1); return x@w/w.sum()
    if method=="exponential": return pd.DataFrame(x.T).ewm(halflife=3,adjust=False).mean().iloc[-1].to_numpy()
    raise ValueError(method)


def evaluate(prediction, truth, previous, n_candidates):
    """Evaluate full-candidate ranks or an archived union containing required rows."""
    truth=truth[truth["rank"].le(10)].sort_values("rank")
    predicted=prediction.set_index("item_no").predicted_rank.sort_values()
    assert predicted.index.is_unique and len(truth)==10 and predicted.le(10).sum()==10
    assert not predicted.dropna().duplicated().any()
    aligned=predicted.reindex(truth.item_no)
    observed=aligned.notna().to_numpy()
    values=aligned.fillna(n_candidates+1).to_numpy(dtype=float)
    assert (values>=1).all()
    actual=truth["rank"].to_numpy(dtype=float)
    absolute=np.abs(values-actual)
    matches=values<=10
    top=set(predicted[predicted.le(10)].index)
    true=set(truth.item_no)
    old=set(previous.loc[previous["rank"].le(10),"item_no"])
    retained=true&old
    entrants=true-old
    exits=old-true
    projected=top-old
    entrant_mask=truth.item_no.isin(entrants).to_numpy()
    hits=int(matches.sum())
    assert hits==len(top&retained)+len(top&entrants)
    gains=np.where(matches,11-actual,0)
    discount=np.zeros(10)
    discount[matches]=1/np.log2(1+values[matches])
    rho=spearmanr(actual[matches],values[matches]).statistic if hits>=3 else np.nan
    return dict(hits=hits,precision=hits/10,ndcg=float(gains@discount/s3.IDCG),
        exact_hits=int((absolute==0).sum()),exact_rate=(absolute==0).mean(),leader_hit=int(values[0]==1),
        top3_members=(values[:3]<=3).mean(),top5_members=(values[:5]<=5).mean(),exact_top3=(absolute[:3]==0).mean(),
        within1=(absolute<=1).mean(),within2=(absolute<=2).mean(),
        common_count=hits,common_rank_mae=absolute[matches].mean() if hits else np.nan,full_rank_mae=absolute.mean(),
        capped_rank_mae=np.abs(np.minimum(values,11)-actual).mean(),spearman_common=rho,
        absent_candidates=int((~observed).sum()),n_candidates=n_candidates,missing_rank_penalty=n_candidates+1,
        retained=len(retained),retained_hits=len(top&retained),retention_recall=len(top&retained)/len(retained) if retained else np.nan,
        entrants=len(entrants),entrant_hits=len(top&entrants),entrant_recall=len(top&entrants)/len(entrants) if entrants else np.nan,
        predicted_entrants=len(projected),entrant_precision=len(top&entrants)/len(projected) if projected else np.nan,
        entrant_mean_rank=values[entrant_mask].mean() if entrants else np.nan,
        entrant_rank_top15=int((values[entrant_mask]<=15).sum()),entrant_rank_top20=int((values[entrant_mask]<=20).sum()),
        entrant_missing=int((~observed&entrant_mask).sum()),exits=len(exits),exits_identified=len(exits-top),
        exit_recall=len(exits-top)/len(exits) if exits else np.nan,net_hits_vs_last=hits-len(retained))


def state_audit(panel, output):
    old=pd.read_csv(ROOT/"outputs/forecast_deepening/extended_feature_quality.csv").set_index("feature")
    records=[]
    for field in old.index:
        v=panel[field]
        state=STATES.get(field,"")
        defined=panel[state].eq(1) if state else pd.Series(True,index=panel.index)
        assert v.notna().all() and np.isfinite(v).all()
        assert set(panel[state].unique())<={0,1} if state else True
        assert v[~defined].eq(0).all() and (~defined).sum()==old.loc[field,"undefined_state"]
        zeros=defined&v.eq(0)
        true_zero_flow=field in ("store_lag1","store_lag2","store_average3","store_average6","store_recent_union",
                                  "int_positive","int_lines","store_category_coverage")
        records.append(dict(feature=field,rows=len(v),defined_rows=defined.sum(),defined_rate=defined.mean(),
              undefined_rows=(~defined).sum(),undefined_rate=(~defined).mean(),indicator=state,
              undefined_encoded_as=0 if state else np.nan,recorded_or_derived_zero=int(zeros.sum()),
              natural_no_positive_flow_zero=int(zeros.sum()) if true_zero_flow else 0,
              mean_defined=v[defined].mean(),median_defined=v[defined].median(),independent_of_zero_coding=not state,
              input_min=v.min(),input_max=v.max(),input_numeric_missing=0,mechanism="model state" if state else
              ("status flag" if field.endswith("_defined") else "aggregate or derived")))
    csv(pd.DataFrame(records),output,"undefined_state_audit")


def model_state_inputs(panel, groups, output):
    rows=[]
    for month,target in panel[panel.month.ge("2025-01")].groupby("month"):
        train=train_slice(panel,month,24)
        for family,columns in groups.items():
            transform=representation(family,columns)
            transform.fit(train[columns])
            model_input=transform.transform(target[columns])
            numeric=[k for k in columns if k!="g2_vendor"]
            for feature,tag in STATES.items():
                if feature not in columns:
                    continue
                assert tag in columns
                absent=target[tag].eq(0).to_numpy()
                if not absent.any():
                    continue
                x=model_input[absent,numeric.index(feature)]
                y=model_input[absent,numeric.index(tag)]
                assert np.isfinite(x).all() and np.isfinite(y).all()
                rows.append(dict(month=month,family=family,feature=feature,indicator=tag,rows=absent.sum(),
                     raw_undefined_value=0,transformed_feature_min=x.min(),transformed_feature_max=x.max(),
                     transformed_indicator_min=y.min(),transformed_indicator_max=y.max(),
                     preprocessor_fit_last_month=train.month.max()))
    csv(pd.DataFrame(rows),output,"transformed_state_audit")


def definitions(output):
    rows=[]
    for method,(width,op) in RANK_RECIPES.items():
        for rule in ("A","B"):
            rows.append(dict(model=f"rank_{rule}_{method}",rule=rule,operation=op,calendar_months=width,
                scored_months="t-12 only" if op=="year" else f"t-{width} through t-1",
                score="(N-r+1)/N; absent zero points" if rule=="A" else "negative aggregate of actual rank; absent N+1",
                exponential_half_life=3 if op=="exponential" else np.nan,
                tie_order="previous actual rank, then item ID",
                quantity_comparator=PAIR.get(method,"")))
    for width in (3,6):
        rows.append(dict(model=f"rank_top10_frequency{width}",rule="actual top10 occurrence",
            operation="fixed denominator frequency",calendar_months=width,scored_months=f"t-{width} through t-1",
            score=f"count of full-category top10 ranks / {width}",tie_order="previous rank, then item ID"))
    csv(pd.DataFrame(rows),output,"historical_rank_baseline_definitions")


def selected_deep_cache(file, month):
    with duckdb.connect() as c:
        return c.execute("""SELECT model,item_no,predicted_rank FROM read_parquet(?)
              WHERE month=? AND model IN (SELECT unnest(?))""",[str(file),month,list(ARCHIVED)]).df()


def run(args):
    progress=args.output
    progress.mkdir(exist_ok=True,parents=True)
    definitions(progress)
    history=pd.read_csv(ROOT/"outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    with duckdb.connect() as c:
        panel=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(args.panel)]).df()
        vintage=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(LOCAL/"panel_v3.parquet")]).df()
    panel["past_top"]=panel.state_last_top.eq(1)
    state_audit(panel,progress)
    by_month={m:h.sort_values("rank") for m,h in history.groupby("month")}
    rows=[]; usages=[]; rankings=[]
    new_cols=choose_columns(panel,"D")
    groups={
        "ridge":new_cols+[c for c in panel if c.startswith("int_")],
        "lgb_rank":new_cols+[c for c in panel if c.startswith(("store_","int_","th_","state_"))],
    }
    model_state_inputs(panel,groups,progress)
    exclude=set(STATES)|set(STATES.values())
    def review(month,name,pred,n,source):
        truth=by_month[month]
        previous=by_month[str(pd.Period(month,"M")-1)]
        assert pred.predicted_rank.notna().all()
        row=evaluate(pred,truth,previous,n)
        rows.append(dict(month=month,split="official_november" if month=="2026-11" else split_for(month),
                         model=name,source=source,**row))
        common=set(truth.loc[truth["rank"].le(10),"item_no"])
        keep=pred[pred.predicted_rank.le(10)|pred.item_no.isin(common)].copy()
        if not set(keep.item_no)>=common:
            absent=sorted(common-set(keep.item_no))
            keep=pd.concat([keep,pd.DataFrame(dict(item_no=absent,predicted_rank=np.nan))],ignore_index=True)
        keep=keep.merge(truth[["item_no","rank"]],on="item_no",how="left",validate="1:1")
        keep["entered_actual"]=keep["rank"].le(10)&~keep.item_no.isin(previous.head(10).item_no)
        rankings.append(keep.assign(month=month,model=name))
    for month,f in panel[panel.month.ge("2025-01")].groupby("month"):
        print(month,flush=True)
        n=len(f)
        selected=selected_deep_cache(args.rankings,month)
        assert selected.groupby("model").size().reindex(ARCHIVED).eq(n).all()
        assert set(selected.item_no)==set(f.item_no)
        groups_in_cache={}
        for model,pred in selected.groupby("model"):
            rows_only=pred[["item_no","predicted_rank"]]
            review(month,ARCHIVED[model],rows_only,n,"existing full candidate rankings ae7411e")
            groups_in_cache[ARCHIVED[model]]=-rows_only.set_index("item_no").predicted_rank
        f=f.copy()
        score,penalty,missing,true,lowest,highest=rank_inputs(history,month,f.item_no)
        old=vintage[vintage.month.eq(month)].sort_values("item_no")
        assert set(old.item_no)==set(f.item_no)
        column=old.base_last.to_numpy()
        review(month,"last_month",s3.rank(old,column)[["item_no","predicted_rank"]],n,"original prior full-category rank")
        train=train_slice(vintage,month,24)
        scores,_,_=s3.fit_score("ridge",train,old)
        review(month,"ridge_frozen_recipe",s3.rank(old,scores)[["item_no","predicted_rank"]],n,"necessary rerun of original 24-month Ridge")
        new_vectors={}
        for method,(width,operation) in RANK_RECIPES.items():
            for rule,matrix,direction in (("A",score,1),("B",penalty,-1)):
                name=f"rank_{rule}_{method}"
                pred=s3.rank(f,direction*aggregate(matrix,operation,width))
                review(month,name,pred[["item_no","predicted_rank"]],n,"ranked complete historical category")
                new_vectors[name]=-pred.set_index("item_no").predicted_rank
                cells=missing[:,0:1] if operation=="year" else missing[:,-width:]
                usages.append(dict(month=month,model=name,candidates=n,history_cells=cells.size,
                                   unranked_cells=int(cells.sum()),unranked_rate=cells.mean(),penalty_cells=int(cells.sum()) if rule=="B" else 0,
                                   rows_with_unranked=int(cells.any(axis=1).sum()),
                                   historical_month_min_items=lowest,historical_month_max_items=highest))
        for w in (3,6):
            pred=s3.rank(f,(true[:,-w:]<=10).mean(axis=1))
            review(month,f"rank_top10_frequency{w}",pred[["item_no","predicted_rank"]],n,"historical full-category frequency")
        for method,field in (("qty_mean6","g1_mean6"),("qty_year","base_year")):
            pred=s3.rank(f,f[field])
            review(month,method,pred[["item_no","predicted_rank"]],n,"recomputed existing quantity baseline")
        combos={
            "blend_qty3_rank3":("qty_mean3","rank_A_mean3"),
            "blend_qtyewm_rankewm":("qty_ewm","rank_A_ewm"),
            "blend_rankewm_lambda":("rank_A_ewm","lambda"),
        }
        a=selected_deep_run_rank_d(args.rankings,month)
        if len(a)!=n: raise ValueError("Archived D LambdaRank absent")
        vectors={**groups_in_cache,**new_vectors,"lambda":-a.set_index("item_no").predicted_rank}
        for name,members in combos.items():
            pred=s3.rank(f,ranking_vectors(f,members,vectors))
            review(month,name,pred[["item_no","predicted_rank"]],n,"prespecified equal rank average")
        for family,cols in groups.items():
            train=train_slice(panel,month,24)
            for variant,fields in (("no_undefined",[c for c in cols if c not in exclude]),
                                   ("natural_counts",new_cols+[c for c in cols if (
                                      c.startswith("store_") and c not in exclude) or c in ("int_positive","int_lines")])):
                values,_,_,_=fit_predict(family,"standard",train,f,fields,month)
                pred=s3.rank(f,values)
                review(month,f"{family}_{variant}",pred[["item_no","predicted_rank"]],n,"targeted no-state matched ablation")
    v=ROOT/"outputs/official_validation_2026_11"
    a=pd.read_csv(v/"prediction_vs_actual.csv",dtype={"item_no":str})
    freeze=pd.read_csv(ROOT/"outputs/stage3/official_2026_11/prediction_all_2026_11.csv",dtype={"item_no":str})
    truth_nov=by_month["2026-11"].head(10)
    actual=pd.read_csv(v/"actual_top10_2026_11.csv",dtype={"item_no":str})
    assert truth_nov.item_no.tolist()==actual.sort_values("actual_rank").item_no.tolist()
    review("2026-11","frozen_ridge",freeze[["item_no","predicted_rank"]],len(freeze),"official frozen full candidates")
    for method,f in a[a.model.ne("frozen_ridge")].groupby("model"):
        review("2026-11",{"mean3":"qty_mean3","weighted6":"qty_weighted6"}.get(method,method),
               f.loc[f.predicted_rank.notna(),["item_no","predicted_rank"]],len(freeze),"archived official result comparison")
    monthly=pd.DataFrame(rows)
    previous=pd.read_csv(v/"metrics.csv").replace({"model":{"mean3":"qty_mean3","weighted6":"qty_weighted6"}})
    same=monthly[monthly.split.eq("official_november")].merge(previous,on="model",suffixes=("","_official"))
    assert len(same)==4 and np.allclose(same.ndcg,same.ndcg_official) and same.hits.eq(same.hits_official).all()
    frozen_baselines=pd.read_csv(ROOT/"outputs/stage3/monthly_metrics.csv",dtype={"window":str})
    old_ridge=frozen_baselines[frozen_baselines.model.eq("ridge")&frozen_baselines.window.eq("24")&
                                frozen_baselines.variant.eq("full")&frozen_baselines.split.isin(("validation","test"))]
    replay=monthly[monthly.model.eq("ridge_frozen_recipe")].merge(old_ridge,on="month",suffixes=("","_archived"),
                                                                 validate="1:1")
    assert len(replay)==22 and np.allclose(replay.ndcg,replay.ndcg_archived) and replay.hits.eq(replay.hits_archived).all()
    csv(monthly,progress,"monthly_ranking_metrics")
    csv(pd.DataFrame(usages),progress,"rank_state_usage")
    csv(pd.concat(rankings,ignore_index=True),progress,"rank_position_evidence")
    csv(check_frozen(),progress,"november_freeze_verification")


def selected_deep_run_rank_d(file, month):
    with duckdb.connect() as c:
        return c.execute("""SELECT item_no,predicted_rank FROM read_parquet(?)
              WHERE month=? AND model='lgb_rank/D/standard/24'""",[str(file),month]).df()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("panel","rankings","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):run(a)


if __name__=="__main__":
    main()
