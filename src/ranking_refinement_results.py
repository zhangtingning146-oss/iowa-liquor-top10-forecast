"""Summarize refinement ranks, contrasts, and evidence without refitting."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import stage3 as s3
from .config import ROOT
from .ranking_refinement import METRIC_COLS,PAIR,rank_inputs,aggregate
from .system_study_data import csv

FINAL=("qty_ewm","qty_mean3","qty_weighted6","last_month","rank_A_mean3","ewm_rank",
       "ridge_natural_counts","rank_stores_expanding","ridge_core","ridge_intensity",
       "rank_extended","lgb_rank_no_undefined","rank_without_activity","two_stage","ridge_frozen_recipe","frozen_ridge")


def contrasts(frame, specifications):
    rng=np.random.default_rng(42)
    rows=[]; monthly=[]
    for split,group in frame[frame.split.ne("official_november")].groupby("split"):
        for a,b,kind in specifications:
            x=group[group.model.eq(a)].set_index("month")
            y=group[group.model.eq(b)].set_index("month")
            if not len(x) or not len(y): continue
            assert set(x.index)==set(y.index)
            for metric in ("precision","ndcg","exact_rate","full_rank_mae","capped_rank_mae","entrant_hits"):
                d=(x[metric]-y[metric]).sort_index().dropna().to_numpy()
                n=len(d)
                d[np.abs(d)<1e-12]=0
                better=d if "mae" not in metric else -d
                samples=(rng.integers(n,size=(2500,(n+1)//2,1))+np.arange(2))%n
                dist=d[samples.reshape(2500,-1)[:,:n]].mean(axis=1)
                rows.append(dict(split=split,model=a,reference=b,contrast=kind,metric=metric,months=n,delta=d.mean(),
                  lower=np.quantile(dist,.025),upper=np.quantile(dist,.975),
                  wins=(better>0).sum(),ties=(better==0).sum(),losses=(better<0).sum()))
                for month,v in zip(sorted(x.index),d,strict=True):
                    monthly.append(dict(split=split,month=month,model=a,reference=b,contrast=kind,metric=metric,delta=v))
    return pd.DataFrame(rows),pd.DataFrame(monthly)


def case_studies(out, monthly, panel_path):
    deep=ROOT/"outputs/forecast_deepening"
    prior=pd.read_csv(deep/"full_category_item_ranks.csv",dtype={"item_no":str})
    cases=pd.read_csv(deep/"entrant_case_analysis.csv",dtype={"item_no":str})
    evaluation=set(monthly.loc[monthly.split.ne("official_november"),"month"])
    entrant=cases[cases.kind.eq("entrant") & cases.month.isin(evaluation)]
    big=entrant[(entrant.max_order_share>=.25)&entrant.month.lt("2026-10")].sort_values("max_order_share",ascending=False).iloc[0]
    x=entrant[entrant.rank_1.between(11,30) & (entrant.qty_3<entrant.qty_2) & (entrant.qty_2<entrant.qty_1)]
    growing=x.sort_values("gain_vs_1",ascending=False).iloc[0]
    stable=cases[cases.month.isin(evaluation)&cases[["rank_1","rank_2","rank_3"]].notna().all(axis=1)].copy()
    cv=stable[["qty_1","qty_2","qty_3"]].std(axis=1)/stable[["qty_1","qty_2","qty_3"]].mean(axis=1)
    rank_sd=stable[["rank_1","rank_2","rank_3"]].std(axis=1)
    item=stable.assign(qty_cv=cv)[rank_sd.le(1)].sort_values("qty_cv",ascending=False).iloc[0]
    market=prior.groupby("month").qty.sum()
    movement=market.pct_change(fill_method=None)
    scale=movement[movement.index.isin(evaluation)].abs().idxmax()
    threshold=pd.read_csv(deep/"competitive_threshold_monthly.csv")
    near=threshold[threshold.month.isin(evaluation)].sort_values(["rank10_11_gap","month"]).iloc[0]
    with duckdb.connect() as c:
        panel=c.execute("SELECT * FROM read_parquet(?) WHERE month>=? ORDER BY month,item_no",[str(panel_path),"2025-01"]).df()
    def case(name, month, item_no, context, scoring_month=None):
        evaluation_month=scoring_month or month
        models=("rank_A_mean3","rank_B_mean3","qty_mean3","qty_ewm","rank_A_ewm")
        ref=monthly[monthly.month.eq(evaluation_month)].set_index("model")
        row=dict(case=name,observation_month=month,forecast_month=evaluation_month,item_no=item_no,facts=context,
                 **{f"{m}_month_ndcg":ref.loc[m,"ndcg"] for m in models})
        if not item_no: return row
        target=panel[panel.month.eq(evaluation_month)]
        a,b,_,_,_,_=rank_inputs(prior,evaluation_month,target.item_no)
        recipes=(aggregate(a,"mean",3),-aggregate(b,"mean",3),target.g1_mean3,target.base_ewm,aggregate(a,"exponential",12))
        for model,score in zip(models,recipes,strict=True):
            ranked=s3.rank(target,score).set_index("item_no").predicted_rank
            row[f"{model}_forecast_position"]=ranked.get(item_no,np.nan)
        return row
    notes=[]
    next_month=str(pd.Period(big.month,"M")+1)
    notes.append(case("concentrated line",big.month,big.item_no,
                      f"{big.item_name}; {big.qty:g} net bottles; largest line {big.max_order_bottles:g} bottles / {big.max_order_share:.1%} of positive flow; {big.stores} stores",next_month))
    notes.append(case("rising near boundary",growing.month,growing.item_no,
                      f"{growing.item_name}; prior 3,2,1 months {growing.qty_3:g}/{growing.qty_2:g}/{growing.qty_1:g} bottles; previous rank {growing.rank_1:g}; actual rank {growing['rank']:g}"))
    notes.append(case("stable ranks, volatile demand",item.month,item.item_no,
                      f"{item.item_name}; prior 3,2,1 ranks {item.rank_3:g}/{item.rank_2:g}/{item.rank_1:g}; bottles {item.qty_3:g}/{item.qty_2:g}/{item.qty_1:g}"))
    notes.append(case("whole category change",scale,"",
                      f"Full-category net bottles changed {movement.loc[scale]:+.1%}; {market.loc[scale]:g} bottles this month",str(pd.Period(scale,"M")+1)))
    for row in prior[(prior.month==near.month)&prior["rank"].isin([10,11])].itertuples():
        notes.append(case("tight rank-10 boundary",near.month,row.item_no,
                          f"actual rank {row.rank}; net bottles {row.qty:g}; ranks 10 and 11 were {near.rank10_11_gap:g} bottles apart"))
    csv(pd.DataFrame(notes),out,"historical_rank_cases")


def run(out,panel):
    m=pd.read_csv(out/"monthly_ranking_metrics.csv")
    assert not m.duplicated(["month","model"]).any()
    sums=["hits","exact_hits","common_count","retained","retained_hits","entrants","entrant_hits",
          "predicted_entrants","exits","exits_identified","entrant_rank_top15","entrant_rank_top20","entrant_missing"]
    sums=list(dict.fromkeys(sums))
    result=m.groupby(["split","model"]).agg(months=("month","size"),**{k:(k,"mean") for k in METRIC_COLS if k not in sums},
                 **{k:(k,"sum") for k in sums},mean_entrant_rank=("entrant_mean_rank","mean"),
                 min_ndcg=("ndcg","min"),months_with_spearman=("spearman_common","count")).reset_index()
    result["entrant_recall"]=result.entrant_hits/result.entrants
    result["entrant_precision"]=result.entrant_hits/result.predicted_entrants
    result["retention_recall"]=result.retained_hits/result.retained
    result["exit_recall"]=result.exits_identified/result.exits
    result=result.sort_values(["split","ndcg","precision"],ascending=[True,False,False])
    csv(result,out,"all_ranking_model_comparison")
    cols=["split","model","months","exact_hits","exact_rate","leader_hit","top3_members","top5_members","exact_top3","within1","within2"]
    csv(result[cols],out,"exact_rank_accuracy")
    csv(result[["split","model","months","common_count","common_rank_mae","full_rank_mae","capped_rank_mae","spearman_common","months_with_spearman"]],
        out,"rank_error_comparison")
    csv(m[["split","month","model","hits","retained_hits","retained","retention_recall","entrants","entrant_hits",
            "predicted_entrants","entrant_recall","entrant_precision","exits","exits_identified","exit_recall","entrant_mean_rank",
            "entrant_rank_top15","entrant_rank_top20","entrant_missing","net_hits_vs_last"]],
        out,"hit_composition")
    comparisons=[(f"rank_{r}_{k}",v,"rank versus quantity") for k,v in PAIR.items() for r in "AB"]
    comparisons += [(f"rank_A_{k}",f"rank_B_{k}","normalized versus raw")
                    for k in ("last","mean3","mean6","mean12","median3","median6","weighted6","ewm","year")]
    comparisons += [(a,b,"strong or persistence baseline") for a in FINAL if a not in ("qty_ewm","last_month","frozen_ridge")
                    for b in ("qty_ewm","last_month")]
    comparisons += [(a,b,"remove undefined fields") for a,b in
                    (("ridge_no_undefined","ridge_intensity"),("ridge_natural_counts","ridge_intensity"),
                     ("lgb_rank_no_undefined","rank_extended"),("lgb_rank_natural_counts","rank_extended"))]
    pair,delta=contrasts(m,comparisons)
    csv(pair[pair.contrast.isin(["rank versus quantity","normalized versus raw"])],out,"historical_rank_baseline_comparison")
    csv(pair[pair.contrast.eq("remove undefined fields")],out,"undefined_feature_ablation")
    csv(pair,out,"paired_metric_intervals")
    csv(delta,out,"monthly_paired_deltas")
    csv(result[result.model.isin(FINAL)],out,"final_candidate_comparison")
    source=ROOT/"outputs/forecast_deepening"
    choices=pd.read_csv(source/"model_selection_evidence.csv")
    v=choices[(choices.split=="exploratory")&(choices.pool=="all")]
    assert v.selected_model.nunique()==1
    sys=pd.read_csv(source/"all_model_comparison.csv")
    dev=sys[sys.split.eq("validation")&sys.months.eq(12)]
    rank=dev[dev.model.str.startswith("ridge/")].sort_values(["ndcg","precision"],ascending=False).iloc[0]
    after=sys[sys.split.eq("exploratory")&sys.months.eq(10)].sort_values(["ndcg","precision"],ascending=False).iloc[0]
    all_name=v.selected_model.iloc[0]
    all_row=dev[dev.model.eq(all_name)].iloc[0]
    evidence=[dict(decision="2025 full previous search winner",model=all_name,months=12,ndcg=all_row.ndcg,precision=all_row.precision),
              dict(decision="2025 Ridge-family winner",model=rank.model,months=12,ndcg=rank.ndcg,precision=rank.precision),
              dict(decision="2026 previous-study hindsight maximum",model=after.model,months=10,ndcg=after.ndcg,precision=after.precision)]
    csv(pd.DataFrame(evidence),out,"report_model_selection_evidence")
    case_studies(out,m,panel)
    groups=pd.read_csv(out/"rank_state_usage.csv")
    ranks=pd.read_csv(out/"rank_position_evidence.csv",dtype={"item_no":str})
    rows=[]
    for name in ("mean3","mean6","mean12","median3","median6","weighted6","ewm","year"):
        ids=[f"rank_{j}_{name}" for j in "AB"]
        for month,f in ranks[ranks.model.isin(ids)&ranks.predicted_rank.le(10)].groupby("month"):
            a,b=[set(f.loc[f.model.eq(i),"item_no"]) for i in ids]
            r=groups[(groups.month==month)&(groups.model==ids[1])].iloc[0]
            rows.append(dict(month=month,aggregation=name,top10_overlap=len(a&b),
                available_item_min=r.historical_month_min_items,available_item_max=r.historical_month_max_items,
                penalty_rate=r.unranked_rate))
    csv(pd.DataFrame(rows),out,"rank_population_sensitivity")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--panel",type=Path,required=True)
    a=p.parse_args()
    run(a.output,a.panel)


if __name__=="__main__":
    main()
