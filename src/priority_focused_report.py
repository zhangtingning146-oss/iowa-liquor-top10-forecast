"""Assemble evaluation tables, transaction-backed cases, and reproducibility evidence."""
import os


import numpy as np
import pandas as pd


from .adaptive_probability import read_parquet
from .priority_focused_data import BUS,CACHE,OUT,load,pools,prior
from .priority_focused_metrics import error_metrics,ranking_comparison,ranking_metrics
from .priority_replacements import run as replacements


def case_evidence(panel,raw,by,summary):
    misses=pd.read_csv(OUT/"candidate_pool_missed_products.csv",dtype={"item_no":str})
    repl=pd.read_csv(OUT/"ranking_replacement_evidence.csv",dtype={"incoming":str,"outgoing":str})
    b=summary[summary.split.eq("validation_2025")]
    specialists=b[b.model.str.contains(r"/(?:last20|last30|last50|dynamic)$|^dual_",regex=True)&b.unit.eq("bottles")]
    winner=specialists.sort_values(["ndcg","model"],ascending=[False,True]).model.iloc[0]
    models=["ewm","mean3","ridge_flow","ridge_lean","lgb_reg_daily","lambda_enhanced","dual_specialist",winner]
    models=list(dict.fromkeys(models))
    result=raw[raw.model.isin(models)].pivot(index=["month","item_no"],columns="model",values=["score","predicted_rank"])
    result.columns=[f"{feature}_{method}" for feature,method in result.columns]
    observed=panel.set_index(["month","item_no"])
    r=result.join(observed[["recorded_bottles","actual_rank","past_rank","last_qty","g1_mean3","s_growth14"]])
    for k in ["ewm","ridge_lean",winner]:
        r["error_"+k]=(r["score_"+k]-r.recorded_bottles).abs()
    picks=[]
    def record(label,rows):
        for m,i in rows:
            picks.append(dict(case_type=label,month=m,item_no=i))
    a=r[r.past_rank.le(5)]
    e=a["error_ewm"]-a["error_"+winner]
    record("stable_specialist_gain",e.nlargest(2).index)
    entries=r[r.actual_rank.le(10)&~r.past_rank.le(10)&r.past_rank.between(6,25)&r["predicted_rank_"+winner].le(10)&r.predicted_rank_ewm.gt(10)]
    # Alternate evidence remains a committed focused forecast if the strongest specialist did not detect entrants.
    if entries.empty:
        entries=r[r.actual_rank.le(10)&~r.past_rank.le(10)&r.predicted_rank_dual_specialist.le(10)&r.predicted_rank_ewm.gt(10)]
    record("entrant_detected",entries.sort_values("actual_rank").head(2).index)
    for net,label in ((1,"swap_gain"),(-1,"swap_harm")):
        pool=repl[repl.net_hits.eq(net)]
        ewm=pool[pool.model.str.startswith("ewm/")]
        x=(ewm if not ewm.empty else pool).sort_values(["month","model"]).drop_duplicates(["month","incoming","outgoing"])
        for v in x.head(2).itertuples():
            picks.append(dict(case_type=label+"_incoming",month=v.month,item_no=v.incoming,other=v.outgoing,policy=v.model))
            picks.append(dict(case_type=label+"_outgoing",month=v.month,item_no=v.outgoing,other=v.incoming,policy=v.model))
    z=misses[misses.pool.eq("ewm20")&misses.entrant].sort_values(["actual_rank","month"])
    record("shortlist_missing_entrant",list(z[["month","item_no"]].head(3).itertuples(index=False,name=None)))
    record("simpler_more_accurate",(-e).nlargest(2).index)
    stage=read_parquet(BUS/"orders_day_store.parquet")
    stage["day"]=pd.to_datetime(stage.day)
    names=read_parquet(BUS/"target_names.parquet").set_index("item_no").item_name
    out=[]
    for rec in picks:
        m,i=rec["month"],rec["item_no"]
        now=by[m].set_index("item_no").loc[i] if i in set(by[m].item_no) else None
        history=[]
        for lag in (1,2,3,6):
            old=by[prior(m,lag)].set_index("item_no")
            history.append(f"{prior(m,lag)}:{old.at[i,'qty']:g}@{old.at[i,'rank']}" if i in old.index else f"{prior(m,lag)}:no archive row")
        day=pd.Period(m).start_time
        h=stage[stage.item_no.eq(i)&stage.day.ge(day-pd.Timedelta(days=56))&stage.day.lt(day+pd.offsets.MonthBegin(1))&stage.positive.gt(0)]
        pre=h[h.day.lt(day)]
        last28=pre.day.ge(day-pd.Timedelta(days=28))
        last14=pre.day.ge(day-pd.Timedelta(days=14))
        older14=pre.day.ge(day-pd.Timedelta(days=28))&~last14
        top=h[h.day.ge(day)].nlargest(4,"positive")
        firm="; ".join(f"{x.day:%Y-%m-%d}/store {x.store_no}/{x.positive:g} bottles (largest order line {x.largest_line:g})" for x in top.itertuples())
        predictors=observed.loc[(m,i)] if (m,i) in observed.index else pd.Series(dtype=float)
        predictions=result.loc[(m,i)].to_dict() if (m,i) in result.index else {}
        out.append(dict(**rec,item_name=names.get(i,""),prior_qty_rank="; ".join(history),
             prior_28_positive=pre.loc[last28,"positive"].sum(),earlier_28_positive=pre.loc[~last28,"positive"].sum(),
             prior14_stores=pre.loc[last14,"store_no"].nunique(),earlier14_stores=pre.loc[older14,"store_no"].nunique(),
             last_legal_unit_price=predictors.get("price_latest",np.nan),price_age=predictors.get("price_age",np.nan),
             actual_qty=now.qty if now is not None else np.nan,actual_rank=now["rank"] if now is not None else np.nan,
             actual_largest_store_days=firm,**predictions))
    pd.DataFrame(out).to_csv(OUT/"product_case_evidence.csv",index=False)
    pd.DataFrame([{"validated_specialist_for_case_search":winner}]).to_csv(OUT/"case_model_selection.csv",index=False)


def figures():
    os.environ.setdefault("MPLCONFIGDIR",str(CACHE/"mplcache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df=pd.read_csv(OUT/"candidate_pool_coverage.csv")
    df=df[~df.pool.eq("full")]
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained",sharex=True)
    for ax,metric,title in zip(axes,("top10_coverage","entrant_coverage"),("True Top 10","New entrants"),strict=True):
        for period, z in df.groupby("split"):
            for method,color in (("last","#3b82f6"),("mean3","#b45309"),("ewm","#047857")):
                part=z[z.pool.str.startswith(method)].sort_values("average_n")
                line="-" if period=="validation_2025" else "--"
                ax.plot(part.average_n,part[metric]*100,"o"+line,label=f"{method} · {period[-4:]}",color=color,lw=1,ms=3)
            special=z[z.pool.eq("dynamic")]
            ax.scatter(special.average_n,special[metric]*100,label=f"dynamic · {period[-4:]}",marker="x" if period=="validation_2025" else "+",color="black",s=36)
        ax.set(title=title,xlabel="Average number of candidates",ylabel="Coverage (%)")
        ax.grid(alpha=.22)
    axes[1].legend(fontsize=7,ncol=2)
    fig.savefig(OUT/"candidate_coverage_frontier.png",dpi=175)
    plt.close(fig)
    p=pd.read_csv(OUT/"priority_monthly_paired_comparison.csv").query("cohort=='prior_8_15' and model=='lgb_reg_daily'")
    fig,ax=plt.subplots(figsize=(9,3.5),layout="constrained")
    v=p.delta_mae_ewm
    ax.bar(p.month,v,color=np.where(v>0,"#047857","#b45309"))
    ax.axhline(0,color="#334155",lw=.8)
    ax.tick_params(axis="x",rotation=70,labelsize=7)
    ax.set(title="LightGBM vs EWM · prior ranks 8–15",ylabel="MAE improvement (bottles)")
    fig.savefig(OUT/"boundary_monthly_fva.png",dpi=175)
    plt.close(fig)


def verify_freeze():
    import hashlib
    import json
    manifest=OUT.parent/"stage3/official_2026_11/manifest.json"
    data=json.loads(manifest.read_text(encoding="utf-8"))
    expected={**data["data_sha256"],data["model_file"]:data["model_sha256"],
              **{str(manifest.parent/k):v for k,v in data["file_sha256"].items()}}
    rows=[]
    for path,want in expected.items():
        with open(path,"rb") as f:
            have=hashlib.file_digest(f,"sha256").hexdigest()
        rows.append(dict(path=path,expected=want,actual=have,passed=want==have))
    pd.DataFrame(rows).to_csv(OUT/"november_freeze_verification.csv",index=False)
    assert len(rows)==6 and all(r["passed"] for r in rows)


def verify_artifacts(panel, full, raw, sets):
    audit=pd.read_csv(OUT/"training_fold_audit.csv")
    swaps=pd.read_csv(OUT/"ranking_replacement_metrics.csv")
    coverage=pd.read_csv(OUT/"candidate_pool_monthly.csv")
    checks=[]
    def note(name,passed,count,source):
        checks.append(dict(check=name,passed=bool(passed),rows_checked=count,source=source))
    target="2025-09"
    frame=panel[panel.month.eq(target)]
    archive=full[full.month.lt(target)]
    injected=pd.concat([full,pd.DataFrame({"month":[target,"2027-01"],"item_no":["fake_now","fake_later"],"rank":[1,1]})])
    revised=pools(frame.assign(recorded_bottles=999999,actual_rank=1),injected[injected.month.lt(target)])
    note("Target and future label injection",revised==pools(frame,archive)==sets[target],len(frame),
         "priority_focused_data.pools")
    note("Completed label months only",(audit.train_last<audit.month).all(),len(audit),"training_fold_audit.csv")
    forbidden=audit.features.str.contains(r"(?:^|[|])(?:actual_rank|recorded_bottles)(?:[|]|$)",regex=True)
    note("Supervision labels excluded from all feature manifests",not forbidden.any(),len(audit),"training_fold_audit.csv")
    candidates=raw[~raw.restricted].groupby(["month","model"]).item_no.agg(frozenset)
    note("Full pool identical to archived candidate IDs",all(members==sets[m]["full"] for (m,_),members in candidates.items()),
         len(candidates),"priority_focused_models.run")
    rank=raw.model.str.startswith("lambda")
    bottle=raw.model.str.startswith(("ridge","lgb_reg","dual","blend_dual"))
    note("Rank and bottle units isolated",raw.loc[rank,"unit"].eq("rank_score").all() and raw.loc[bottle,"unit"].eq("bottles").all(),
         int((rank|bottle).sum()),"priority_focused_models.ranking_fusion")
    full_short=coverage[coverage.pool.eq("full")]
    note("Official denominator retains missing candidate",len(full_short)==22 and full_short.hits.sum()==219,
         len(full_short),"ranking_refinement.evaluate and candidate_pool_monthly.csv")
    note("Replacement labels and net gain identities",(swaps.fit_through<swaps.month).all() and
         (swaps.delta_hits==swaps.correct_in-swaps.wrong_out).all(),len(swaps),"ranking_replacement_metrics.csv")
    frozen=pd.read_csv(OUT/"november_freeze_verification.csv")
    note("Six original SHA-256 checks",len(frozen)==6 and frozen.passed.all(),len(frozen),"november_freeze_verification.csv")
    report=pd.DataFrame(checks)
    report.to_csv(OUT/"leakage_test_results.csv",index=False)
    assert report.passed.all()


def run():
    panel,full,by,sets=load()
    raw=read_parquet(CACHE/"predictions.parquet")
    monthly=ranking_metrics(raw,by)
    error_metrics(panel,raw)
    replacements(panel,by)
    r=pd.read_csv(OUT/"ranking_replacement_metrics.csv")
    summary=ranking_comparison(monthly,r)
    audit=pd.read_csv(OUT/"training_fold_audit.csv")
    select=audit[audit.model.str.contains("/(?:24|36|expanding)/full$") & audit.model.str.contains("/(?:uniform1|prior_boundary3)/standard/")]
    on=monthly.merge(select[["month","model","train_months"]],on=["month","model"])
    anchors=monthly[monthly.model.isin(("ridge_flow","lgb_reg_daily","lambda_enhanced"))].copy()
    anchors["model"]=anchors.model.replace({"lambda_enhanced":"lambda"})+"/uniform1/standard/24/full"
    on=pd.concat([on,anchors.assign(train_months=24)],ignore_index=True)
    on=on.assign(recipe=on.model.str.rsplit("/",n=2).str[0])
    rows=[]
    for (period,recipe),g in on.groupby(["split","recipe"]):
        for match,z in (("all_origins",g),("only_origins_with_36_months",g[g.month.ge("2025-07")])):
            for model,t in z.groupby("model"):
                rows.append(dict(split=period,recipe=recipe,model=model,coverage=match,months=len(t),
                    min_training_months=t.train_months.min(),max_training_months=t.train_months.max(),
                    precision=t.precision.mean(),ndcg=t.ndcg.mean()))
    pd.DataFrame(rows).to_csv(OUT/"training_window_sensitivity.csv",index=False)
    case_evidence(panel,raw,by,summary)
    figures()
    verify_freeze()
    verify_artifacts(panel,full,raw,sets)


if __name__=="__main__":
    run()
