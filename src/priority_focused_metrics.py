"""Full-category ranking and paired SKU-level error controls for the focused study."""
import numpy as np
import pandas as pd

from .adaptive_results import paired_stats
from .priority_focused_data import END,OUT,START,prior,split
from .ranking_refinement import evaluate


def cohorts(frame):
    r=frame.past_rank
    return {
        "prior_1_5":r.le(5),"prior_6_10":r.between(6,10),"prior_8_15":r.between(8,15),
        "prior_11_20":r.between(11,20),"prior_11_30":r.between(11,30),"prior_top10":r.le(10),
        "prior_top20":r.le(20),"prior_top30":r.le(30),"prior3_ever10":frame.top_count3.gt(0),
        "prior6_ever10":frame.top_count6.gt(0),"actual_top10":frame.actual_rank.le(10),
        "actual_entrant":frame.actual_rank.le(10)&~r.le(10),
        "actual_swing":frame.change.abs().ge(24)&frame.change.abs().ge(.2*frame.last_qty.abs()),
        "all":np.ones(len(frame),bool),
    }


def outcome(sample, estimate):
    y=sample.recorded_bottles.to_numpy()
    error=estimate-y
    a=np.abs(error)
    scale=sample.abs_scale.to_numpy()
    mse=sample.rmsse_scale.to_numpy()
    mae=sample.mase_scale.to_numpy()
    ysign=np.sign(sample.change.to_numpy())
    psign=np.sign(estimate-sample.last_qty.to_numpy())
    return dict(n=len(a),abs_sum=a.sum(),sq_sum=(a*a).sum(),mae=a.mean(),rmse=np.sqrt(np.mean(a*a)),
         mase=(a[mae>0]/mae[mae>0]).mean() if (mae>0).any() else np.nan,
         rmsse=np.sqrt(np.mean(a[mse>0]**2/mse[mse>0])) if (mse>0).any() else np.nan,
         equal_scaled=(a[scale>0]/scale[scale>0]).mean() if (scale>0).any() else np.nan,
         n_zero_mase=int((mae<=0).sum()),n_zero_rmsse=int((mse<=0).sum()),n_zero_size=int((scale<=0).sum()),
         bias=error.mean(),direction=(ysign==psign).mean(),
         grow_recall=(psign[ysign>0]>0).mean() if (ysign>0).any() else np.nan,
         fall_recall=(psign[ysign<0]<0).mean() if (ysign<0).any() else np.nan)


def ranking_metrics(raw,by):
    rows=[]
    advanced=raw[raw.predicted_rank.le(20)]
    for (month,method), g in raw.groupby(["month","model"]):
        rank=evaluate(g[["item_no","predicted_rank"]],by[month],by[prior(month)],len(g))
        key=g.iloc[0]
        rows.append(dict(month=month,split=split(month),model=method,unit=key.unit,restricted=key.restricted,**rank))
    monthly=pd.DataFrame(rows)
    monthly.to_csv(OUT/"monthly_experiment_metrics.csv",index=False)
    advanced.to_csv(OUT/"top20_predictions.csv",index=False)
    return monthly


def ranking_comparison(data,replacements):
    select=replacements.assign(split=replacements.month.map(split),unit="rank_score",restricted=False)
    full=pd.concat([data,select],ignore_index=True)
    rows=[]; paired=[]; lm=[]
    for (period,model),g in full.groupby(["split","model"]):
        first=g.iloc[0]
        rows.append(dict(split=period,model=model,unit=first.unit,restricted=first.restricted,months=len(g),
           precision=g.precision.mean(),ndcg=g.ndcg.mean(),exact_rate=g.exact_rate.mean(),worst_ndcg=g.ndcg.min(),
           worst_precision=g.precision.min(),hits=g.hits.sum(),entrant_hits=g.entrant_hits.sum(),entrants=g.entrants.sum(),
           entrant_recall=g.entrant_hits.sum()/g.entrants.sum(),retention_recall=g.retained_hits.sum()/g.retained.sum(),
           exit_recall=g.exits_identified.sum()/g.exits.sum(),changes=g.changes.sum(min_count=1),
           net_changes=g.delta_hits.sum(min_count=1),correct_in=g.correct_in.sum(min_count=1),
           wrong_in=g.wrong_in.sum(min_count=1),correct_out=g.correct_out.sum(min_count=1),wrong_out=g.wrong_out.sum(min_count=1),
           net_hits_per_change=g.delta_hits.sum()/g.changes.sum() if g.changes.sum()>0 else np.nan,
           delta_ndcg_basis=g.delta_ndcg.mean()))
        for base in ("ewm","mean3","last_qty","ridge_flow"):
            ref=data[data.split.eq(period)&data.model.eq(base)].set_index("month").loc[g.month]
            for m in ("ndcg","precision","exact_rate","entrant_hits"):
                x=g[m].to_numpy()-ref[m].to_numpy()
                paired.append(dict(split=period,model=model,reference=base,metric=m,**paired_stats(x)))
                for omitted,d in zip(g.month,x,strict=True):
                    lm.append(dict(split=period,model=model,reference=base,metric=m,omitted_month=omitted,delta=(x.sum()-d)/(len(x)-1)))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"ranking_model_comparison.csv",index=False)
    summary[summary.model.str.contains("/max")].to_csv(OUT/"selective_ranking_comparison.csv",index=False)
    summary[summary.model.str.count("/").eq(4)&summary.model.str.endswith("/full")].to_csv(OUT/"weighted_training_comparison.csv",index=False)
    summary[summary.model.str.contains(r"/(?:last20|last30|last50|dynamic)$|^dual|^blend_dual|^restricted",regex=True)].to_csv(
        OUT/"priority_specialist_comparison.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"ranking_monthly_pair_summary.csv",index=False)
    pd.DataFrame(lm).to_csv(OUT/"ranking_leave_one_month_out.csv",index=False)
    return summary


def error_metrics(panel,raw):
    points=raw[raw.unit.eq("bottles") & ~raw.restricted]
    known=panel[panel.month.between(START,END)].copy()
    known["change"]=known.recorded_bottles-known.last_qty
    out=[]; skus=[]
    tracked=("lgb_reg_daily","ridge_lean","ridge_gate","dual_specialist","dual_global_heads")
    for m,g in known.groupby("month"):
        march=points[points.month.eq(m)].pivot(index="item_no",columns="model",values="score").reindex(g.item_no)
        assert not march.isna().any().any()
        for name,mask in cohorts(g).items():
            if not np.any(mask):
                continue
            subset=g.loc[mask]
            y=subset.recorded_bottles.to_numpy()
            k=np.asarray(mask)
            baselines={b:np.abs(march[b].to_numpy()[k]-y) for b in ("ewm","mean3")}
            for model,col in march.items():
                estimate=col.to_numpy()[k]
                a=np.abs(estimate-y)
                result=outcome(subset,estimate)
                for b,err in baselines.items():
                    result[f"fva_{b}"]=1-a.sum()/err.sum() if err.sum() else np.nan
                    result[f"delta_mae_{b}"]=(err-a).mean()
                    result[f"improved_fraction_{b}"]=(err>a).mean()
                    positive=err>0
                    result[f"relative_sum_{b}"]=np.sum(1-a[positive]/err[positive])
                    result[f"n_relative_{b}"]=int(positive.sum())
                    norm=subset.mase_scale.to_numpy()
                    valid=norm>0
                    d=(a[valid]/norm[valid]).sum()
                    e=(err[valid]/norm[valid]).sum()
                    result[f"fva_mase_{b}"]=1-d/e if e>0 else np.nan
                out.append(dict(month=m,split=split(m),model=model,cohort=name,**result))
                if name in ("prior_8_15","prior_1_5") and model in tracked:
                    for j,bottle,baseline,scale in zip(subset.item_no,a,baselines["ewm"],subset.mase_scale,strict=True):
                        skus.append(dict(month=m,split=split(m),model=model,cohort=name,item_no=j,model_abs_error=bottle,
                            ewm_abs_error=baseline,delta=baseline-bottle,mase_scale=scale))
    df=pd.DataFrame(out)
    df.to_csv(OUT/"priority_monthly_paired_comparison.csv",index=False)
    pd.DataFrame(skus).to_csv(OUT/"priority_sku_influence.csv",index=False)
    pair=[]; leave=[]; sku_leave=[]
    for (period,method,cohort),g in df.groupby(["split","model","cohort"]):
        g=g.sort_values("month")
        for b in ("ewm","mean3"):
            d=g[f"delta_mae_{b}"].to_numpy()
            if not len(d):
                continue
            base=g.mae+d
            details=paired_stats(d)
            idx=int(np.argmax(d)); worst=int(np.argmin(d))
            row=dict(split=period,model=method,cohort=cohort,baseline=b,months=len(g),samples=g.n.sum(),
                mae_monthly=g.mae.mean(),mae_pooled=g.abs_sum.sum()/g.n.sum(),
                rmse_monthly=g.rmse.mean(),rmse_pooled=np.sqrt(g.sq_sum.sum()/g.n.sum()),
                mase_monthly=g.mase.mean(),rmsse_monthly=g.rmsse.mean(),equal_scaled_monthly=g.equal_scaled.mean(),
                bias=g.bias.mean(),direction=g.direction.mean(),grow_recall=g.grow_recall.mean(),fall_recall=g.fall_recall.mean(),
                zero_mase=g.n_zero_mase.sum(),zero_rmsse=g.n_zero_rmsse.sum(),zero_size=g.n_zero_size.sum(),
                fva_pooled=1-g.abs_sum.sum()/np.dot(base,g.n) if np.dot(base,g.n)>0 else np.nan,
                fva_equal_month_means=1-g.mae.mean()/base.mean() if base.mean()>0 else np.nan,
                mean_monthly_fva=g[f"fva_{b}"].mean(),
                mean_item_month_relative=g[f"relative_sum_{b}"].sum()/g[f"n_relative_{b}"].sum() if g[f"n_relative_{b}"].sum() else np.nan,
                relative_zero_baseline=g.n.sum()-g[f"n_relative_{b}"].sum(),
                mean_monthly_mase_fva=g[f"fva_mase_{b}"].mean(),
                improved_sku_fraction=np.dot(g.n,g[f"improved_fraction_{b}"])/g.n.sum(),
                worst_month=g.month.iloc[worst],best_month=g.month.iloc[idx],worst_actual_mae=g.mae.max(),
                **details)
            pair.append(row)
            for i in range(len(g)):
                keep=np.arange(len(g))!=i
                sub=g.iloc[keep]
                if not len(sub):
                    continue
                nbase=np.dot(base.iloc[keep],sub.n)
                leave.append(dict(split=period,model=method,cohort=cohort,baseline=b,omitted_month=g.month.iloc[i],
                   delta_mae=d[keep].mean(),fva_pooled=1-sub.abs_sum.sum()/nbase if nbase>0 else np.nan,
                   fva_equal_month_means=1-sub.mae.mean()/base.iloc[keep].mean() if base.iloc[keep].mean()>0 else np.nan,
                   mean_monthly_mase_fva=sub[f"fva_mase_{b}"].mean()))
    summary=pd.DataFrame(pair)
    summary.to_csv(OUT/"priority_error_robustness.csv",index=False)
    summary[summary.cohort.isin(("prior_1_5","prior_8_15","prior_top10","prior_top20"))].to_csv(OUT/"commercial_priority_metrics.csv",index=False)
    summary[summary.cohort.eq("prior_8_15")].to_csv(OUT/"boundary_model_comparison.csv",index=False)
    pd.DataFrame(leave).to_csv(OUT/"leave_one_month_out_sensitivity.csv",index=False)
    for (period,model,cohort),z in pd.DataFrame(skus).groupby(["split","model","cohort"]):
        by_sku=z.groupby("item_no")[["model_abs_error","ewm_abs_error"]].sum()
        total=by_sku.sum()
        top=z.delta.abs().nlargest(2).index
        others=z.drop(top)
        for sku,removal in by_sku.iterrows():
            after=total-removal
            sku_leave.append(dict(split=period,model=model,cohort=cohort,excluded_sku=sku,omitted_month="",
                removed_abs_error=removal.model_abs_error-removal.ewm_abs_error,
                fva=1-after.model_abs_error/after.ewm_abs_error))
        sku_leave.append(dict(split=period,model=model,cohort=cohort,excluded_sku="largest_2_item_month_absolute_deltas",
            omitted_month=";".join(z.loc[top,"month"]+" "+z.loc[top,"item_no"]),removed_abs_error=z.loc[top,"delta"].sum(),
            fva=1-others.model_abs_error.sum()/others.ewm_abs_error.sum()))
    pd.DataFrame(sku_leave).to_csv(OUT/"priority_leave_sku_out.csv",index=False)
