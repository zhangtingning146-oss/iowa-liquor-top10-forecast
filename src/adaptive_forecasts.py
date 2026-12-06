"""Historical purchasing regimes and strictly out-of-sample model gates."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import stage3 as s3
from .business_decisions import demand_table, history, read
from .business_models import LEAN,regress
from .deepening_models import fit_predict,score_rows,split_for
from .system_study_data import csv
from .system_study_models import choose_columns

EXPERTS=["mean3","ewm","ridge_flow","ridge_lean","lgb_reg_daily","cycle","day_tsb"]
GATE=["active_month_share","daily_share","late_growth","s_growth14","adi_defined",
      "cycle_regular","recent_top10","stable","intermittent"]


def event_history(day, origin, threshold):
    past=day[(day.day<origin)&(day.day>=origin-pd.Timedelta(days=365))]
    return past[past.positive.ge(threshold)&past.dominant_share.ge(.5)].sort_values("day")


def renewal(gaps, elapsed, horizon):
    """Empirical conditional renewal probability; no extrapolated exact cycle."""
    gaps=np.asarray(gaps)
    surviving=gaps[gaps>elapsed]
    if len(surviving)==0 and len(gaps)>0:
        # Overdue histories have no empirical survival support.
        return np.nan
    return np.mean(surviving<=elapsed+horizon) if len(surviving) else np.nan


def profiles(panel,daily,store,truth,names):
    merged=store[store.positive.gt(0)].sort_values(["day","item_no","positive","store_no"]).drop_duplicates(["day","item_no"],keep="last")
    merged=merged[["day","item_no","positive","store_no","largest_line"]].rename(columns={"positive":"largest_store_positive","store_no":"largest_store"})
    daily=daily.merge(merged,on=["day","item_no"],how="left",validate="1:1")
    daily["dominant_share"]=daily.largest_store_positive/daily.positive.where(daily.positive.gt(0))
    by_sku={k:g.sort_values("day") for k,g in daily.groupby("item_no")}
    ranks={k:g for k,g in truth.groupby("item_no")}
    by_store={k:g for k,g in store.groupby("item_no")}
    demand=demand_table(daily)
    output=[];cases=[]
    for month,frame in panel.groupby("month"):
        if month<"2024-01":continue
        m=pd.Period(month,"M"); start=m.start_time
        pos=history(demand,month,frame.item_no,"positive",24)
        net=history(demand,month,frame.item_no,"net",24)
        ret=history(demand,month,frame.item_no,"returns",24)
        for i,r in enumerate(frame.itertuples(index=False)):
            sku=r.item_no
            day=by_sku[sku]
            past=day[day.day.lt(start)]
            known=past[past.day.ge(start-pd.Timedelta(days=365))]
            month_pos=pos[-12:,i]; b=month_pos[month_pos>0]
            active=len(b)/12
            cv2=(b.std()/b.mean())**2 if len(b)>1 else np.nan
            adi=12/len(b) if len(b) else np.nan
            positive=known[known.positive.gt(0)]
            gaps_day=positive.day.diff().dt.days.dropna()
            threshold=max(120.,positive.positive.quantile(.9)) if len(positive)>=5 else np.nan
            events=event_history(known,start,threshold)
            gaps=events.day.diff().dt.days.dropna().to_numpy()
            typical=np.median(gaps) if len(gaps) else np.nan
            cv=gaps.std()/gaps.mean() if len(gaps)>1 else np.nan
            elapsed=(start-events.day.iloc[-1]).days-1 if len(events) else np.nan
            regular=bool(len(gaps)>=3 and cv<=.35 and 5<=typical<=105)
            periodic=("weekly" if typical<=10 else "monthly" if 21<=typical<=42 else "two_to_three_months"
                      if 43<=typical<=105 else "other_regular") if regular else "not_established"
            prob=renewal(gaps,elapsed,m.days_in_month) if regular else np.nan
            event_intensity=events.positive.median() if len(events) else np.nan
            occurrence_rate=events.day.dt.to_period("M").nunique()/12
            actual=day[day.day.dt.to_period("M").eq(m)]
            actual_event=actual[actual.positive.ge(threshold)&actual.dominant_share.ge(.5)]
            past_rank=ranks.get(sku,pd.DataFrame(columns=["month","rank"]))
            past_rank=past_rank[past_rank.month.lt(month)]
            monthly_rank=past_rank[past_rank.month.ge(str(m-6))]
            top_frequency=monthly_rank["rank"].le(10).sum()
            stable=bool(top_frequency>=3 and active>=.75 and np.isfinite(cv2) and cv2<=.49)
            intermittent=bool(not np.isfinite(adi) or adi>1.32)
            diff=net[-3:,i].mean()-net[-12:,i].mean()
            trending=bool(abs(diff)>=24 and abs(diff)>=.20*abs(net[-12:,i].mean()) and np.sign(diff)==np.sign(r.s_growth14))
            regime="cyclical" if regular else "stable_priority" if stable else "trending" if trending else "intermittent" if intermittent else "other"
            observed=past.day.min()
            recency=(start-observed).days if pd.notna(observed) else np.nan
            start_candidate_age=(m.ordinal-observed.to_period("M").ordinal) if pd.notna(observed) else np.nan
            recent_top=bool(top_frequency)
            remaining=known.positive.sum()-events.positive.sum()
            fallback=net[-3:,i].mean()
            cycle=(remaining/12+prob*event_intensity-ret[-3:,i].mean()) if np.isfinite(prob) else fallback
            next_cycle_days=typical-elapsed if np.isfinite(typical) and np.isfinite(elapsed) else np.nan
            sku_stores=by_store[sku]
            stores_by_week=sku_stores[sku_stores.day.ge(start-pd.Timedelta(days=84))&sku_stores.day.lt(start)&sku_stores.positive.gt(0)]
            coverage=stores_by_week.groupby(stores_by_week.day.dt.to_period("W-SUN")).store_no.nunique()
            dom=events.largest_store.value_counts(normalize=True).max() if len(events) else np.nan
            x=dict(month=month,item_no=sku,item_name=names.get(sku,""),regime=regime,cycle=periodic,
               positive_month_mean=month_pos.mean(),net_month_sd=net[-12:,i].std(),cv_positive_sizes=np.sqrt(cv2),adi=adi,
               adi_defined=int(np.isfinite(adi)),active_month_share=active,daily_share=len(positive)/365,
               weekly_share=positive.day.dt.to_period("W-SUN").nunique()/53,
               mean_days_between=gaps_day.mean(),sd_days_between=gaps_day.std(),
               late_growth=diff,seasonal_correlation=np.corrcoef(net[:12,i],net[12:,i])[0,1] if
                  min(net[:12,i].std(),net[12:,i].std())>0 else np.nan,
               rank_sd_six=monthly_rank["rank"].std(),recent_top10=int(recent_top),recent_top10_count=top_frequency,
               store_weekly_sd=coverage.std(),s_growth14=r.s_growth14,new_stores14=r.s_new14,stopped_stores14=r.s_stopped14,
               concentrated_last28=r.s_peak_line_share,hhist=r.int_top_one,first_seen=observed,
               age_days=recency,age_months=start_candidate_age,stable=int(stable),cycle_regular=int(regular),
               intermittent=int(intermittent),latest_event_gap=elapsed,median_event_gap=typical,event_gap_cv=cv,
               cycle_offset=(elapsed-typical) if np.isfinite(typical) else np.nan,
               next_cycle_estimated_days=next_cycle_days,cycle_in_target=bool(isinstance(next_cycle_days,float) and
                              np.isfinite(next_cycle_days) and 0<=next_cycle_days<m.days_in_month),
               event_threshold=threshold,event_count=len(events),event_size=event_intensity,repeated_event_store_fraction=dom,
               event_prob_baseline=occurrence_rate,event_prob_renewal=prob,event_actual=int(len(actual_event)>0),
               any_purchase_actual=int(actual.positive.sum()>0),event_actual_bottles=actual_event.positive.sum(),
               cycle_net=cycle,last_rank=r.base_last*-1,prior_net=r.g1_lag1,
               prior_recovery=bool(pos[-1,i]>0 and pos[-2,i]==0 and pos[-6:-2,i].sum()>0),
               historical_scale=max(1.,np.abs(net[-12:,i]).mean()),prior_store_count=r.g1_stores1)
            output.append(x)
            if (regular or any(name in str(x["item_name"]).upper() for name in ("MEMBER","KIRKLAND"))) and month>="2025-01":
                cases.append(dict(month=month,item_no=sku,item_name=x["item_name"],event_threshold=threshold,
                       days=";".join(events.day.dt.strftime("%Y-%m-%d")),prior_event_bottles=";".join(events.positive.astype(int).astype(str)),
                       prior_event_stores=";".join(events.largest_store.astype(str)),
                       actual_event_days=";".join(actual_event.day.dt.strftime("%Y-%m-%d")),
                       actual_event_bottles_detail=";".join(actual_event.positive.astype(int).astype(str)),
                       actual_event_stores=";".join(actual_event.largest_store.astype(str)),
                       actual_largest_line=";".join(actual_event.largest_line.astype(int).astype(str))))
    frame=pd.DataFrame(output)
    return frame,pd.DataFrame(cases),demand


def adaptive_gate(known, day):
    cutoff=day.month.iloc[0]
    assert len(known)==0 or known.month.max()<cutoff
    x=day[EXPERTS].to_numpy()
    n=len(day)
    err=[]
    if len(known):
        y=known.actual.to_numpy()
        d=known.historical_scale.to_numpy()
        err=np.abs(known[EXPERTS].to_numpy()-y[:,None])/d[:,None]
    models={}
    metrics={}
    def use(name,weights,history_count):
        assert np.isfinite(weights).all()
        assert np.allclose(weights.sum(axis=1),1)
        models[name]=(x*weights).sum(axis=1)
        metrics[name]=(weights,history_count)
    equal=np.full((n,len(EXPERTS)),1/len(EXPERTS))
    use("equal_experts",equal,np.zeros(n))
    w=np.zeros_like(equal)
    for i,kind in enumerate(day.regime):
        best={"stable_priority":"ewm","trending":"ridge_lean","cyclical":"cycle","intermittent":"day_tsb","other":"mean3"}[kind]
        w[i,EXPERTS.index(best)]=1
    use("fixed_type_rule",w,np.zeros(n))
    def onehot(ix):
        return np.eye(len(EXPERTS))[ix]
    if len(known):
        k=known[["item_no","regime"]].reset_index(drop=True).join(pd.DataFrame(err,columns=EXPERTS))
        g=k.groupby("regime")[EXPERTS].mean()
        sku=k.groupby("item_no")[EXPERTS].mean()
        size=k.groupby("item_no").size().reindex(day.item_no,fill_value=0).to_numpy()
        empirical=g.reindex(day.regime).fillna(k[EXPERTS].mean()).to_numpy()
        specific=sku.reindex(day.item_no).to_numpy()
        shrunk=(np.where(np.isfinite(specific),specific,empirical)*size[:,None]+6*empirical)/(size[:,None]+6)
        best=np.argmin(specific if np.isfinite(specific).all() else np.where(np.isfinite(specific),specific,empirical),axis=1)
        use("sku_recent_best",onehot(np.where(size>=3,best,np.argmin(empirical,axis=1))),size)
        use("type_recent_best",onehot(np.argmin(empirical,axis=1)),size)
        use("shrunken_recent_best",onehot(np.argmin(shrunk,axis=1)),size)
        has_zero=(shrunk==0).any(axis=1,keepdims=True)
        inverse=np.divide(1,shrunk,out=np.zeros_like(shrunk),where=shrunk>0)
        inverse=np.where(has_zero,(shrunk==0).astype(float),inverse)
        use("inverse_recent",inverse/inverse.sum(axis=1,keepdims=True),size)
        diff=known.ridge_lean-known["ewm"]
        valid=diff.abs()>=24
        reg=make_pipeline(StandardScaler(),Ridge(alpha=20))
        ratio=((known.actual-known["ewm"])/diff.where(valid)).clip(0,1)
        if valid.sum()>10:
            reg.fit(known.loc[valid,GATE],ratio[valid])
            score=np.clip(reg.predict(day[GATE]),0,1)
        else: score=np.full(n,.5)
    else:
        for nm in ("sku_recent_best","type_recent_best","shrunken_recent_best","inverse_recent"):
            use(nm,onehot(np.repeat(EXPERTS.index("ewm"),n)),np.zeros(n))
        score=np.full(n,.5)
    mix=np.zeros_like(equal)
    mix[:,EXPERTS.index("ewm")]=1-score;mix[:,EXPERTS.index("ridge_lean")]=score
    use("ridge_gate",mix,np.full(n,len(known)))
    mix=np.zeros_like(equal);mix[:,EXPERTS.index("ewm")]=.5;mix[:,EXPERTS.index("ridge_lean")]=.5
    use("fixed_ewm_ridge",mix,np.zeros(n))
    return models,metrics


def run(a):
    out=a.output;out.mkdir(exist_ok=True,parents=True)
    with duckdb.connect() as c:
        base=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
        fine,daily,store,names,original,prices=[read(c,a.business,k) for k in
             ("fine","target_daily","orders_day_store","target_names","predictions","prices")]
    daily.day=pd.to_datetime(daily.day);store.day=pd.to_datetime(store.day)
    p=base.merge(fine,on=["month","item_no"],validate="1:1")
    p=p.merge(prices[["month","item_no","price_latest","price_age"]],on=["month","item_no"],how="left",validate="1:1")
    p["past_top"]=p.state_last_top.eq(1)
    truth=pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str}).query("month<'2026-11'")
    # Precompute SKU lookup; main profiles are data observations, not fitted estimates.
    pp,cases,demand=profiles(p,daily,store,truth,names.set_index("item_no").item_name)
    csv(pp,out,"product_behavior_profiles")
    csv(cases,out,"purchase_cycle_evidence")
    by={m:g.sort_values("rank") for m,g in truth.groupby("month")}
    direct=original[original.model.isin(EXPERTS)|original.model.eq("ridge_daily")]
    saved=direct.pivot(index=["month","item_no"],columns="model",values="predicted_net")
    # Build actual out-of-sample predictions for each earlier warm-up month.
    keys={m:f.set_index("item_no") for m,f in pp.groupby("month")}
    warm=[];chosen=[];monthly=[];pred=[];point_records=[]
    base_cols=choose_columns(p,"D")
    ridge_cols=base_cols+["int_positive","int_lines"]
    lean_cols=base_cols+LEAN
    daily_cols=base_cols+[col for col in fine if col.startswith("d_")]
    for month,target in p[p.month.between("2024-01","2026-10")].groupby("month"):
        print(month,flush=True)
        q=pd.Period(month,"M")
        train=p[p.month.between(str(q-24),str(q-1))]
        assert train.month.max()<month
        profile=keys[month].reindex(target.item_no).reset_index()
        actual=target.recorded_bottles.to_numpy()
        before=str(q-1)
        frame=profile.assign(actual=actual,mean3=target.g1_mean3.to_numpy(),ewm=target.base_ewm.to_numpy(),cycle=profile.cycle_net)
        ids=pd.MultiIndex.from_arrays([target.month,target.item_no],names=saved.index.names)
        if month>="2025-01":
            for k in ("ridge_lean","lgb_reg_daily","day_tsb","ridge_daily"):
                frame[k]=saved[k].reindex(ids).to_numpy()
        else:
            for family,group,k in (("ridge",lean_cols,"ridge_lean"),("lgb_reg",daily_cols,"lgb_reg_daily"),("ridge",daily_cols,"ridge_daily")):
                frame[k]=fit_predict(family,"standard",train,target,group,month)[0]
            from .business_models import intermittent
            frame["day_tsb"]=intermittent(target,daily,month)
        frame["ridge_flow"]=fit_predict("ridge","standard",train,target,ridge_cols,month)[0]
        assert np.isfinite(frame[EXPERTS].to_numpy()).all()
        frame["trained_last"]=train.month.max()
        frame["trained_months"]=train.month.nunique()
        prior=pd.concat(warm,ignore_index=True) if warm else frame.iloc[:0]
        prior=prior[prior.month.ge(str(q-12))]
        models,weights=adaptive_gate(prior,frame)
        actual_pos=demand.positive.reindex(pd.MultiIndex.from_arrays([target.month,target.item_no],names=demand.index.names),fill_value=0).to_numpy()
        actual_ret=demand.returns.reindex(pd.MultiIndex.from_arrays([target.month,target.item_no],names=demand.index.names),fill_value=0).to_numpy()
        hist_pos=history(demand,month,target.item_no,"positive")
        hist_ret=history(demand,month,target.item_no,"returns")
        e=np.exp2((np.arange(12)-11)/3)
        e=e/e.sum()
        ret=e@hist_ret
        for name,score in {**{k:frame[k].to_numpy() for k in (*EXPERTS,"ridge_daily")},**models}.items():
            positive=e@hist_pos if name=="ewm" else hist_pos[-3:].mean(axis=0) if name=="mean3" else np.maximum(0,score+ret)
            row=dict(month=month,model=name)
            if month>="2025-01":
                row,rank=score_rows(target,score,name,split_for(month),by[month],by[before],0,len(train),24)
                row.update(mae=np.abs(actual-score).mean(),bias=np.mean(score-actual))
                monthly.append(row)
                ranking=rank.set_index("item_no").predicted_rank.reindex(target.item_no).to_numpy()
            else: ranking=s3.rank(target,score).set_index("item_no").predicted_rank.reindex(target.item_no).to_numpy()
            point_records.append(pd.DataFrame(dict(month=month,item_no=target.item_no.to_numpy(),model=name,predicted_net=score,
                predicted_positive=positive,predicted_returns=ret,actual_net=actual,actual_positive=actual_pos,actual_returns=actual_ret,
                price=target.price_latest.to_numpy(),price_age=target.price_age.to_numpy(),pack=target.g2_pack.to_numpy(),
                prior_net=hist_pos[-1]-hist_ret[-1],prior_positive=hist_pos[-1],
                predicted_rank=ranking,regime=profile.regime,abs_scale=profile.historical_scale)))
        for name,(w,num) in weights.items():
            if month<"2025-01":continue
            chosen.append(pd.DataFrame(dict(month=month,item_no=frame.item_no,regime=frame.regime,rule=name,
                preferred_expert=np.asarray(EXPERTS)[np.argmax(w,axis=1)],prior_samples=num,
                prior_first=prior.month.min(),prior_last=prior.month.max(),
                **dict(zip(EXPERTS,w.T,strict=True)))))
        warm.append(frame)
    all_pred=pd.concat(point_records,ignore_index=True)
    with duckdb.connect() as c:
        c.register("frame",all_pred)
        c.execute("COPY frame TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",[str(a.cache/"points.parquet")])
    csv(pd.concat(chosen,ignore_index=True),out,"adaptive_model_selection")
    csv(pd.DataFrame(monthly),out,"adaptive_monthly_metrics")
    csv(pd.concat(warm,ignore_index=True)[["month","item_no","trained_last","trained_months"]].groupby("month").first().reset_index(),
        out,"oof_training_cutoffs")
    selection=pd.DataFrame(monthly)
    csv(selection.groupby(["split","model"]).agg(months=("month","size"),precision=("precision","mean"),ndcg=("ndcg","mean"),
        entrant_hits=("entrant_hits","sum"),entrant_total=("entrants","sum"),mae=("mae","mean"),bias=("bias","mean"),
        worst_ndcg=("ndcg","min")).reset_index(),out,"adaptive_forecast_comparison")
    ev=pp[pp.month.ge("2025-01")].copy()
    ev["period"]=ev.month.str[:4]
    rows=[]
    for (year,cycle),g in ev.groupby(["period","cycle"]):
        for name in ("event_prob_baseline","event_prob_renewal"):
            h=g[g.event_prob_renewal.notna()] if cycle!="not_established" else g
            h=h[h[name].notna()]
            if len(h):
                p0=h[name];y=h.event_actual
                rows.append(dict(year=year,cycle=cycle,method=name,origins=len(h),events=y.sum(),
                    brier=np.mean((p0-y)**2),positive_prediction_precision=y[p0.ge(.5)].mean(),
                    positive_prediction_recall=p0[y.eq(1)].ge(.5).mean() if y.any() else np.nan))
    csv(pd.DataFrame(rows),out,"purchase_event_prediction")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("panel","business","output","cache"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args();a.cache.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=3):run(a)


if __name__=="__main__":main()
