"""Rolling monthly, temporal, hierarchical, and decomposed forecasts."""
import argparse
from pathlib import Path
from time import perf_counter

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import stage3 as s3
from .deepening_models import fit_predict,score_rows,split_for
from .system_study_data import csv
from .system_study_models import choose_columns,train_slice

SEED=42
NO_SUPERVISED_MONTHS={"last_qty","mean3","mean6","ewm","day_seasonal","day_day_average","day_day_ewm",
    "week_w_last","week_w_mean","week_w_ewm","day_tsb","monthly_weekly","monthly_weekly_daily",
    "components_blend"}
LEAN=["d_net7","d_net14","d_net28","d_growth14","d_active28","d_last_positive_days",
      "d_last_positive_defined","w_slope4","w_slope8","s_stores14","s_growth14","s_peak_line_share","s_peak_line_defined"]


def read(c,d,name):
    return c.execute("SELECT * FROM read_parquet(?)",[str(d/(name+".parquet"))]).df()


def engine(seed=SEED,objective="regression",alpha=None):
    kwargs=dict(n_estimators=40,max_depth=5,num_leaves=15,min_child_samples=35,learning_rate=.08,
                random_state=seed,n_jobs=3,verbosity=-1,deterministic=True,force_col_wise=True,reg_lambda=3)
    if alpha is not None: kwargs["alpha"]=alpha
    return lgb.LGBMRegressor(objective=objective,**kwargs)


def regress(x,z,y,seed=SEED,objective="regression",alpha=None):
    m=engine(seed,objective,alpha)
    m.fit(x,y)
    return m.booster_.predict(z,num_threads=3)


def intervals(p,daily):
    calendar=pd.date_range("2021-01-04","2026-10-31")
    daily=daily.copy()
    daily.day=pd.to_datetime(daily.day)
    out_d=[];out_w=[]
    for month,h in p.groupby("month"):
        m=pd.Period(month,"M");start=m.start_time; all_days=pd.date_range(start,m.end_time.normalize())
        old_days=pd.date_range(start-pd.Timedelta(days=84),periods=84)
        a=daily[daily.day.isin(old_days)&daily.item_no.isin(h.item_no)]
        b=daily[daily.day.isin(all_days)&daily.item_no.isin(h.item_no)]
        q=a.pivot(index="item_no",columns="day",values="net").reindex(index=h.item_no,columns=old_days).fillna(0).to_numpy()
        pos=a.pivot(index="item_no",columns="day",values="positive").reindex(index=h.item_no,columns=old_days).fillna(0).to_numpy()
        true=b.pivot(index="item_no",columns="day",values="net").reindex(index=h.item_no,columns=all_days).fillna(0).to_numpy()
        assert np.array_equal(true.sum(axis=1),h.recorded_bottles)
        assert old_days[-1]<start and all_days[-1]<=calendar[-1]
        m_week=q.reshape(len(h),12,7).sum(axis=2)
        p_week=pos.reshape(len(h),12,7).sum(axis=2)
        for i,day in enumerate(all_days):
            dow=day.dayofweek
            matches=q[:,old_days.dayofweek==dow]
            n=len(matches.T)
            w=np.exp2(-(n-1-np.arange(n))/3)
            tmp=h[["month","item_no","g1_mean3","g1_stores1","g1_lag1","g2_ml","d_net14","w_slope4"]].copy()
            tmp=tmp.assign(day=i+1,dow=dow,holiday=int(day in HOLIDAYS),days=len(all_days),seasonal=matches[:,-1],
                     day_average=matches.mean(axis=1),day_ewm=matches@w/w.sum(),target=true[:,i])
            out_d.append(tmp)
        for start_i in range(0,len(all_days),7):
            length=min(7,len(all_days)-start_i)
            tmp=h[["month","item_no","g1_mean3","g1_stores1","g1_lag1","g2_ml","d_net14","w_slope4"]].copy()
            tmp=tmp.assign(segment=start_i//7,length=length,dow=all_days[start_i].dayofweek,
                holiday=sum(d in HOLIDAYS for d in all_days[start_i:start_i+length]),
                w_last=m_week[:,-1]*length/7,w_mean=m_week[:,-4:].mean(axis=1)*length/7,
                w_ewm=m_week@np.exp2(-(11-np.arange(12))/3)/np.exp2(-(11-np.arange(12))/3).sum()*length/7,
                pos_mean=p_week[:,-4:].mean(axis=1)*length/7,target=true[:,start_i:start_i+length].sum(axis=1))
            out_w.append(tmp)
    return pd.concat(out_d,ignore_index=True),pd.concat(out_w,ignore_index=True)


from pandas.tseries.holiday import USFederalHolidayCalendar
HOLIDAYS=set(USFederalHolidayCalendar().holidays("2021-01-04","2026-10-31"))


def aggregate_temporal(train,target,column=None,cat=False):
    if column:
        f=target.assign(score=target[column].to_numpy())
    else:
        cfg=[k for k in train if k not in ("month","item_no","target")]
        if cat:
            from catboost import CatBoostRegressor
            model=CatBoostRegressor(iterations=35,depth=5,learning_rate=.12,verbose=False,thread_count=3,
                                   random_seed=SEED,allow_writing_files=False)
            model.fit(train[cfg],train.target)
            pred=model.predict(target[cfg])
        else: pred=regress(train[cfg],target[cfg],train.target)
        f=target.assign(score=pred)
    return f.groupby("item_no").score.sum()


def intermittent(h,daily,month):
    m=pd.Period(month,"M")
    ds=pd.date_range(m.start_time-pd.Timedelta(days=84),periods=84)
    f=daily[daily.day.isin(ds)&daily.item_no.isin(h.item_no)]
    positive=f.pivot(index="item_no",columns="day",values="positive").reindex(index=h.item_no,columns=ds).fillna(0).to_numpy()
    returns=f.pivot(index="item_no",columns="day",values="returns").reindex(index=h.item_no,columns=ds).fillna(0).to_numpy()
    v=np.zeros(len(h)); q=np.zeros(len(h))
    for i in range(84):
        active=positive[:,i]>0
        v=np.where(active&(v==0),positive[:,i],np.where(active,.1*positive[:,i]+.9*v,v))
        q=.1*active+.9*q
    return (q*v-returns.mean(axis=1))*m.days_in_month


def month_data(p,daily):
    result=daily.assign(month=daily.day.dt.strftime("%Y-%m")).groupby(["month","item_no"]).agg(
        actual_pos=("positive","sum"),actual_ret=("returns","sum"),actual_stores=("stores","sum"),
        actual_lines=("positive_lines","sum")).reset_index()
    return p.merge(result,on=["month","item_no"],how="left",validate="1:1")


def groups_pivot(group):
    cols=["lag1","mean3","mean6","s_positive_lag","growth"]
    kinds=group[group.scheme.isin(["scale","chain","behavior"])].copy()
    kinds["axis"]=kinds.scheme+"_"+kinds.group
    frame=kinds.pivot(index=["month","item_no"],columns="axis",values=cols)
    frame.columns=[f"gstore_{a}_{b}" for a,b in frame.columns]
    return frame.fillna(0).reset_index()


def run(a):
    out=a.output;a.output.mkdir(exist_ok=True,parents=True)
    with duckdb.connect() as c:
        p=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
        fine,groups,prices,daily,store=[read(c,a.cache,k) for k in ("fine","groups","prices","target_daily","orders_day_store")]
    original=len(p)
    assert not fine.duplicated(["month","item_no"]).any()
    p=p.merge(fine,on=["month","item_no"],validate="1:1").merge(groups_pivot(groups),on=["month","item_no"],validate="1:1")
    p=p.merge(prices,on=["month","item_no"],validate="1:1")
    daily.day=pd.to_datetime(daily.day)
    p=month_data(p,daily)
    set_counts=store[store.positive.gt(0)&store.store_no.notna()].groupby(["month","item_no"]).store_no.nunique().rename("unique_stores")
    p=p.merge(set_counts.reset_index(),on=["month","item_no"],how="left",validate="1:1")
    flows=["actual_pos","actual_ret","actual_lines","unique_stores"]
    p[flows]=p[flows].fillna(0) # No positive order flows in a complete observed calendar.
    assert len(p)==original and (p.actual_pos-p.actual_ret).eq(p.recorded_bottles).all()
    assert p.loc[p.actual_pos.gt(0),"unique_stores"].gt(0).all()
    p["past_top"]=p.state_last_top.eq(1)
    day,week=intervals(p,daily)
    metrics=[]; models=[]; predictions=[]; qraw=[]; group_coherence=[]
    source=Path("outputs/forecast_deepening")
    full=pd.read_csv(source/"full_category_item_ranks.csv",dtype={"item_no":str}).query("month<'2026-11'")
    truth={m:h.sort_values("rank") for m,h in full.groupby("month")}
    base=choose_columns(p,"D")
    finecols=[k for k in fine if k not in ("item_no","month")]
    fine_groups={"D":base,"daily":base+[k for k in finecols if k.startswith("d_")],
                 "weekly":base+[k for k in finecols if k.startswith("w_")],
                 "stores":base+[k for k in finecols if k.startswith("s_")],
                 "full":base+finecols,"lean":base+LEAN}
    groups_num=[k for k in p if k.startswith("gstore_")]
    lean_num=[k for k in fine_groups["lean"] if k!="g2_vendor"]
    gf=["lag1","mean3","mean6","s_positive_lag","growth"]
    for month,target in p[p.month.ge("2025-01")].groupby("month"):
        print(month,flush=True)
        start_month=str(pd.Period(month,"M")-24)
        train=train_slice(p,month,24)
        assert train.month.max()<month and train.month.min()==start_month
        old=str(pd.Period(month,"M")-1)
        positive_returns=target.d_returns28.to_numpy()*pd.Period(month,"M").days_in_month/28
        vectors={}
        def add(name,score,unit="net",elapsed=0,detail=""):
            score=np.asarray(score)
            assert np.isfinite(score).all()
            row,rank=score_rows(target,score,name,split_for(month),truth[month],truth[old],elapsed,len(train),24)
            if unit=="net":
                y=target.recorded_bottles.to_numpy()
                row.update(mae=np.abs(score-y).mean(),rmse=np.sqrt(np.mean((score-y)**2)))
                vectors[name]=score
            metrics.append(dict(row,unit=unit))
            pred=rank[["item_no","predicted_rank","score"]].copy()
            pred=pred.merge(target[["item_no","actual_pos","actual_ret","recorded_bottles","g1_lag1","g1_mean3","g1_share1","past_top","th_ratio","price_latest","price_age"]],
                      on="item_no",validate="1:1")
            pred["predicted_positive"]=pred.item_no.map(pd.Series(np.maximum(0,score+positive_returns),index=target.item_no)) if unit=="net" else np.nan
            if unit=="net": pred["predicted_net"]=pred.score
            pred["month"]=month;pred["model"]=name;pred["unit"]=unit
            predictions.append(pred)
            if month=="2025-01":
                fitted_months=0 if name in NO_SUPERVISED_MONTHS else 24
                seed=int(name.rsplit("seed",1)[1]) if "seed" in name else SEED
                models.append(dict(model=name,quantity_unit=unit,design=detail,seed=seed,training_months=fitted_months))
        for name,col in (("last_qty","g1_lag1"),("mean3","g1_mean3"),("mean6","g1_mean6"),("ewm","base_ewm")):
            add(name,target[col],detail=col)
        for family in ("ridge","lgb_reg","cat_reg","lgb_rank"):
            for group,cols in fine_groups.items():
                now=perf_counter()
                score,_,_,_=fit_predict(family,"standard",train,target,cols,month)
                add(f"{family}_{group}",score,"score" if family=="lgb_rank" else "net",perf_counter()-now,";".join(cols))
        for frames,prefix,keys in ((day,"day",("seasonal","day_average","day_ewm")),
                                   (week,"week",("w_last","w_mean","w_ewm"))):
            pre=frames[frames.month.between(start_month,old)]
            upcoming=frames[frames.month.eq(month)]
            for k in keys:
                add(prefix+"_"+k,aggregate_temporal(pre,upcoming,k).reindex(target.item_no),detail="Fixed-origin calendar subperiod baseline")
            for cat in ((False,True) if prefix=="day" else (False,)):
                now=perf_counter()
                model=prefix+("_catboost" if cat else "_lightgbm")
                add(model,aggregate_temporal(pre,upcoming,cat=cat).reindex(target.item_no),elapsed=perf_counter()-now,
                    detail="Direct calendar subperiod labels; no target observations used between origin and summation")
        now=perf_counter()
        add("day_tsb",intermittent(target,daily,month),elapsed=perf_counter()-now,
            detail="84 actual nonnegative positive-flow days; TSB alpha=beta=.10; returns estimated separately")
        for name,members in (("monthly_weekly",("lgb_reg_D","week_lightgbm")),
                             ("monthly_weekly_daily",("lgb_reg_D","week_lightgbm","day_lightgbm"))):
            add(name,np.mean([vectors[k] for k in members],axis=0),detail="Equal average net forecast bottles")
        now=perf_counter()
        score,_,_,_=fit_predict("lgb_reg","standard",train,target,base+groups_num,month)
        add("direct_group_features",score,elapsed=perf_counter()-now,detail="Historical scale, chain, behavior group features added")
        for scheme in ("scale","chain","behavior"):
            now=perf_counter()
            gf2=groups[groups.scheme.eq(scheme)&groups.month.between(start_month,month)].copy()
            tag=pd.get_dummies(gf2.group,dtype=float)
            x=pd.concat([gf2[gf],tag],axis=1)
            mask=gf2.month.lt(month).to_numpy()
            scores=regress(x[mask],x[~mask],gf2.loc[mask,"net"])
            candidates=gf2.loc[~mask,["item_no","group","net","mean3","s_positive_lag"]].copy().assign(score=scores)
            total=candidates.groupby("item_no").score.sum().reindex(target.item_no)
            assert candidates.groupby("item_no").net.sum().reindex(target.item_no).eq(target.recorded_bottles.to_numpy()).all()
            add(f"bottom_up_{scheme}",total,elapsed=perf_counter()-now,detail="Shared model across group and SKU; add leaf net forecast")
            if scheme=="scale":
                shares=candidates.s_positive_lag
                norms=shares.groupby(candidates.item_no).transform("sum")
                share=np.divide(shares,norms,out=np.zeros(len(shares)),where=norms.gt(0))
                share=np.where(norms.gt(0),share,1/candidates.groupby("item_no").group.transform("size"))
                totals=candidates.item_no.map(pd.Series(vectors["lgb_reg_D"],index=target.item_no))
                candidates["topdown"]=share*totals
                topdown=candidates.groupby("item_no").topdown.sum().reindex(target.item_no)
                assert np.allclose(topdown,vectors["lgb_reg_D"])
                group_coherence.append(dict(month=month,scheme=scheme,topdown_residual=np.max(np.abs(topdown-vectors["lgb_reg_D"])),
                    note="No prior store shares: equal group allocation, explicit policy; aggregate rankings identical"))
        x,z=train[lean_num],target[lean_num]
        now=perf_counter()
        r=np.maximum(0,regress(x,z,train.actual_ret))
        pos=np.maximum(0,regress(x,z,train.actual_pos))
        ret_prediction=r
        add("components_pos_returns",pos-r,elapsed=perf_counter()-now,detail="Nonnegative positive and return models")
        now=perf_counter()
        active=train.actual_pos.gt(0)
        stores=np.maximum(0,regress(x,z,train.unique_stores))
        each=np.maximum(0,regress(x[active],z,train.loc[active,"actual_pos"]/train.loc[active,"unique_stores"]))
        add("components_stores_strength",stores*each-r,elapsed=perf_counter()-now,detail="E[store counts] x positive conditional size; compare bias")
        now=perf_counter()
        lines=np.maximum(0,regress(x,z,train.actual_lines))
        line_size=np.maximum(0,regress(x[active],z,train.loc[active,"actual_pos"]/train.loc[active,"actual_lines"]))
        add("components_frequency_strength",lines*line_size-r,elapsed=perf_counter()-now,
            detail="E[line count] x conditional size; original transaction lines")
        add("components_blend",.5*vectors["lgb_reg_lean"]+.5*vectors["components_pos_returns"],
            detail="Equal expected net flow of direct and positive-minus-return forecasts")
        now=perf_counter()
        use=["price_latest","price_age"]
        known_train=train[use].notna().all(axis=1)
        known_target=target[use].notna().all(axis=1)
        fitted=vectors["lgb_reg_lean"].copy()
        fitted[known_target]=regress(train.loc[known_train,lean_num+use],target.loc[known_target,lean_num+use],
                                    train.loc[known_train,"recorded_bottles"])
        add("conditional_same_spec_price",fitted,elapsed=perf_counter()-now,detail="Two-year same-spec real price; fixed lean fallback if unavailable")
        for seed in (43,44):
            now=perf_counter()
            add(f"lgb_reg_lean_seed{seed}",regress(x,z,train.recorded_bottles,seed),elapsed=perf_counter()-now,
                detail=f"Numeric-only seed sensitivity; seed {seed}")
        add("lgb_reg_lean_numeric",regress(x,z,train.recorded_bottles),detail="Numeric-only comparison; seed 42")
        fractions=(train.loc[active,"actual_pos"]/train.loc[active,"actual_lines"]).corr(train.loc[active,"actual_lines"])
        group_coherence.append(dict(month=month,scheme="demand_components",conditional_size_line_count_correlation=fractions))
        quants=[]
        for name,alpha in (("q10",.1),("q25",.25),("q50",.5),("q75",.75),("q90",.9)):
            quants.append(regress(x,z,train.actual_pos,objective="quantile",alpha=alpha))
        ordered=np.sort(np.maximum(np.column_stack(quants),0),axis=1)
        for i,sku in enumerate(target.item_no):
            qraw.append(dict(month=month,item_no=sku,actual=target.actual_pos.iloc[i],return_forecast=ret_prediction[i],
                  **dict(zip(("q10","q25","q50","q75","q90"),ordered[i],strict=True))))
        csv(pd.DataFrame(metrics),out,"monthly_experiment_metrics")
    csv(pd.DataFrame(models),out,"experiment_configurations")
    csv(pd.DataFrame(group_coherence),out,"hierarchy_and_decomposition_checks")
    with duckdb.connect() as c:
        for name,frame in (("predictions",pd.concat(predictions,ignore_index=True)),("quantiles",pd.DataFrame(qraw))):
            c.register("frame",frame)
            c.execute("COPY frame TO ? (FORMAT parquet, COMPRESSION ZSTD)",[str(a.cache/(name+".parquet"))])
            c.unregister("frame")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("panel","cache","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=3): run(a)


if __name__=="__main__":
    main()
