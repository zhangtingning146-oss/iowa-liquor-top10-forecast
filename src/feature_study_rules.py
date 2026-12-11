"""Gate, purchasing-period and shortlist sensitivity with as-of cutoffs."""
import itertools
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from threadpoolctl import threadpool_limits

from .adaptive_forecasts import renewal
from .cross_category_data import CACHE as CROSS,MONTHS as CALENDAR,grids
from .cross_category_models import matrix,training
from .cross_category_screen import score
from .feature_study_data import OUT,CACHE,CODES,MONTHS,read_parquet
from .feature_study_search import Study,cfg,identity,errors
from .feature_study_special import baselines

GATE=["g1_line_frequency","g1_recency","g5_stores","g5_growth","d_growth14","d_positive28","g5_new","g5_stopped"]


def result(study,m,t,v):
    prev=study.y[str(pd.Period(m)-1)]
    return score(t.item_no.to_numpy(),v,study.y[m],prev,len(t))


def gates(study):
    specs=list(itertools.product((.01,.1,1,5,10,20,30,50,100,300),(6,12,18,24),(24,),("full",),("hard",)))
    specs+=list(itertools.product((20,),(12,),(12,24,48,96),("full","demand","stores"),("hard","soft")))
    specs=list(dict.fromkeys(specs))
    series=[]
    s=cfg("ridge","daily","gate_oof")
    # Every donor is a genuine out-of-sample prediction regardless of the eventual gate choice.
    donors=tuple(pd.period_range("2023-01","2026-10",freq="M").astype(str))
    for m in donors:
        v=study.evaluate(m,s)
        if v["status"]!="ok":
            raise RuntimeError(v)
        b=study.db.execute("SELECT pred FROM trials WHERE hash=? AND month=?",(identity(s),m)).fetchone()[0]
        series.append(study.groups[m].assign(daily_model=np.frombuffer(b,dtype="<f8")))
    history=pd.concat(series,ignore_index=True)
    rows=[];weight_rows=[]
    chosen=None
    for m in MONTHS:
        f=history[history.month.eq(m)]
        p=history[history.month.lt(m)]
        assert p.month.max()<m
        if m=="2026-01":
            vintage=pd.DataFrame(rows).groupby(["key","alpha","window","floor","input","clip"],as_index=False).agg(
                ndcg=("ndcg","mean"),precision=("precision","mean"))
            chosen=set(vintage.nlargest(5,"ndcg").key)|{"20_12_24_full_hard"}
            study.save("gate_selection",vintage.assign(code=study.code,chosen=vintage.key.isin(chosen)).sort_values("ndcg",ascending=False))
        for alpha,window,floor,sub,clip in specs:
            key=f"{alpha}_{window}_{floor}_{sub}_{clip}"
            if chosen is not None and key not in chosen:
                continue
            h=p[p.month.ge(str(pd.Period(m)-window))]
            diff=h.daily_model-h["ewm"]
            valid=diff.abs().ge(floor)
            tr=h[valid]
            target=((tr.actual_qty-tr["ewm"])/diff[valid]).clip(0,1)
            cols=(GATE if sub=="full" else GATE[:2]+GATE[4:6] if sub=="demand" else GATE[2:4]+GATE[6:])
            begin=perf_counter()
            if len(tr)>10:
                x,z=matrix(tr,f,cols,"ridge")
                w=Ridge(alpha=alpha).fit(x,target).predict(z)
                w=np.clip(w,0,1) if clip=="hard" else np.clip(w,.1,.9)
            else:
                w=np.repeat(.5,len(f))
            val=w*f.daily_model+(1-w)*f["ewm"]
            metrics=result(study,m,f,val.to_numpy())
            rows.append(dict(code=study.code,month=m,key=key,alpha=alpha,window=window,floor=floor,input=sub,clip=clip,
                last_label=h.month.max(),train_rows=len(tr),elapsed=perf_counter()-begin,
                weight_mean=w.mean(),weight_sd=w.std(),weight_low=(w<=.1).mean(),weight_high=(w>=.9).mean(),
                **metrics))
            if chosen is not None or key=="20_12_24_full_hard":
                weight_rows.extend(dict(code=study.code,month=m,key=key,item_no=i,weight=a) for i,a in zip(f.item_no,w,strict=True))
    study.save("gate",rows)
    study.save("gate_weights",weight_rows)


def classifiers(study):
    configs=list(itertools.product((.001,.01,.1,.3,1,3,10,100),("l1","l2","elasticnet"),("none","balanced")))
    rows=[]
    selected=None
    for month in MONTHS:
        if month=="2026-01":
            summary=pd.DataFrame(rows).groupby(["C","penalty","weight"],as_index=False).agg(brier=("brier","mean"),ndcg=("ndcg","mean"))
            selected={tuple(x) for x in summary.nsmallest(4,"brier")[["C","penalty","weight"]].to_numpy()}
        t=study.groups[month]
        train=training(study.p,month,24)
        cols=study.sets["core18"]
        x,z=matrix(train,t,cols,"ridge")
        y=train.actual_rank.le(10)
        actual=t.actual_rank.le(10).to_numpy()
        for C,pen,weight in configs:
            if selected is not None and (C,pen,weight) not in selected:
                continue
            args={"l1_ratio":.5} if pen=="elasticnet" else {}
            model=LogisticRegression(C=C,penalty=pen,solver="saga" if pen=="elasticnet" else "liblinear",
                    class_weight="balanced" if weight=="balanced" else None,max_iter=500,random_state=42,**args)
            start=perf_counter()
            model.fit(x,y)
            prob=model.predict_proba(z)[:,1]
            l=np.clip(np.where(actual,prob,1-prob),1e-8,1)
            rows.append(dict(code=study.code,month=month,C=C,penalty=pen,weight=weight,
                n_iter=model.n_iter_[0],brier=np.mean((prob-actual)**2),logloss=-np.log(l).mean(),elapsed=perf_counter()-start,
                **result(study,month,t,prob)))
    study.save("logistic",rows)


def business(study):
    raw=read_parquet(CROSS/"monthly.parquet")
    ids,q,_,seen,_=grids(raw[raw.code.eq(study.code)])
    cover=[];windows=[]
    d=read_parquet(CROSS/f"store_{study.code}.parquet")
    d.day=pd.to_datetime(d.day)
    day=d.groupby(["item_no","day"],as_index=False).positive.agg(["sum","max"]).reset_index()
    day=day[day["sum"]>0]
    day["share"]=day["max"]/day["sum"]
    by={k:g for k,g in day.groupby("item_no")}
    rules=[(120,.9,.5,4,.35)]+[(v,.9,.5,4,.35) for v in (60,240,480)]+[(120,v,.5,4,.35) for v in (.8,.95)]+[
      (120,.9,v,4,.35) for v in (.3,.7,.9)]+[(120,.9,.5,v,.35) for v in (3,5,6)]+[(120,.9,.5,4,v) for v in (.2,.5)]
    events=[]
    for m in MONTHS:
        j=CALENDAR.index(m); t=study.groups[m]; prior=study.y[str(pd.Period(m)-1)]; truth=study.y[m]
        for w in (3,6,9,12,18,70):
            eligible=set(ids[seen[max(0,j-w):j].any(axis=0)])
            newcomers=set(truth[:10])-set(prior[:10])
            cover.append(dict(code=study.code,month=m,window=w,n=len(eligible),precision_ceiling=len(eligible&set(truth[:10]))/10,
              entrant_hits=len(eligible&newcomers),entrants=len(newcomers)))
        origin=pd.Period(m).start_time
        stop=(pd.Period(m)+1).start_time
        for days in (7,14,21,28,42,56,90):
            newest=d[d.day.lt(origin)&d.day.ge(origin-pd.Timedelta(days=days))]
            older=d[d.day.lt(origin-pd.Timedelta(days=days))&d.day.ge(origin-pd.Timedelta(days=2*days))]
            qty=newest.groupby("item_no").net.sum()
            past=older.groupby("item_no").net.sum()
            grow=(qty-past.reindex(qty.index,fill_value=0))/days
            stores=newest[newest.positive.gt(0)].groupby("item_no").store_no.nunique()
            prior_stores=older[older.positive.gt(0)].groupby("item_no").store_no.nunique()
            change=(stores-prior_stores.reindex(stores.index,fill_value=0)).reindex(t.item_no,fill_value=0).to_numpy()
            for rule,v in [("recent_daily_scaled",qty.reindex(t.item_no,fill_value=0).to_numpy()*30/days),
                           ("ewm_plus_growth",t["ewm"].to_numpy()+7*grow.reindex(t.item_no,fill_value=0).to_numpy()),
                           ("ewm_plus_store_growth",t["ewm"].to_numpy()+6*change)]:
                windows.append(dict(code=study.code,month=m,days=days,rule=rule,**result(study,m,t,v)))
        if study.code not in ("1022200","1031200"):
            continue
        accum={rule:[0,0,0,0,0.,0.] for rule in rules}
        for sku in t.item_no:
            if sku not in by:
                continue
            g=by[sku]
            h=g[g.day.lt(origin)&g.day.ge(origin-pd.Timedelta(days=365))]
            if len(h)<5:
                continue
            y=g[g.day.ge(origin)&g.day.lt(stop)]
            qs=h["sum"].quantile([.8,.9,.95])
            for rule in rules:
                n,qv,share,min_events,cv=rule
                threshold=max(n,qs.loc[qv])
                ea=h[h["sum"].ge(threshold)&h.share.ge(share)].sort_values("day").day
                gap=ea.diff().dt.days.dropna()
                if len(ea)<min_events or gap.std(ddof=0)/gap.mean()>cv:
                    continue
                a=accum[rule]
                a[0]+=1
                elapsed=(origin-ea.iloc[-1]).days-1
                prediction=renewal(gap,elapsed,(stop-origin).days)
                if not np.isfinite(prediction):
                    continue
                a[1]+=1
                actual=int((y["sum"].ge(threshold)&y.share.ge(share)).any())
                baseline=ea.dt.to_period("M").nunique()/12
                a[2]+=actual;a[3]+=int(prediction>=.5)
                a[4]+=(actual-prediction)**2;a[5]+=(actual-baseline)**2
        for rule,a in accum.items():
            events.append(dict(code=study.code,month=m,rule=json.dumps(rule),regular=a[0],supported=a[1],actual=a[2],
                predicted=a[3],brier_sum=a[4],baseline_brier_sum=a[5]))
    study.save("coverage",cover)
    study.save("day_rules",windows)
    if events:
        study.save("cycles",events)


def run():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("gates","classifiers","business"))
    p.add_argument("codes",nargs="*",default=CODES)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for code in a.codes:
            s=Study(code)
            print(code,a.part,flush=True)
            globals()[a.part](s)


if __name__=="__main__":
    run()
