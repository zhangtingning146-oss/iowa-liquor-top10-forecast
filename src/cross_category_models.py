"""Rolling category fits, matched ablations and cross-category supervision."""
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .adaptive_results import paired_stats
from .cross_category_data import OUT,CACHE,EVAL,MONTHS,WH,read_parquet,write_parquet
from .cross_category_screen import BASE
from .system_study_models import model_for

SEED=42
LEAN=("d_net7","d_net14","d_net28","d_growth14","d_active28","d_last_positive_days",
      "d_last_positive_defined","w_slope4","w_slope8","s_stores14","s_growth14","s_peak_line_share","s_peak_line_defined")
Y="actual_qty"
LIMIT=24


def training(panel,origin,window):
    old=panel[panel.month.lt(origin)]
    if window!="expanding":
        old=old[old.month.ge(str(pd.Period(origin)-window))]
    assert not old.empty and old.month.max()<origin
    return old


def groups(frame):
    cols=pd.MultiIndex.from_frame(frame[["code","month"]])
    assert cols.is_monotonic_increasing
    return frame.groupby(["code","month"],sort=False).size().to_list()


def features(p):
    g={f"g{i}":[k for k in p if k.startswith(f"g{i}_")] for i in range(1,8)}
    g["g6"]=[k for k in p if k.startswith(("d_","w_","s_"))]
    return g


def matrix(train,target,cols,family):
    cats=[k for k in cols if k in ("g2_vendor","code")]
    num=[k for k in cols if k not in cats]
    a=train[num].to_numpy(dtype=float)
    b=target[num].to_numpy(dtype=float)
    a[~np.isfinite(a)]=np.nan
    b[~np.isfinite(b)]=np.nan
    if family=="ridge":
        known=np.isfinite(a)
        n=known.sum(axis=0)
        avg=np.divide(np.nansum(a,axis=0),n,out=np.zeros(a.shape[1]),where=n>0)
        centered=a-avg
        scale=np.sqrt(np.divide(np.nansum(centered**2,axis=0),n,out=np.ones(a.shape[1]),where=n>0))
        scale[scale==0]=1
        # Missing is represented by the zero of the standardized coordinate and a separate state.
        a=np.hstack((np.nan_to_num(centered/scale),(~known).astype(float)))
        b=np.hstack((np.nan_to_num((b-avg)/scale),(~np.isfinite(b)).astype(float)))
    if cats:
        encoder=OneHotEncoder(handle_unknown="ignore",min_frequency=5,sparse_output=False)
        a=np.hstack((a,encoder.fit_transform(train[cats].fillna("__missing__").astype(str))))
        b=np.hstack((b,encoder.transform(target[cats].fillna("__missing__").astype(str))))
    return a,b


def fit(train,target,cols,family,config,log,normalized=False,balance=False,alpha=None,trees=None,labels="linear"):
    assert len(target) and train.month.max()<target.month.iloc[0] and target.month.nunique()==1
    train=train.sort_values(["code","month","item_no"])
    t=perf_counter()
    a,b=matrix(train,target,cols,family)
    prep=perf_counter()-t
    template=model_for(family)
    if alpha is not None:
        template.set_params(alpha=alpha)
    if trees is not None:
        template.set_params(n_estimators=trees,num_leaves=9,max_depth=4,reg_lambda=6)
    w=None
    if balance:
        n=train.groupby("code")[Y].transform("size").to_numpy()
        w=1/n
        w/=w.mean()
    if family=="lgb_rank":
        y=((11-train.actual_rank).clip(0,10) if labels=="linear" else train.actual_rank.le(10)).fillna(0).to_numpy(dtype=int)
        kwargs=dict(group=groups(train))
    else:
        y=train[Y].to_numpy()
        if normalized:
            y=y/train.scale_cat.to_numpy()
        kwargs={}
    if family=="cat_reg":
        kwargs["verbose"]=False
    if w is not None:
        kwargs["sample_weight"]=w
    start=datetime.now().astimezone()
    t=perf_counter()
    template.fit(a,y,**kwargs)
    duration=perf_counter()-t
    stop=datetime.now().astimezone()
    t=perf_counter()
    z=template.booster_.predict(b,num_threads=2) if family.startswith("lgb") else template.predict(b)
    if normalized and family!="lgb_rank":
        z*=target.scale_cat.to_numpy()
    pred=perf_counter()-t
    log.append(dict(code=target.code.iloc[0],month=target.month.iloc[0],model=config,family=family,train_rows=len(a),
        inputs_raw=len(cols),inputs_model=a.shape[1],first=train.month.min(),last=train.month.max(),months=train.month.nunique(),
        categories=train.code.nunique(),started=start.isoformat(),ended=stop.isoformat(),prep_seconds=prep,
        train_seconds=duration,predict_seconds=pred,threads=2,device="CPU"))
    return z


def shortlist(f):
    seed=f.nlargest(20,"ewm").item_no
    available=f[~f.item_no.isin(seed)]
    trend=available[available.d_growth28.ge(24)&available.d_positive28.ge(48)].nlargest(8,"d_growth28").item_no
    stores=available[available.s_growth14.ge(4)&available.d_positive28.ge(48)].nlargest(8,"s_growth14").item_no
    returning=available[available.g1_top_count.ge(2)&~available.past_rank.le(10)].nlargest(8,"mean6").item_no
    return set(seed)|set(trend)|set(stores)|set(returning)


def gate(known,target,ridge,log):
    assert known.empty or known.month.max()<target.month.iloc[0]
    keys=["g1_line_frequency","g1_growth","g1_recency","g1_count3","g5_stores","g5_growth","d_growth14"]
    if len(known):
        diff=known.lean_fit-known["ewm"]
        use=diff.abs().ge(24)
        old=known[use]
    else:
        old=known
    if len(old)>10:
        t=perf_counter()
        x,z=matrix(old,target,keys,"ridge")
        prep=perf_counter()-t
        start=datetime.now().astimezone()
        t=perf_counter()
        model=Ridge(alpha=20).fit(x,((old[Y]-old["ewm"])/diff.loc[use]).clip(0,1))
        duration=perf_counter()-t
        stop=datetime.now().astimezone()
        t=perf_counter()
        w=model.predict(z).clip(0,1)
        log.append(dict(code=target.code.iloc[0],month=target.month.iloc[0],model="ridge_gate",family="ridge",
          train_rows=len(old),inputs_raw=len(keys),inputs_model=x.shape[1],first=old.month.min(),last=old.month.max(),
          months=old.month.nunique(),categories=1,started=start.isoformat(),ended=stop.isoformat(),
          prep_seconds=prep,train_seconds=duration,predict_seconds=perf_counter()-t,threads=2,device="CPU"))
    else:
        w=.5
    return w*ridge+(1-w)*target["ewm"].to_numpy()


def independent(p,code,log):
    g=features(p)
    core=sum((g[f"g{i}"] for i in range(1,5)),[])
    flow=core+["g5_stores","g5_lines","g1_positive"]
    lean=core+list(LEAN)
    full=core+g["g5"]+g["g6"]
    specials={m:shortlist(t) for m,t in p.groupby("month")}
    p=p.copy()
    p["in_special"]=[sku in specials[m] for m,sku in zip(p.month,p.item_no,strict=True)]
    rows=[]; past=[]
    for m,t in p[p.month.ge("2024-01")].groupby("month"):
        old=training(p,m,LIMIT)
        r=fit(old,t,lean,"ridge","ridge_daily",log)
        match=t.assign(lean_fit=r)
        if m not in EVAL:
            past.append(match)
            continue
        v={k:(t[k].to_numpy(),"bottles") for k in BASE}
        v["ridge_daily"]=(r,"bottles")
        v["ridge_flow"]=(fit(old,t,flow,"ridge","ridge_flow",log),"bottles")
        v["lgb_reg"]=(fit(old,t,core+g["g6"],"lgb_reg","lgb_reg",log),"bottles")
        v["cat_reg"]=(fit(old,t,lean,"cat_reg","cat_reg",log),"bottles")
        for name,cols in (("lambda",core),("lambda_enhanced",full)):
            v[name]=(fit(old,t,cols,"lgb_rank",name,log),"rank_score")
        spec=fit(old[old.in_special],t,full,"lgb_rank","lambda_specialist",log)
        base_order=np.lexsort((t.item_no.to_numpy(),-t["ewm"].to_numpy()))
        rr=np.empty(len(t))
        rr[base_order]=-np.arange(1,len(t)+1)
        ix=np.flatnonzero(t.in_special)
        rr[ix[np.lexsort((t.item_no.to_numpy()[ix],-spec[ix]))]]=np.sort(rr[ix])[::-1]
        v["lambda_specialist"]=(rr,"rank_score")
        prev=pd.concat(past,ignore_index=True)
        v["ridge_gate"]=(gate(prev[prev.month.ge(str(pd.Period(m)-12))],t,r,log),"bottles")
        band=t.past_rank.between(6,20)
        stable=t.past_rank.le(5)&t.g1_top_count.ge(2)
        v["dual"]=(np.where(stable,r,np.where(band,v["lgb_reg"][0],t["ewm"])),"bottles")
        past.append(match)

        for name,pref,fw,kwargs in [
            ("tune_ridge36",flow,"ridge",{"window":36}),("tune_ridge_exp",flow,"ridge",{"window":"expanding"}),
            ("tune_ridge_alpha100",flow,"ridge",{"alpha":100}),("tune_lgb_shallow",core+g["g6"],"lgb_reg",{"trees":40}),
            ("tune_lambda_binary",full,"lgb_rank",{"labels":"binary"})]:
            win=kwargs.pop("window",24)
            v[name]=(fit(training(p,m,win),t,pref,fw,name,log,**kwargs),"rank_score" if fw=="lgb_rank" else "bottles")
        cols=[]
        for n in range(1,8):
            cols.extend(g[f"g{n}"])
            name=f"ablate_cumulative_G{n}"
            v[name]=(fit(old,t,cols,"ridge",name,log),"bottles")
        for name,(val,unit) in v.items():
            rows.append(t[["month","code","item_no"]].assign(model=name,unit=unit,value=val))
    return pd.concat(rows,ignore_index=True)


def global_runs(base,selected,log):
    picked=base[base.code.isin(selected)&base.code.ne(WH)]
    broad=base[base.code.ne(WH)]
    cols=features(base)["g1"]+[k for k in features(base)["g3"] if k not in ("g3_state","g3_category")]+features(base)["g4"]+["g5_stores"]
    rows=[]
    for month in EVAL:
        for code in sorted(set(selected)-{WH}):
            target=picked[picked.month.eq(month)&picked.code.eq(code)]
            old=training(picked,month,24)
            local=old[old.code.eq(code)]
            others=old[old.code.ne(code)]
            all_old=training(broad,month,24)
            args=[
                ("joint_local_matched",local,cols,"ridge",False,False),
                ("joint_selected_raw",old,cols+["code"],"ridge",False,False),
                ("joint_selected_scaled",old,cols+["code"],"ridge",True,True),
                ("joint_global_scaled",all_old,cols+["code"],"ridge",True,True),
                ("joint_leave_out",others,cols+["code"],"ridge",True,True),
                ("joint_selected_rank",old,cols+["code"],"lgb_rank",False,True)]
            for name,tr,fs,fam,norm,bal in args:
                val=fit(tr,target,fs,fam,name,log,normalized=norm,balance=bal)
                rows.append(target[["month","code","item_no"]].assign(model=name,value=val,unit="rank_score" if fam=="lgb_rank" else "bottles"))
                if name=="joint_leave_out":
                    # Add a target-domain correction trained on previous overlapping rows only.
                    correction=local.assign(actual_qty=local[Y]-local["ewm"])
                    local_adjust=fit(correction,target,cols,"ridge","joint_domain_correction",log)
                    blend=.5*val+.5*(target["ewm"].to_numpy()+local_adjust)
                    rows.append(target[["month","code","item_no"]].assign(model="joint_target_adapt",value=blend,unit="bottles"))
    return pd.concat(rows,ignore_index=True)


def run_independent():
    names=pd.read_csv(OUT/"selected_categories.csv",dtype={"code":str}).code.tolist()
    for code in names:
        print(code,flush=True)
        t=perf_counter();log=[]
        p=read_parquet(CACHE/f"panel_{code}.parquet")
        result=independent(p,code,log)
        write_parquet(result,CACHE/f"pred_{code}.parquet")
        pd.DataFrame(log).to_csv(CACHE/f"runtime_{code}.csv",index=False)
        pd.DataFrame([dict(stage="independent",code=code,wall_seconds=perf_counter()-t)]).to_csv(CACHE/f"wall_{code}.csv",index=False)


def run_joint():
    names=pd.read_csv(OUT/"selected_categories.csv",dtype={"code":str}).code.tolist()
    t=perf_counter();log=[]
    base=read_parquet(CACHE/"all_basic.parquet")
    result=global_runs(base,names,log)
    write_parquet(result,CACHE/"pred_joint.parquet")
    pd.DataFrame(log).to_csv(CACHE/"runtime_joint.csv",index=False)
    pd.DataFrame([dict(stage="joint",code="all",wall_seconds=perf_counter()-t)]).to_csv(CACHE/"wall_joint.csv",index=False)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["independent","joint","all"])
    args=p.parse_args()
    with threadpool_limits(limits=2):
        if args.stage in ("independent","all"):
            run_independent()
        if args.stage in ("joint","all"):
            run_joint()
