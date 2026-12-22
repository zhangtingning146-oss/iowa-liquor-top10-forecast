"""Time-isolated ranking, policy and advanced forecasting checks."""
import argparse
import hashlib
import json
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from . import advanced_forecast_models as previous
from .advanced_forecast_data import CODES
from .advanced_forecast_extra import values

OUT=previous.OUT.with_name("final_research")
CACHE=previous.CACHE.with_name("final_research")
MONTHS=previous.MONTHS
SEED=42
POLICIES={"license_2023":("2022-06","2023-01"),"agency_2023":("2023-04","2023-07")}
NEURAL=("deepar","nhits","tft","gnn","gnn_self")
STAT=("structural_smooth","structural_adaptive","pool_supplier","pool_item_supplier",
      "policy_control","policy_license_2023","policy_agency_2023","policy_both",
      "rank_linear_refit","rank_difficulty","rank_boundary_refit","rank_pair_control","rank_pair_margin")


def inputs(code):
    p=previous.baseline_panel(previous.read_parquet(previous.CACHE/f"panel_{code}.parquet"))
    p=p[p.month.le(MONTHS[-1])].copy()
    oof=previous.read_parquet(previous.CACHE/f"oof_{code}.parquet")
    p=p.merge(oof[oof.month.le(MONTHS[-1])],on=["month","item_no"],how="left",validate="one_to_one")
    truth=previous.truth_for(code)
    parts=[]
    p=p.sort_values(["month","item_no"]).reset_index(drop=True)
    for month,block in p.groupby("month",sort=True):
        valid=truth[month]
        ids=block.item_no.to_numpy()
        end=max(len(block),len(valid))+1
        ranks=valid.actual_rank.reindex(ids,fill_value=end).to_numpy()
        mask=block.ridge_oof.notna()
        pred=block.loc[mask,"ridge_oof"].rank(method="first",ascending=False)
        error=np.abs(pred.to_numpy()-ranks[mask.to_numpy()])
        parts.append(pd.Series(error,index=pred.index))
    p["past_oof_error"]=pd.concat(parts)
    p["difficulty_signal"]=p.groupby("item_no",sort=False).past_oof_error.transform(
        lambda s:s.shift(1).ewm(halflife=6,min_periods=2,adjust=False).mean())
    p["difficulty_donors"]=p.groupby("item_no",sort=False).past_oof_error.transform(
        lambda s:s.notna().shift(1,fill_value=False).cumsum())
    group_mean=p.groupby("month").difficulty_signal.transform("median").fillna(1).clip(lower=1)
    p["weight"]=np.sqrt(p.difficulty_signal.fillna(group_mean)/group_mean).clip(.5,2)
    p["difficulty"]=p.weight
    return p,truth


def state_space(target,adaptive):
    h=target[[f"seq{k}" for k in range(24,0,-1)]].to_numpy()
    n=len(h)
    transition=np.eye(6)
    transition[0,1]=1
    transition[1,1]=.85
    for k in (1,2):
        i=2*k
        w=k*2*np.pi/12
        transition[i:i+2,i:i+2]=[[np.cos(w),np.sin(w)],[-np.sin(w),np.cos(w)]]
    obs=np.array([1.,0.,1.,0.,1.,0.])
    y=np.arcsinh(h/24)
    observed=np.isfinite(y)
    initial=np.argmax(observed,axis=1)
    s=np.zeros((n,6))
    s[:,0]=np.nan_to_num(y[np.arange(n),initial])
    cov=np.broadcast_to(np.diag([1.,.15,.2,.2,.1,.1]),(n,6,6)).copy()
    q0=.12 if adaptive else .025
    q=np.diag([q0,q0/6,.012,.012,.005,.005])
    for j,z in enumerate(y.T):
        s=s@transition.T
        cov=transition@cov@transition.T+q
        innovation=np.where(observed[:,j],z-s@obs,0.)
        proj=cov@obs
        gain=proj/(.20+proj@obs)[:,None]
        gain*=observed[:,j,None]
        s+=gain*innovation[:,None]
        cov-=gain[:,:,None]*proj[:,None,:]
    return 24*np.sinh((s@transition.T@obs).clip(-9,9))


def mixed_pool(old,target,full):
    cols=previous.columns(old,"lean")
    x,b,_,_=previous.make_matrix(old,target,cols,previous.Spec("pool"))
    sku = OneHotEncoder(handle_unknown="ignore")
    vendor = OneHotEncoder(handle_unknown="ignore")
    v0=vendor.fit_transform(old[["g2_vendor"]].fillna("__unknown__").astype(str))
    v1=vendor.transform(target[["g2_vendor"]].fillna("__unknown__").astype(str))
    fixed=[sparse.csr_matrix(x),v0*2]
    future=[sparse.csr_matrix(b),v1*2]
    if full:
        u0=sku.fit_transform(old[["item_no"]])
        u1=sku.transform(target[["item_no"]])
        fixed.extend([u0*1.5,u0.multiply(x[:,0,None])*.35])
        future.extend([u1*1.5,u1.multiply(b[:,0,None])*.35])
    model=Ridge(alpha=30,solver="lsqr",tol=1e-5)
    model.fit(sparse.hstack(fixed,format="csr"),old.actual_qty)
    return model.predict(sparse.hstack(future,format="csr"))


def policy_features(p,kind):
    result=p.copy()
    keys=[]
    for name,(known,effective) in POLICIES.items():
        if kind not in (name,"both"):
            continue
        flag=(p.month.ge(effective)&p.month.gt(known)).astype(float)
        result[name]=flag
        key=name+"_size"
        size=p.g5_stores3.clip(lower=0)
        result[key]=flag*np.log1p(size)
        keys.extend((name,key))
    return result,keys


def paired_rank(old,a,b,weighted):
    rows=[]
    signs=[]
    scales=[]
    rng=np.random.default_rng(SEED)
    for ix in old.groupby("month",sort=False).indices.values():
        g=old.iloc[ix]
        rank=g.actual_rank.fillna(9999).to_numpy()
        past=g.past_rank.between(6,20).to_numpy()
        relevant=np.flatnonzero((rank<=30)|past)
        if len(relevant)<2:
            continue
        u,v=np.triu_indices(len(relevant),1)
        left,right=relevant[u],relevant[v]
        good=rank[left]!=rank[right]
        left,right=left[good],right[good]
        w=np.ones(len(left))
        if weighted:
            qty=g.actual_qty.to_numpy()
            margin=np.abs(qty[left]-qty[right])
            typical=max(float(np.median(margin)),24.)
            difficulty=g.weight.to_numpy()
            w=np.clip(np.sqrt(margin/typical+.25)*np.sqrt(difficulty[left]*difficulty[right]),.25,4.)
            w/=w.mean()
        swap=rng.random(len(left))<.5
        left,right=np.where(swap,right,left),np.where(swap,left,right)
        rows.append(a[ix[left]]-a[ix[right]])
        signs.append(rank[left]<rank[right])
        scales.append(w)
    fit=LogisticRegression(C=.1,max_iter=500)
    fit.fit(np.vstack(rows),np.concatenate(signs),sample_weight=np.concatenate(scales))
    return fit.decision_function(b)


def stat(kind,p,old,target):
    if kind.startswith("structural"):
        return state_space(target,kind.endswith("adaptive"))
    if kind.startswith("pool"):
        return mixed_pool(old,target,kind=="pool_item_supplier")
    if kind.startswith("policy"):
        key=kind.removeprefix("policy_")
        old,fields=policy_features(old,key)
        target,_=policy_features(target,key)
        cols=previous.columns(p,"daily")+fields
        a,b,_,_=previous.make_matrix(old,target,cols,previous.Spec(kind))
        return Ridge(alpha=30).fit(a,old.actual_qty).predict(b)
    pairs=kind.startswith("rank_pair")
    spec=previous.Spec(kind,"pair" if pairs else "rank")
    a,b,_,_=previous.make_matrix(old,target,previous.columns(p,"daily"),spec)
    if pairs:
        return paired_rank(old,a,b,kind.endswith("margin"))
    model=previous.tree("rank",SEED)
    model.set_params(label_gain=list(range(11)),lambdarank_truncation_level=15)
    weight=None
    if kind=="rank_difficulty":
        weight=old.weight/old.groupby("month").weight.transform("mean")
    if kind=="rank_boundary_refit":
        weight=pd.Series(np.where(old.past_rank.between(6,20),2.,1.),index=old.index)
        weight/=weight.groupby(old.month).transform("mean")
    model.fit(a,previous.relevance(old,"linear"),group=old.groupby("month",sort=False).size().tolist(),
              sample_weight=weight)
    return model.booster_.predict(b,num_threads=2)


def graph_store(code):
    store=previous.read_parquet(previous.SOURCE/f"store_{code}.parquet")
    store=store[store.day.lt("2026-11-01")&store.store_no.notna()&store.positive.gt(0)].copy()
    store["month"]=store.day.dt.strftime("%Y-%m")
    parts={m:g[["item_no","store_no"]].drop_duplicates() for m,g in store.groupby("month",sort=False)}
    @lru_cache(maxsize=100)
    def adjacency(month,ids,no_graph=False):
        n=len(ids)
        if no_graph:
            return np.zeros((n,n),dtype=np.float32)
        past=str(pd.Period(month)-1)
        edges=parts[past]
        ix=pd.Index(ids).get_indexer(edges.item_no)
        st,_=pd.factorize(edges.store_no)
        valid=ix>=0
        incidence=sparse.csr_matrix((np.ones(valid.sum()),(ix[valid],st[valid])),shape=(n,st.max()+1))
        overlap=(incidence@incidence.T).toarray()
        totals=overlap.diagonal().copy()
        denom=np.sqrt(totals[:,None]*totals[None,:])
        score=np.divide(overlap,denom,out=np.zeros_like(overlap),where=denom>0)
        score[overlap<2]=0
        np.fill_diagonal(score,0)
        # Each item receives up to eight neighbors ordered by cosine overlap, then by item ID.
        best=np.lexsort((np.arange(n)[None,:]+np.zeros_like(score),-score),axis=1)[:,:8]
        z=np.zeros_like(score)
        indices=np.arange(n)[:,None]
        z[indices,best]=score[indices,best]
        return (z/np.maximum(z.sum(1,keepdims=True),1e-9)).astype(np.float32)
    return lambda month,ids,no_graph=False:adjacency(month,tuple(ids),no_graph)


def auxiliary(code,old,month,truth):
    ahead=[old.actual_qty.to_numpy()]
    origins=pd.PeriodIndex(old.month,freq="M")
    dates=[(origins+lag).astype(str) for lag in (1,2)]
    if not all((future<month).all() for future in dates):
        raise ValueError("N-HiTS auxiliary labels cross cutoff")
    series=pd.concat({m:g.actual_qty for m,g in truth.items() if m<month})
    for future in dates:
        key=pd.MultiIndex.from_arrays([future,old.item_no])
        ahead.append(series.reindex(key,fill_value=0).to_numpy())
    return np.column_stack(ahead)


def run(code,phase,device,width,history,epochs,seed,months):
    import ctypes
    import os

    class Memory(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[
            (name,ctypes.c_size_t) for name in ("peak","rss","q1","q2","q3","q4","pagefile","peak_pagefile")]

    def rss():
        if os.name!="nt":
            import resource
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        payload=Memory()
        payload.cb=ctypes.sizeof(Memory)
        handle=ctypes.c_void_p(-1)
        ok=ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(payload),payload.cb)
        return payload.rss if ok else -1
    if phase=="neural":
        import torch
        from .final_research_neural import fit
        torch.set_num_threads(2)
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("The selected PyTorch build cannot access CUDA")
        if device=="cuda":
            torch.set_float32_matmul_precision("high")
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    p,truth=inputs(code)
    graph=graph_store(code) if phase=="neural" else None
    for month in months:
        target=p[p.month.eq(month)].sort_values("item_no")
        for kind in NEURAL if phase=="neural" else STAT:
            settings=dict(revision=2,model=kind,phase=phase,device=device,width=width,history=history,epochs=epochs,seed=seed,window=36 if kind.startswith("policy") else 24)
            key=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]
            folder=CACHE/f"{code}_{month}_{key}"
            folder.mkdir(exist_ok=True)
            path=folder/"run.json"
            if path.exists():
                continue
            last=month
            if kind=="nhits":
                last=str(pd.Period(month)-2)
            old=p[p.month.lt(last)&p.month.ge(str(pd.Period(month)-settings["window"]))].sort_values(["month","item_no"])
            assert old.month.max()<month and target.month.eq(month).all() and month<=MONTHS[-1]
            start=perf_counter()
            rss_before=rss()
            row=dict(code=code,month=month,key=key,first=old.month.min(),last=old.month.max(),training_rows=len(old),**settings)
            try:
                if phase=="neural":
                    y=auxiliary(code,old,month,truth) if kind=="nhits" else np.tile(old.actual_qty.to_numpy()[:,None],(1,3))
                    z,bounds,curve,counts=fit(kind,old,target,graph,device,width,history,epochs,seed,y)
                    row.update(counts,curve=curve)
                else:
                    z=stat(kind,p,old,target)
                    bounds=None
                if not np.isfinite(z).all():
                    raise ValueError("nonfinite predictions")
                rank=kind.startswith("rank_")
                scored,detail=previous.rank_evaluation(target,truth[month],truth[str(pd.Period(month)-1)],z)
                if not rank:
                    previous.quantity_metrics(scored,detail,target)
                if bounds is not None:
                    detail["lo"],detail["hi"]=bounds
                    row["coverage80"]=detail.actual_qty.between(detail.lo,detail.hi).mean()
                    row["interval_width80"]=(detail.hi-detail.lo).mean()
                previous.write_parquet(detail.assign(code=code,model=kind,kind="rank" if rank else "point"),folder/"predictions.parquet")
                row.update(status="ok",mae=scored.get("mae"),precision=scored["precision"],ndcg=scored["ndcg"])
            except Exception as error:
                row.update(status="failed",error=f"{type(error).__name__}: {error}")
            row.update(seconds=perf_counter()-start,rss_before=rss_before,rss_after=rss())
            path.write_text(json.dumps(row,default=str,allow_nan=False),encoding="utf-8")
            print(code,month,kind,row["status"],round(row["seconds"],2),row.get("error",""),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["stat","neural"])
    parser.add_argument("codes",nargs="*",default=CODES)
    parser.add_argument("--months",nargs="+",default=MONTHS)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--width",type=int,default=16)
    parser.add_argument("--history",type=int,default=12)
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    with threadpool_limits(2):
        for code in args.codes:
            run(code,args.phase,args.device,args.width,args.history,args.epochs,args.seed,args.months)
