"""Finite, shared-candidate panel experiments. No November outcomes are read."""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import warnings

import duckdb
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import kendalltau
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMRegressor,LGBMRanker
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits

from .advanced_forecast_data import CACHE,CODES,ORIGIN,OUT
from .cross_category_data import CACHE as SOURCE,read_parquet,write_parquet
from .cross_category_screen import score
from .cross_category_models import LEAN,features,training
from .feature_study_data import MONTHS

BASE = ("last","mean3","weighted6","ewm","year","season75","ewm6","holt","kalman","sba","tsb")
RANK_COLS = ("rank_raw","rank_percentile","rank_no_orders","rank_change","rank_median12","rank_sd12",
             "rank_mean3","rank_mean6","rank_mean12","rank_pctmean3","rank_pctmean6","rank_pctmean12")
SEED = 42


@dataclass(frozen=True)
class Spec:
    name: str
    family: str = "ridge"
    inputs: str = "core"
    window: int = 24
    encoding: str = "freq5"
    alpha: float = 30
    label: str = "linear"
    weight: str = ""
    offset: str = ""
    transform: str = "absolute"
    seed: int = SEED

    @property
    def key(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()[:16]


def specs(code):
    alpha = {"1022200":10,"1031100":100,"1031200":300,"1011200":3000,"1012100":300}[code]
    ridge = [Spec(f"ridge_{key}",inputs=key,alpha=alpha) for key in
             ("core","daily","lean","region","stores","external","new","peers","rank_raw","rank_pct","rank_history","price_history")]
    enc = [Spec("ridge_"+e,encoding=e,alpha=alpha) for e in ("none","freq15","pct1","sparse5","history")]
    native = [Spec("cat_ohe","cat","daily")]
    windows = [Spec(f"ridge_{w}",inputs="daily",window=w,alpha=alpha) for w in (12,36,48,0)]
    dynamic = [Spec("ridge_decay",inputs="daily",alpha=alpha,weight="recency"),
               Spec("item_partial_pool","hierarchical","daily",alpha=alpha),
               Spec("vendor_item_partial_pool","hierarchical","daily",alpha=alpha,weight="vendor"),
               Spec("lgb_daily","lgb","daily"),Spec("lgb_new","lgb","new")]
    residual = [Spec(f"{f}_{o}_{t}","residual_"+f,"daily",offset=o,transform=t,alpha=alpha) for f,o,t in [
        ("ridge","ewm","absolute"),("ridge","year","absolute"),("ridge","season75","absolute"),
        ("ridge","ridge_oof","absolute"),("lgb","ewm","absolute"),("cat","season75","absolute"),
        ("ridge","season75","standardized"),("lgb","ridge_oof","relative")]]
    ranking = [Spec("rank_"+label,"rank","daily",label=label) for label in
                ("linear","binary","top20","top30","band","volume","threshold","edge")]
    ranking += [Spec("rank_exponential","rank","daily",weight="exponential"),
                Spec("rank_hard","rank","daily",weight="difficulty"),
                Spec("rank_boundary","rank","daily",weight="boundary"),
                Spec("rank_net","pair","lean",weight="boundary"),
                Spec("rank_net_volume","pair","lean",weight="volume")]
    deep = [Spec("gru12","gru","sequence"),Spec("gru24","gru","sequence",alpha=24),
            Spec("gru12_seed73","gru","sequence",seed=73),Spec("mixer12","mixer","sequence")]
    probability = [Spec("lgb_quantile","quantile","daily")]
    return ridge+enc+native+windows+dynamic+residual+ranking+deep+probability


def baseline_panel(p):
    h = p[[f"seq{k}" for k in range(12,0,-1)]].to_numpy(dtype=float)
    for k in (1,2,3,6,12):
        p[f"g1_lag{k}"]=p[f"seq{k}"]
    for w in (3,6,12):
        tail=pd.DataFrame(h[:,-w:])
        p[f"g1_mean{w}"]=tail.mean(axis=1)
        p[f"g1_std{w}"]=tail.std(axis=1,ddof=0)
    q = np.nan_to_num(h)
    p["ewm6"] = pd.DataFrame(q.T).ewm(halflife=6,adjust=False).mean().iloc[-1].to_numpy()
    p["season75"] = .75*p.year+.25*p["ewm"]
    gain=.35
    level=q[:,0].copy()
    trend=np.zeros(len(p))
    state=q[:,0].copy()
    variance=np.full(len(p),4.)
    occurrence=np.zeros(len(p))
    size=np.zeros(len(p))
    interval=np.ones(len(p))
    gap=np.ones(len(p))
    croston=np.zeros(len(p))
    for j, v in enumerate(q.T):
        legal=np.isfinite(h[:,j])
        last=level.copy()
        level=np.where(legal,gain*v+(1-gain)*(level+.75*trend),level)
        trend=np.where(legal,.1*(level-last)+.9*.75*trend,trend)
        variance+=.3
        k=variance/(variance+1.5)
        state=np.where(legal,state+k*(v-state),state)
        variance*=1-k
        hit=v>0
        occurrence=np.where(legal,.2*hit+.8*occurrence,occurrence)
        size=np.where(hit,np.where(size==0,v,.2*v+.8*size),size)
        interval=np.where(hit,np.where(croston==0,gap,.2*gap+.8*interval),interval)
        croston=np.where(hit,np.where(croston==0,v,.2*v+.8*croston),croston)
        gap=np.where(hit,1,gap+legal)
    p["holt"]=level+.75*trend
    p["kalman"]=.65*state+.35*p.year
    p["sba"]=.9*croston/interval+np.minimum(q,0).mean(axis=1)
    p["tsb"]=occurrence*size+np.minimum(q,0).mean(axis=1)
    return p


def columns(p, mode):
    d=features(p)
    core=[k for part in ("g1","g2","g3","g4") for k in d[part]]
    core+=["g5_stores","g5_stores3","g5_lines","g5_intensity"]
    daily=core+list(LEAN)
    if mode=="core":
        return core
    if mode=="lean":
        return ["g1_lag1","g1_lag12","g1_mean3","g1_mean12","g1_recency","g1_share",
                "g2_ml","g4_sin","g4_cos","g5_stores","d_net14","s_growth14","d_active28"]
    if mode=="daily":
        return daily
    prefix={"region_all":("region_","store_"),"region":("region_",),"stores":("store_",),"external":("region_ext_",),
            "new":("region_","store_","peer_","new_price_","rank_"),"peers":("peer_",),
            "price_history":("new_price_",)}
    if mode in prefix:
        extra=[k for k in p if k.startswith(prefix[mode]) and (mode!="region" or not k.startswith("region_ext_"))]
        return [k for k in daily if mode!="new" or k!="g1_rank"]+extra
    if mode.startswith("rank_"):
        keys={"rank_raw":("rank_raw","rank_no_orders"),"rank_pct":("rank_percentile","rank_no_orders"),
              "rank_history":RANK_COLS}
        return [k for k in daily if k!="g1_rank"]+list(keys[mode])
    raise ValueError(mode)


def make_matrix(train,target,cols,spec):
    category = "g2_vendor" in cols
    numeric = [k for k in cols if k!="g2_vendor"]
    a=train[numeric].replace([np.inf,-np.inf],np.nan).to_numpy(float)
    b=target[numeric].replace([np.inf,-np.inf],np.nan).to_numpy(float)
    a0,b0=a,b
    if spec.family in ("ridge","hierarchical","residual_ridge","pair"):
        finite=np.isfinite(a)
        n=finite.sum(axis=0)
        mean=np.divide(np.nansum(a,axis=0),n,out=np.zeros(len(n)),where=n>0)
        sd=np.sqrt(np.divide(np.nansum((a-mean)**2,axis=0),n,out=np.ones(len(n)),where=n>0))
        sd[sd<1e-12]=1
        a=np.column_stack((np.nan_to_num((a-mean)/sd),~finite))
        b=np.column_stack((np.nan_to_num((b-mean)/sd),~np.isfinite(b)))
    info=dict(raw_columns=len(cols), vendors=0, pooled=0,unknown_vendors=0)
    transform={"numeric":numeric,"mean":mean if a is not a0 else None,"scale":sd if a is not a0 else None}
    if category:
        u=train.g2_vendor.fillna("__missing__").astype(str).to_frame()
        v=target.g2_vendor.fillna("__missing__").astype(str).to_frame()
        cnt=u.g2_vendor.value_counts()
        info.update(vendors=len(cnt),unknown_vendors=int((~v.g2_vendor.isin(cnt.index)).sum()))
        if spec.encoding in ("native","native_ohe"):
            a=pd.DataFrame(a,columns=numeric).assign(vendor=u.g2_vendor.to_numpy())
            b=pd.DataFrame(b,columns=numeric).assign(vendor=v.g2_vendor.to_numpy())
        elif spec.encoding=="history":
            donor=train[["month","actual_qty"]].assign(vendor=u.g2_vendor.values)
            bymonth=donor.groupby(["vendor","month"]).actual_qty.agg(["sum","count"]).reset_index()
            bymonth[["sum","count"]]=bymonth.groupby("vendor")[["sum","count"]].cumsum()-bymonth[["sum","count"]]
            old=donor.groupby("vendor").actual_qty.agg(["sum","count"])
            mapped=donor.merge(bymonth,on=["vendor","month"],validate="many_to_one")
            future=old.reindex(v.g2_vendor)
            a=np.column_stack((a,(mapped["sum"]/(30+mapped["count"])).fillna(0),np.log1p(mapped["count"])))
            b=np.column_stack((b,(future["sum"]/(30+future["count"])).fillna(0),np.log1p(future["count"].fillna(0))))
            transform["vendor_history"]=old
        else:
            minimum={"freq5":5,"freq15":15,"pct1":.01,"sparse5":5,"none":None}[spec.encoding]
            enc=OneHotEncoder(min_frequency=minimum,handle_unknown="ignore",sparse_output=spec.encoding=="sparse5")
            aa=enc.fit_transform(u)
            bb=enc.transform(v)
            infrequent=getattr(enc,"infrequent_categories_",[None])[0]
            info["pooled"]=len(infrequent) if infrequent is not None else 0
            if sparse.issparse(aa):
                a=sparse.hstack((sparse.csr_matrix(a),aa),format="csr")
                b=sparse.hstack((sparse.csr_matrix(b),bb),format="csr")
            else:
                a=np.column_stack((a,aa))
                b=np.column_stack((b,bb))
            transform["encoder"]=enc
    if sparse.issparse(a):
        info["matrix_bytes"]=a.data.nbytes+a.indices.nbytes+a.indptr.nbytes
        info["density"]=a.nnz/(a.shape[0]*a.shape[1])
    else:
        info["matrix_bytes"]=int(a.memory_usage(deep=True).sum()) if isinstance(a,pd.DataFrame) else a.nbytes
        info["density"]=float(np.count_nonzero(a)/(a.shape[0]*a.shape[1]))
    info["encoded_columns"]=a.shape[1]
    return a,b,transform,info


def relevance(train, label):
    r=train.actual_rank
    if label=="binary":
        return r.le(10).astype(int)
    if label=="top20":
        return (21-r).clip(0,20).fillna(0).astype(int)
    if label=="top30":
        return (31-r).clip(0,30).fillna(0).astype(int)
    if label=="band":
        return np.select([r.le(3),r.le(7),r.le(10),r.le(20)],[4,3,2,1])
    if label=="edge":
        return np.select([r.le(3),r.le(7),r.le(10),r.le(13),r.le(20)],[8,7,6,2,1])
    if label in ("volume","threshold"):
        threshold=train.groupby("month").actual_qty.transform(lambda s: s.nlargest(10).min())
        scale=train.groupby("month").actual_qty.transform("max") if label=="volume" else threshold*2
        ratio=train.actual_qty/scale.clip(lower=1)
        return np.floor(30*ratio.clip(0,1)).astype(int)
    return (11-r).clip(0,10).fillna(0).astype(int)


def tree(kind,seed):
    args=dict(n_estimators=120,max_depth=4,num_leaves=15,learning_rate=.06,
        reg_lambda=6,min_child_samples=25,n_jobs=2,verbosity=-1,random_state=seed)
    return LGBMRanker(**args) if kind=="rank" else LGBMRegressor(**args)


def fit_one(p, target, spec, code, device="cpu"):
    month=target.month.iloc[0]
    old=training(p,month,spec.window or "expanding").sort_values(["month","item_no"])
    assert old.month.max()<month and old.actual_qty.notna().all()
    started=perf_counter()
    if spec.family in ("gru","mixer"):
        from .advanced_forecast_neural import fit_sequence
        pred, model, info=fit_sequence(old,target,spec,device)
        return pred,model,info|dict(first=old.month.min(),last=old.month.max(),rows=len(old),seconds=perf_counter()-started)
    selected=columns(p,spec.inputs)
    a,b,prep,info=make_matrix(old,target,selected,spec)
    y=old.actual_qty.to_numpy()
    family=spec.family
    offset=None
    weight=None
    if spec.weight=="recency":
        distance=pd.Period(month).ordinal-pd.PeriodIndex(old.month,freq="M").asi8
        weight=2.**(-distance/9)
    if family.startswith("residual_"):
        family=family.removeprefix("residual_")
        offset=old[spec.offset].to_numpy()
        scale=np.maximum(np.abs(offset),48)
        if spec.transform=="standardized":
            scale=old.scale_cat.clip(lower=12).to_numpy()
        elif spec.transform=="absolute":
            scale=1.
        y=(y-offset)/scale
    if family in ("ridge","hierarchical"):
        model=Ridge(alpha=spec.alpha).fit(a,y,sample_weight=weight)
        z=model.predict(b)
        if family=="hierarchical":
            fitted=model.predict(a)
            residual=old.assign(residual=y-fitted,fitted=fitted)
            levels=["g2_vendor","item_no"] if spec.weight=="vendor" else ["item_no"]
            for name in levels:
                correction=residual.groupby(name).residual.agg(["sum","count"])
                adjustment=correction["sum"]/(12+correction["count"])
                z+=target[name].map(adjustment).fillna(0).to_numpy()
                residual["residual"]-=residual[name].map(adjustment).fillna(0)
                prep[f"{name}_adjustment"]=adjustment
            slope=residual.assign(x=np.log1p(old.g1_lag1.clip(lower=0).fillna(0)/48))
            x=slope.x-slope.groupby('item_no').x.transform('mean')
            slopes=slope.assign(xy=x*slope.residual,xx=x*x).groupby('item_no')[['xy','xx']].sum()
            slopes=slopes.xy/(20+slopes.xx)
            means=slope.groupby('item_no').x.mean()
            z+=target.item_no.map(slopes).fillna(0).to_numpy()*(np.log1p(target.g1_lag1.clip(lower=0).fillna(0)/48)-target.item_no.map(means).fillna(0))
            prep.update(slopes=slopes,means=means)
    elif family=="cat":
        model=CatBoostRegressor(iterations=160,depth=5,learning_rate=.08,thread_count=2,
            random_seed=spec.seed,verbose=False,allow_writing_files=False,has_time=spec.encoding in ("native","native_ohe"))
        if spec.encoding=="native_ohe":
            model.set_params(one_hot_max_size=max(2,info["vendors"]))
        model.fit(a,y,cat_features=["vendor"] if spec.encoding in ("native","native_ohe") else None)
        z=model.predict(b)
    elif family in ("lgb","rank"):
        model=tree(family,spec.seed)
        if family=="rank":
            gains=list(range(31)) if spec.weight!="exponential" else [2**i-1 for i in range(11)]
            model.set_params(label_gain=gains,lambdarank_truncation_level=15)
            w=None
            if spec.weight=="difficulty":
                w=old.difficulty.clip(.5,3).to_numpy()
            if spec.weight=="boundary":
                w=np.where(old.past_rank.between(6,20),2.,1.)
            model.fit(a,relevance(old,spec.label),group=old.groupby('month',sort=False).size().tolist(),sample_weight=w)
        else:
            model.fit(a,y)
        z=model.booster_.predict(b,num_threads=2)
    elif family=="pair":
        from .advanced_forecast_neural import fit_pairs
        z,model=fit_pairs(old,a,b,spec)
    elif family=="quantile":
        models=[]
        predictions=[]
        for q in (.1,.5,.9):
            model=tree("lgb",spec.seed)
            model.set_params(objective="quantile",alpha=q)
            model.fit(a,y)
            models.append(model)
            predictions.append(model.booster_.predict(b,num_threads=2))
        low,mid,high=np.sort(predictions,axis=0)
        prep.update(low=low,high=high)
        z=mid
        model=models
    else:
        raise ValueError(family)
    if offset is not None:
        o=target[spec.offset].to_numpy()
        scale=np.maximum(np.abs(o),48) if spec.transform=="relative" else 1.
        if spec.transform=="standardized":
            scale=target.scale_cat.clip(lower=12).to_numpy()
        z=o+.7*z*scale
    info.update(first=old.month.min(),last=old.month.max(),rows=len(old),seconds=perf_counter()-started)
    return np.asarray(z),{"estimator":model,"transform":prep,"columns":selected},info


def with_oof(p,code):
    path=CACHE/f"oof_{code}.parquet"
    if path.exists():
        saved=read_parquet(path)
    else:
        parts=[]
        for m,t in p.groupby("month"):
            if m<"2023-01":
                continue
            z,_,_=fit_one(p,t,Spec("donor",inputs="daily"),code)
            parts.append(pd.DataFrame(dict(month=m,item_no=t.item_no,ridge_oof=z)))
        saved=pd.concat(parts,ignore_index=True)
        write_parquet(saved,path)
    p=p.merge(saved,on=["month","item_no"],how="left",validate="one_to_one")
    error=(p.actual_qty-p.ridge_oof).abs()/(24+p.g1_mean6.abs())
    past_error=error.groupby(p.item_no).transform(lambda s:s.shift(1).expanding(min_periods=2).mean())
    p["difficulty"]=(1+past_error).fillna(1.)
    return p


def rank_evaluation(frame,true,previous,z):
    ids=frame.item_no.to_numpy()
    m=score(ids,z,true.index.to_list(),previous.index.to_list(),len(ids))
    ordering=np.lexsort((ids,-z))
    predicted=pd.Series(np.arange(1,len(ids)+1),index=ids[ordering])
    actual=true.actual_rank
    outside=max(len(actual),len(predicted))+1
    scopes={"true10":actual.nsmallest(10).index,"true20":actual.nsmallest(20).index,
      "union20":actual.nsmallest(20).index.union(predicted.nsmallest(20).index),
      "past20":previous.actual_rank.nsmallest(20).index,"past6_15":previous[previous.actual_rank.between(6,15)].index,
      "past8_20":previous[previous.actual_rank.between(8,20)].index}
    difficulty=frame.set_index("item_no").difficulty
    for name,scope in scopes.items():
        if not len(scope):
            continue
        a=actual.reindex(scope,fill_value=outside)
        b=predicted.reindex(scope,fill_value=outside)
        err=(a-b).abs()
        m["rankmae_"+name]=err.mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m["tau_"+name]=kendalltau(a,b,variant="b").statistic
        m["difficulty_"+name]=np.average(err,weights=difficulty.reindex(scope,fill_value=1).clip(.5,3))
        m["front_"+name]=np.average(err,weights=1/np.sqrt(a))
        known=previous.actual_rank.reindex(scope)
        m["edge_"+name]=np.average(err,weights=np.where(known.between(8,13),2.,1.))
    edge=actual[(actual>=10)&(actual<=11)].sort_values()
    m["edge_10_11"]=float(len(edge)==2 and predicted.reindex(edge.index,fill_value=outside).iloc[0]<predicted.reindex(edge.index,fill_value=outside).iloc[-1])
    detail=frame[["item_no","item_name","g1_lag1","g1_mean3","g5_stores","g5_stores3","past_rank","actual_qty","actual_rank"]].copy()
    detail["prediction"]=z
    detail["predicted_rank"]=detail.item_no.map(predicted)
    detail["month"]=frame.month.iloc[0]
    return m,detail


def quantity_metrics(m,d,f):
    e=d.prediction-d.actual_qty
    m.update(mae=e.abs().mean(),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),
        direction=(np.sign(d.prediction-d.g1_lag1)==np.sign(d.actual_qty-d.g1_lag1)).mean(),
        mase=(e.abs()/f.mase_scale.replace(0,np.nan)).mean(),
        rmsse=np.sqrt((e**2/f.rmsse_scale.replace(0,np.nan)).mean()))
    for k in (5,10,20):
        mask=f.past_rank.le(k)
        m[f"top{k}_mae"]=e[mask].abs().mean()
        m[f"top{k}_n"]=mask.sum()
    err=(d.actual_qty-f.season75).abs().sum()
    m["fva_season75"]=1-e.abs().sum()/err if err else np.nan


def truth_for(code):
    r=read_parquet(SOURCE/"truth.parquet")
    r=r[r.code.eq(code)&r.month.lt(ORIGIN)].rename(columns={"rank":"actual_rank","qty":"actual_qty"}).sort_values(["month","actual_rank"])
    return {m:f.set_index("item_no") for m,f in r.groupby("month")}


def run_code(code,device):
    p=with_oof(baseline_panel(read_parquet(CACHE/f"panel_{code}.parquet")),code)
    truth=truth_for(code)
    monthly=[]
    forecasts=[]
    for m,t in p[p.month.isin(MONTHS)].groupby("month"):
        path=CACHE/f"fold_{code}_{m}.parquet"
        status=CACHE/f"metrics_{code}_{m}.csv"
        if path.exists() and status.exists():
            forecasts.append(read_parquet(path))
            monthly.append(pd.read_csv(status,dtype={"code":str}))
            continue
        metrics,detail=[],[]
        previous=truth[str(pd.Period(m)-1)]
        valid=truth[m]
        for spec in [*map(lambda b:Spec(b,"baseline"),BASE),*specs(code)]:
            kwargs={}
            kind="point"
            model=None
            try:
                if spec.family=="baseline":
                    z=t[spec.name].to_numpy()
                else:
                    z,model,kwargs=fit_one(p,t,spec,code,device)
                if spec.family in ("pair","rank"):
                    kind="rank"
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite forecast")
                metrics_row,pred=rank_evaluation(t,valid,previous,z)
                if kind=="point":
                    quantity_metrics(metrics_row,pred,t)
                if spec.family=="quantile":
                    pred["lo"] = model["transform"]["low"]
                    pred["hi"] = model["transform"]["high"]
                if spec.family in ("mixer","gru"):
                    pd.DataFrame(model["curve"]).assign(code=code,month=m,model=spec.name).to_csv(
                        CACHE/f"curve_{code}_{m}_{spec.name}.csv",index=False)
                detail.append(pred.assign(model=spec.name,code=code,kind=kind))
                metrics.append(dict(code=code,month=m,model=spec.name,config_hash=spec.key,kind=kind,status="ok",**metrics_row,**kwargs))
            except (ValueError,RuntimeError,ImportError) as e:
                metrics.append(dict(code=code,month=m,model=spec.name,config_hash=spec.key,status="failed",error=str(e)))
        result=pd.DataFrame(metrics)
        write_parquet(pd.concat(detail,ignore_index=True),path)
        result.to_csv(status,index=False)
        print(code,m,len(t),result.status.value_counts().to_dict(),flush=True)
        monthly.append(result)
    pd.concat(monthly,ignore_index=True).to_csv(OUT/f"monthly_{code}.csv",index=False)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("codes",nargs="*",default=CODES)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    with threadpool_limits(2):
        for code in args.codes:
            run_code(code,args.device)
