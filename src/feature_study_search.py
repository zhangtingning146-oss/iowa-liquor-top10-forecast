"""Checkpointed rolling search; configurations screened and selected in 2025 only."""
import argparse
import hashlib
import itertools
import json
import os
import sqlite3
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge,Lasso,ElasticNet,LinearRegression,LogisticRegression
from threadpoolctl import threadpool_limits

from .cross_category_models import matrix,training
from .cross_category_screen import score
from .feature_study_data import OUT,CACHE,CODES,PRIMARY,MONTHS,RANKS,load,read_parquet
from .system_study_models import model_for

ALPHAS=(.001,.01,.1,.3,1,3,10,20,30,50,100,300,1000,3000,10000,30000)
L1=(.0001,.001,.01,.03,.1,.2,.3,.5,1,3,10,30,100)
RATIOS=(.05,.1,.25,.5,.75,.9,.95)
PILOT=("2025-02","2025-07","2025-11")
VALID=MONTHS[:12]
TREES=("lgb_reg","lgb_rank","cat_reg")
MAIN=("ridge","lgb_reg","lgb_rank")
LAGS=("g1_lag1","g1_lag2","g1_lag3","g1_lag6","g1_lag12")


def cfg(family,setname="original",stage="base",params=None,window=24,drop=(),columns=None,normalized=False,
        seed=42,label="linear",pool="all"):
    return dict(family=family,set=setname,params=params or {},window=window,drop=list(drop),columns=columns,
         normalized=normalized,seed=seed,label=label,pool=pool,stage=stage)


def identity(spec):
    key={k:v for k,v in spec.items() if k!="stage"}
    return hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()[:18]


def conditional_grid(family,budget):
    rng=np.random.default_rng(42)
    if family.startswith("lgb"):
        grid=dict(n_estimators=[20,40,60,100,150,200,300,500],max_depth=[2,3,4,5,6,8,10],
           learning_rate=[.01,.02,.03,.05,.07,.1,.2],num_leaves=[3,7,15,31,63],
           min_child_samples=[5,10,20,35,50,100,200],reg_lambda=[0,.01,.1,1,3,6,10,30,100],
           reg_alpha=[0,.01,.1,1,3,10],colsample_bytree=[.5,.7,.85,1.],
           subsample=[.5,.7,.85,1.],min_split_gain=[0,.01,.1,1.])
    else:
        grid=dict(iterations=[30,60,100,200,400,800],depth=[3,4,5,6,7,8],
           learning_rate=[.01,.03,.05,.07,.1,.2],l2_leaf_reg=[.1,1,3,5,10,30],
           random_strength=[0,.25,1,3],bagging_temperature=[0,.5,1,2])
    vals=[]
    for _ in range(budget):
        p={k:rng.choice(v).item() for k,v in grid.items()}
        # Avoid the most expensive extreme combinations when sampling the space.
        if family.startswith("lgb"):
            p["num_leaves"]=min(p["num_leaves"],2**p["max_depth"])
            p["subsample_freq"]=int(p["subsample"]<1)
        else:
            p["bootstrap_type"]="Bayesian"
        vals.append(p)
    unique={json.dumps(p,sort_keys=True):p for p in vals}
    return list(unique.values())


def one_at_a_time(family):
    if family.startswith("lgb"):
        grid=dict(n_estimators=(20,40,100,150,200,300,500),max_depth=(2,3,4,6,8,10),
          learning_rate=(.01,.02,.03,.05,.1,.2),num_leaves=(3,7,31),min_child_samples=(5,10,20,50,100,200),
          reg_lambda=(0,.01,.1,1,6,10,30,100),reg_alpha=(.01,.1,1,3,10),colsample_bytree=(.5,.7,.85),
          subsample=(.5,.7,.85),min_split_gain=(.01,.1,1))
    else:
        grid=dict(iterations=(30,100,200,400,800),depth=(3,4,6,7,8),learning_rate=(.01,.03,.05,.1,.2),
          l2_leaf_reg=(.1,1,5,10,30),random_strength=(0,.25,3),bagging_temperature=(0,.5,2))
    for k,values in grid.items():
        for x in values:
            p={k:x}
            if k=="max_depth":
                p["num_leaves"]=min(15,2**x)
            if k=="subsample":
                p["subsample_freq"]=1
            if k=="bagging_temperature":
                p["bootstrap_type"]="Bayesian"
            yield p


def ordered_labels(actual,kind):
    if kind=="binary":
        return actual.le(10).to_numpy(dtype=int)
    if kind=="top20":
        return (21-actual).clip(0,20).fillna(0).to_numpy(dtype=int)
    if kind=="banded":
        return np.select([actual.le(3),actual.le(7),actual.le(10),actual.le(20)],[4,3,2,1])
    if kind=="rank50":
        return (51-actual).clip(0,50).fillna(0).to_numpy(dtype=int)
    return (11-actual).clip(0,10).fillna(0).to_numpy(dtype=int)


def make_model(spec):
    f=spec["family"]; p=spec["params"].copy(); seed=spec["seed"]
    if f=="ridge":
        if "alpha_rate" in p:
            raise ValueError("Rate parameter must be bound to training size")
        return Ridge(alpha=p.get("alpha",30))
    if f=="ols":
        return LinearRegression()
    if f=="lasso":
        return Lasso(max_iter=1200,tol=.001,precompute=True,**p)
    if f=="elastic":
        return ElasticNet(max_iter=1200,tol=.001,precompute=True,**p)
    m=model_for("cat_reg" if f=="cat_native" else f)
    if f.startswith("cat_"):
        m.set_params(random_seed=seed,thread_count=1,verbose=False,**p)
        if f=="cat_native":
            m.set_params(has_time=True,boosting_type="Ordered")
    else:
        m.set_params(random_state=seed,n_jobs=1,**p)
    return m


def pool_ids(t,pool):
    if pool=="all":
        return set(t.item_no)
    ids=set(t.nlargest(30 if pool in ("top30","dynamic") else 50,"ewm").item_no)
    if pool=="dynamic":
        ids.update(t[t.d_positive28.ge(48)&t.s_growth14.ge(4)].nlargest(8,"s_growth14").item_no)
        ids.update(t[t.d_growth28.ge(24)].nlargest(8,"d_growth28").item_no)
    return ids


def masks(t,truth,previous):
    r={sku:i for i,sku in enumerate(previous,1)}
    old=t.item_no.map(r)
    labels={"all":np.ones(len(t),bool),"last5":old.le(5),"last10":old.le(10),"last20":old.le(20),
       "last8_15":old.between(8,15),"last11_30":old.between(11,30),"entrants":t.item_no.isin(set(truth[:10])-set(previous[:10]))}
    return {k:np.asarray(v) for k,v in labels.items()}


def errors(t,value,truth,previous):
    out={}
    actual=t.actual_qty.to_numpy()
    err=value-actual
    for key,ix in masks(t,truth,previous).items():
        if not ix.any():
            continue
        d=err[ix]; s=t.mase_scale.to_numpy()[ix]; rms=t.rmsse_scale.to_numpy()[ix]
        ewm=t["ewm"].to_numpy()[ix]; year=t["year"].to_numpy()[ix]; last=t["last"].to_numpy()[ix]
        out[key]=dict(n=int(ix.sum()),mae=float(np.abs(d).mean()),rmse=float(np.sqrt((d**2).mean())),
           mase=float(np.mean(np.abs(d[s>0])/s[s>0])) if (s>0).any() else None,
           rmsse=float(np.sqrt(np.mean(d[rms>0]**2/rms[rms>0]))) if (rms>0).any() else None,
           scale_zero=int(np.sum(s<=0)),bias=float(d.mean()),
           ewm_mae=float(np.abs(ewm-actual[ix]).mean()),year_mae=float(np.abs(year-actual[ix]).mean()),
           direction=float(np.mean(np.sign(value[ix]-last)==np.sign(actual[ix]-last))))
    return out


def log_record(**row):
    return json.dumps(row,allow_nan=True,default=lambda v:v.item() if isinstance(v,np.generic) else str(v))


class Study:
    def __init__(self,code):
        OUT.mkdir(exist_ok=True,parents=True);CACHE.mkdir(exist_ok=True,parents=True)
        self.code=code
        self.p,self.sets=load(code)
        self.groups={m:f for m,f in self.p.groupby("month")}
        self.names={}
        truth=read_parquet(RANKS)
        self.y={m:g.sort_values("rank").item_no.tolist() for m,g in truth[truth.code.eq(code)].groupby("month")}
        suffix=os.environ.get("FEATURE_STUDY_SHARD","")
        checkpoint=CACHE/f"trials_{code}{suffix}.sqlite"
        self.alternates=[p for p in CACHE.glob(f"trials_{code}*.sqlite") if p!=checkpoint]
        self.db=sqlite3.connect(checkpoint,timeout=60,isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS trials (hash TEXT, month TEXT, spec TEXT, result TEXT, pred BLOB, PRIMARY KEY(hash,month))")
        self.db.execute("CREATE TABLE IF NOT EXISTS stages (hash TEXT, stage TEXT, PRIMARY KEY(hash,stage))")
        self.memo={}
        self.hits=0
        self.started=perf_counter()

    def data(self,m,spec):
        cols=spec["columns"] or [k for k in self.sets[spec["set"]] if k not in spec["drop"]]
        f=spec["family"]
        linear=f in ("ols","ridge","lasso","elastic")
        key=(m,tuple(cols),linear,f=="cat_native",spec["window"],spec["pool"])
        if key not in self.memo:
            ta=self.groups[m]
            tr=training(self.p,m,spec["window"])
            if spec["pool"]!="all":
                picks=[g[g.item_no.isin(pool_ids(g,spec["pool"]))] for _,g in tr.groupby("month")]
                tr=pd.concat(picks)
            if f=="cat_native":
                x,z=tr[cols].copy(),ta[cols].copy()
                for k in (k for k in cols if k.endswith("vendor")):
                    x[k]=x[k].fillna("__missing__").astype(str)
                    z[k]=z[k].fillna("__missing__").astype(str)
            elif "cross__g2_vendor" in cols:
                trm=tr[cols].rename(columns={"cross__g2_vendor":"g2_vendor"})
                tam=ta[cols].rename(columns={"cross__g2_vendor":"g2_vendor"})
                x,z=matrix(trm,tam,list(trm),"ridge" if linear else f)
            else:
                x,z=matrix(tr,ta,cols,"ridge" if linear else f)
            if len(self.memo)>=10:
                self.memo.pop(next(iter(self.memo)))
            self.memo[key]=(ta,tr,x,z,cols)
        return self.memo[key]

    def evaluate(self,m,spec):
        key=identity(spec)
        self.db.execute("INSERT OR IGNORE INTO stages VALUES (?,?)",(key,spec["stage"]))
        cached=self.db.execute("SELECT result FROM trials WHERE hash=? AND month=?",(key,m)).fetchone()
        if cached:
            self.hits+=1
            return json.loads(cached[0])
        for path in self.alternates:
            try:
                with sqlite3.connect(path,timeout=2) as other:
                    found=other.execute("SELECT spec,result,pred FROM trials WHERE hash=? AND month=?",(key,m)).fetchone()
            except sqlite3.OperationalError:
                continue
            if found is not None:
                self.hits+=1
                self.db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?)",(key,m,*found))
                return json.loads(found[1])
        pred=None;t0=perf_counter()
        info=dict(code=self.code,hash=key,month=m,family=spec["family"])
        try:
            ta,tr,x,z,cols=self.data(m,spec)
            f=spec["family"]
            rank=f in ("lgb_rank","xgb_rank")
            assert tr.month.max()<m and m<="2026-10"
            effective=spec
            if "alpha_rate" in spec["params"]:
                effective={**spec,"params":{"alpha":spec["params"]["alpha_rate"]*len(tr)}}
            model=make_model(effective)
            y=tr.actual_qty.to_numpy()
            args={}
            if rank:
                y=ordered_labels(tr.actual_rank,spec["label"])
                args["group"]=tr.groupby("month",sort=False).size().tolist()
                assert sum(args["group"])==len(y) and tr.month.is_monotonic_increasing
                if f=="lgb_rank":
                    gains=list(range(max(10,int(y.max()))+1))
                    if spec["label"]=="exponential":
                        gains=[2**i-1 for i in gains]
                    model.set_params(label_gain=gains)
            elif f=="cat_native":
                args["cat_features"]=[k for k in cols if k.endswith("vendor")]
            elif spec["normalized"]:
                assert (tr.scale_cat>0).all() and (ta.scale_cat>0).all()
                y=y/tr.scale_cat.to_numpy()
            with warnings.catch_warnings(record=True) as wr:
                warnings.simplefilter("always",ConvergenceWarning)
                t=perf_counter()
                model.fit(x,y,**args)
                duration=perf_counter()-t
            t=perf_counter()
            v=model.booster_.predict(z,num_threads=1) if f.startswith("lgb") else model.predict(z)
            inference=perf_counter()-t
            if spec["normalized"]:
                v=v*ta.scale_cat.to_numpy()
            if spec["pool"]!="all":
                ix=np.flatnonzero(ta.item_no.isin(pool_ids(ta,spec["pool"])))
                order=np.lexsort((ta.item_no.to_numpy(),-ta["ewm"].to_numpy()))
                base=np.empty(len(ta));base[order]=-np.arange(1,len(ta)+1)
                base[ix[np.lexsort((ta.item_no.to_numpy()[ix],-v[ix]))]]=np.sort(base[ix])[::-1]
                v=base
            assert np.isfinite(v).all()
            truth=self.y[m]; previous=self.y[str(pd.Period(m)-1)]
            metrics=score(ta.item_no.to_numpy(),v,truth,previous,len(ta))
            old={sku:i for i,sku in enumerate(previous,1)}
            actual={sku:i for i,sku in enumerate(truth,1)}
            order=np.lexsort((ta.item_no.to_numpy(),-v))
            fitted={sku:i for i,sku in enumerate(ta.item_no.to_numpy()[order],1)}
            common=[sku for sku in old if old[sku]<=30 and sku in actual]
            observed=np.array([actual[i]-old[i] for i in common])
            estimate=np.array([fitted.get(i,len(ta)+1)-old[i] for i in common])
            major=np.abs(observed)>=5
            metrics.update(major_rank_changes=int(major.sum()),major_rank_hits=int((major&(abs(estimate)>=5)&(np.sign(estimate)==np.sign(observed))).sum()))
            coef=getattr(model,"coef_",None)
            trees=getattr(model,"n_estimators_",getattr(model,"tree_count_",getattr(model,"n_estimators",None)))
            leaves=None; model_bytes=None
            if f.startswith("lgb"):
                leaves=sum(x["num_leaves"] for x in model.booster_.dump_model()["tree_info"])
                model_bytes=len(model.booster_.model_to_string().encode())
            elif f.startswith("cat_"):
                leaves=int(model.get_tree_leaf_counts().sum())
            elif coef is not None:
                model_bytes=int(np.asarray(coef).nbytes)
            n_support=int(np.count_nonzero(coef)) if coef is not None else None
            feature_support=None
            if f in ("lasso","elastic"):
                num=[k for k in cols if not k.endswith("vendor")]
                feature_support={c:bool(coef[j] or coef[j+len(num)]) for j,c in enumerate(num)}
                if len(num)<len(cols):
                    feature_support[next(c for c in cols if c.endswith("vendor"))]=bool(np.any(coef[2*len(num):]))
            info.update(status="ok",**metrics,
                train_first=tr.month.min(),train_last=tr.month.max(),train_months=tr.month.nunique(),train_rows=len(tr),
                raw_features=len(cols),input_cols=x.shape[1],nonzero=n_support,trees=trees,leaves=leaves,model_size_proxy=model_bytes,
                train_seconds=duration,inference_seconds=inference,elapsed=perf_counter()-t0,
                converged=not any(issubclass(w.category,ConvergenceWarning) for w in wr),
                feature_support=feature_support,
                errors=errors(ta,v,truth,previous) if not rank else {},
                shortlist_n=len(pool_ids(ta,spec["pool"])),shortlist_hits=len(pool_ids(ta,spec["pool"])&set(truth[:10])))
            pred=np.asarray(v,dtype="<f8").tobytes()
        except Exception as exc:
            info.update(status="failed",detail=f"{type(exc).__name__}: {exc}",elapsed=perf_counter()-t0)
        self.db.execute("INSERT OR IGNORE INTO trials VALUES (?,?,?,?,?)",(key,m,log_record(**spec),log_record(**info),pred))
        self.db.commit()
        return info

    def run_set(self,specs,months):
        out={}
        for m in months:
            for s in specs:
                out.setdefault(identity(s),[]).append(self.evaluate(m,s))
            self.memo.clear()
        return out

    def best(self,specs,months,n=1):
        result=self.run_set(specs,months)
        values=[]
        for s in specs:
            g=result[identity(s)]
            if all(x["status"]=="ok" and x["converged"] for x in g):
                values.append((np.mean([x["ndcg"] for x in g]),np.mean([x["precision"] for x in g]),identity(s),s))
        return [v[-1] for v in sorted(values,key=lambda x:(-x[0],-x[1],x[2]))[:n]]

    def save(self,name,rows):
        path=CACHE/f"{self.code}_{name}.csv"
        if name.startswith("wall_") and path.exists() and pd.read_csv(path).wall.max()>max(r["wall"] for r in rows):
            return
        pd.DataFrame(rows).to_csv(path,index=False)

    def stages(self,mode):
        print(self.code,mode,flush=True)
        original=[cfg(f,stage="original") for f in (*MAIN,"cat_reg")]
        self.run_set(original,MONTHS)
        if mode=="linear":
            linear=[cfg("ridge",s,"ridge_alpha",{"alpha":a}) for s,a in itertools.product(("original","core18","daily","extended"),ALPHAS)]
            linear +=[cfg("ols",setname=s,stage="ridge_alpha") for s in ("original","core18","daily","extended")]
            linear +=[cfg("ridge",s,"ridge_window",{"alpha":a},w) for s,a,w in itertools.product(("original","core18"),(3,30,300),(12,18,24,30,36,48,"expanding"))]
            linear +=[cfg("ridge",stage="ridge_scaled",params={"alpha":a},normalized=True) for a in ALPHAS]
            linear +=[cfg("ridge",stage="ridge_rate",params={"alpha_rate":a}) for a in (.0001,.001,.003,.01,.03,.1)]
            linear +=[cfg("lasso",stage="lasso_alpha",params={"alpha":a}) for a in L1]
            linear +=[cfg("elastic",stage="elastic_alpha",params={"alpha":a,"l1_ratio":r}) for a,r in itertools.product(L1,RATIOS)]
            winners=[]
            for key in sorted(set((s["stage"],s["set"]) for s in linear)):
                subset=[s for s in linear if (s["stage"],s["set"])==key]
                p=self.best(subset,VALID,2)
                self.run_set(p,MONTHS[12:])
                winners.extend(p)
            self.save("linear_winners",winners)
        elif mode=="trees":
            picked=[]
            families=(*TREES,"xgb_reg","xgb_rank","rf","extra")
            for f in families:
                print(self.code,f,flush=True)
                core="daily" if f=="cat_reg" else "original"
                if f in TREES:
                    budget=100 if self.code in PRIMARY and (f!="cat_reg" or self.code=="1031100") else 30
                    one=[cfg(f,core,"tree_single",p) for p in one_at_a_time(f)]
                    multi=[cfg(f,core,"tree_random",p) for p in conditional_grid(f,budget)]
                    finalists=4 if self.code=="whiskey_all" and f=="cat_reg" else 10
                    opt=[cfg(f,core,"original")]+self.best(one+multi,PILOT,finalists)
                    full=self.best(opt,VALID,2)
                    picked.extend(full)
                    self.run_set(full,MONTHS[12:])
                    if f in MAIN or (f=="cat_reg" and self.code=="1031100"):
                        compact=[cfg(f,"core18","joint_compact",s["params"]) for s in opt]+[cfg(f,"core18","compact_original")]
                        c=self.best(compact,VALID,2)
                        picked.extend(c)
                        self.run_set(c,MONTHS[12:])
                        self.run_set([cfg(f,"core18","compact_original")],MONTHS)
                    if f=="lgb_rank":
                        rank=[cfg(f,core,"rank_parameter",{"lambdarank_truncation_level":a},label=b) for a,b in
                            list(itertools.product((10,11,13,15,20,30,50),("linear",)))+
                            [(13,k) for k in ("binary","top20","rank50","banded","exponential")]]
                        rank +=[cfg(f,core,"rank_pool",pool=p) for p in ("top30","top50","dynamic")]
                        q=self.best(rank,VALID,2)
                        self.run_set(q,MONTHS[12:])
                        picked.extend(q)
                else:
                    options=[]
                    if f=="xgb_reg":
                        options=[{"n_estimators":n,"max_depth":d,"learning_rate":lr,"min_child_weight":k,"gamma":gg,
                            "reg_alpha":a,"reg_lambda":b,"subsample":s,"colsample_bytree":c}
                            for n,d,lr,k,gg,a,b,s,c in [(40,3,.1,5,0,0,1,1,1),(100,4,.03,20,.1,.1,3,.7,.85),
                            (150,5,.05,35,1,1,10,.85,.7),(60,6,.1,10,0,0,3,.7,.7),(200,3,.03,50,.1,3,30,1,.85)]]
                    elif f=="xgb_rank":
                        options=[dict(lambdarank_num_pair_per_sample=n,lambdarank_pair_method=s) for n,s in itertools.product((5,10,13,20,30),("topk","mean"))]
                    else:
                        options=[dict(n_estimators=n,max_depth=d,min_samples_leaf=l,min_samples_split=s,max_features=g) for n,d,l,s,g in
                             [(50,3,5,10,.5),(100,5,10,20,.8),(200,8,20,40,1.),(500,12,50,100,.3),(100,None,100,200,.8)]]
                    if self.code=="whiskey_all" and f in ("rf","extra"):
                        self.run_set([cfg(f,core,"other_tree",options[0]),cfg(f,core,"original")],PILOT)
                        continue
                    opt=[cfg(f,core,"other_tree",p) for p in options]+[cfg(f,core,"original")]
                    best=self.best(opt,PILOT,2)
                    best=self.best(best,VALID)
                    picked.extend(best)
                    self.run_set(best,MONTHS[12:])
            self.save("tree_winners",picked)
        print(self.code,mode,"seconds",round(perf_counter()-self.started,1),"cache",self.hits,flush=True)
        self.save(f"wall_{mode}",[dict(code=self.code,stage=mode,wall=perf_counter()-self.started,cache_hits=self.hits)])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["linear","trees","ablation"])
    p.add_argument("codes",nargs="*",default=CODES)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for code in a.codes:
            if a.mode=="ablation":
                from .feature_study_special import ablate
                ablate(Study(code))
            else:
                Study(code).stages(a.mode)


if __name__=="__main__":
    main()
