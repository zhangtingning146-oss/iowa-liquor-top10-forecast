"""Correlation, fixed-effect demeaning and numerical identifiability diagnostics."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cross_category_models import matrix
from .feature_study_data import OUT,CACHE,CODES,load


def residualize(x,keys):
    z=x.copy()
    for _ in range(100 if len(keys)>1 else 1):
        old=z.to_numpy(copy=True)
        for k in keys:
            z-=z.groupby(k).transform("mean")
        delta=np.nanmax(np.abs(old-z.to_numpy()))
        if delta<1e-9:
            break
    return z


def spectrum(x,names):
    n=x.shape[0]
    sd=x.std(axis=0)
    active=sd>1e-12
    z=(x[:,active]-x[:,active].mean(axis=0))/sd[active]/np.sqrt(n)
    _,d,vt=np.linalg.svd(z,full_matrices=False)
    tol=max(z.shape)*np.finfo(float).eps*d[0]
    good=d>tol
    null=(vt[~good]**2).sum(axis=0)
    vif=(vt[good]**2).T@(1/d[good]**2)
    vif[null>1e-9]=np.inf
    vi=dict(zip(np.array(names)[active],vif,strict=True))
    deps=[]
    for i in np.flatnonzero(d<=max(tol,1e-6*d[0])):
        v=vt[i]; j=np.argsort(-np.abs(v))[:10]
        deps.append(dict(singular=d[i],exact=not good[i],components=";".join(f"{np.array(names)[active][k]}:{v[k]:.6g}" for k in j)))
    duplicates=[]
    for i in range(len(names)):
        for j in range(i):
            if active[i] and active[j] and np.array_equal(x[:,i],x[:,j]):
                duplicates.append((names[j],names[i]))
    return sd,vi,d,tol,deps,duplicates


def run():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    audit=[]; vars_=[]; specs=[]; deps=[]; duplicates=[]; high=[]
    for code in CODES:
        print("audit",code,flush=True)
        f,sets=load(code)
        # Diagnosis is train-only so it is also lawful evidence for feature design.
        train=f[f.month.lt("2025-01")]
        streams={}
        for name in ("original","daily","store","extended"):
            cols=sets[name]
            num=[k for k in cols if not k.endswith("vendor")]
            values=train[num].astype(float).replace([np.inf,-np.inf],np.nan)
            data=train[cols].rename(columns={"cross__g2_vendor":"g2_vendor"})
            a,_=matrix(data,data.iloc[:1],list(data),"ridge")
            columns=num+[k+":missing" for k in num]+[f"onehot:{i}" for i in range(a.shape[1]-2*len(num))]
            for scope,x,cn in (("numeric_design",a[:,:len(num)],num),("encoded_design",a,columns)):
                sd,vi,d,tol,ld,dups=spectrum(x,cn)
                specs.extend(dict(code=code,set=name,scope=scope,index=i+1,singular=v,tolerance=tol,rank=int((d>tol).sum()),
                     raw_features=len(cols),model_columns=a.shape[1],nonconstant=int((sd>1e-12).sum()),
                     condition_active=d[0]/d[-1] if (d>tol).all() else np.inf) for i,v in enumerate(d))
                audit.extend(dict(code=code,set=name,scope=scope,feature=k,vif=vi.get(k,np.nan)) for k in cn)
                deps.extend(dict(code=code,set=name,scope=scope,**v) for v in ld)
                duplicates.extend(dict(code=code,set=name,scope=scope,first=u,second=v) for u,v in dups)
            for k in cols:
                a0=train[k]
                sd=a0.std() if k in num else np.nan
                mean=a0.abs().mean() if k in num else np.nan
                vars_.append(dict(code=code,set=name,feature=k,rows=len(train),missing=a0.isna().sum(),zeros=a0.eq(0).sum(),
                     unique=a0.nunique(),sd=sd,near_zero=bool(np.isfinite(sd) and sd<=1e-8*max(1,mean))))
            scope_frames={"pooled":values,"sku":residualize(values,[train.item_no]),
                         "month":residualize(values,[train.month]),"twoway":residualize(values,[train.item_no,train.month])}
            for scope,z in scope_frames.items():
                for method in ("pearson","spearman"):
                    resolved=z.copy()
                    resolved.loc[:,z.std()<=1e-10*values.std().clip(lower=1)]=np.nan
                    table=resolved.corr(method)
                    if name in ("original","extended"):
                        part=table.rename_axis("left").reset_index()
                        part.insert(0,"method",method);part.insert(0,"set",name);part.insert(0,"code",code)
                        streams.setdefault(scope,[]).append(part)
                    vals=table.to_numpy()
                    for i,j in zip(*np.where(np.triu(np.abs(vals)>=.8,k=1)),strict=True):
                        v=vals[i,j]
                        high.append(dict(code=code,set=name,scope=scope,method=method,first=num[i],second=num[j],
                            correlation=v,level=".99" if abs(v)>=.99 else ".95" if abs(v)>=.95 else ".90" if abs(v)>=.9 else ".80"))
        for scope,rows in streams.items():
            # Per-category matrices retain distinguishable feature names for the exact legacy recipe.
            pd.concat(rows,ignore_index=True).to_csv(CACHE/f"correlation_{code}_{scope}.csv",index=False)
    for name,rows in (("feature_vif",audit),("feature_variance_audit",vars_),("feature_singular_values",specs),
                      ("feature_linear_dependency",deps),("feature_exact_duplicates",duplicates),("feature_redundancy_groups",high)):
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    for scope in ("pooled","sku","month","twoway"):
        parts=[pd.read_csv(CACHE/f"correlation_{code}_{scope}.csv",dtype={"code":str}) for code in CODES]
        data=pd.concat(parts,ignore_index=True)
        data[data.set.eq("original")].to_csv(OUT/f"feature_correlation_{scope}.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
