"""Small additional arms with replayable November logic."""
import numpy as np
import pandas as pd

from .advanced_forecast_models import BASE,CACHE,CODES,MONTHS,OUT,Spec,specs,baseline_panel,fit_one,quantity_metrics,rank_evaluation,read_parquet,truth_for,with_oof,write_parquet


def prior_baselines():
    return [*(f"season_mean3_{i}" for i in range(11)),
            *(f"ewm_h{h}" for h in (1.5,3.5,5,9))]


def additional():
    named=[*(f"ewm_h{h}" for h in (.5,1,2,4,8,12)),
           *(f"season_{i}" for i in range(0,11)),
           "season_ar","mean12","croston","ridge_oof_season_blend"]
    return [*named]


def values(target,name):
    if name.startswith("ewm_h"):
        h=float(name.removeprefix("ewm_h"))
        seq=target[[f"seq{k}" for k in range(12,0,-1)]].to_numpy()
        return pd.DataFrame(np.nan_to_num(seq).T).ewm(halflife=h,adjust=False).mean().iloc[-1].to_numpy()
    if name.startswith("season_mean3_"):
        w=int(name.removeprefix("season_mean3_"))/10
        return w*target.year.to_numpy()+(1-w)*target.mean3.to_numpy()
    if name.startswith("season_") and name!="season_ar":
        w=int(name.removeprefix("season_"))/10
        return w*target.year.to_numpy()+(1-w)*target.ewm6.to_numpy()
    if name=="mean12":
        return target.g1_mean12.to_numpy()
    if name=="croston":
        return target.sba.to_numpy()/.9
    if name=="ridge_oof_season_blend":
        return .5*target.ridge_oof.to_numpy()+.5*target.season75.to_numpy()
    if name=="season_ar":
        q=target[[f"seq{k}" for k in range(24,0,-1)]].to_numpy()
        yr=q[:,12:]-q[:,:12]
        x,y=yr[:,:-1],yr[:,1:]
        n=(np.isfinite(x)&np.isfinite(y)).sum(axis=1)
        b=np.nansum(x*y,axis=1)/(np.nansum(x*x,axis=1)+500)
        z=q[:,12]+b.clip(-.8,.8)*yr[:,-1]
        return np.where((n>=6)&np.isfinite(z),z,target.season75)
    return target[name].to_numpy()


def extra_specs(code):
    alpha=next(s.alpha for s in specs(code) if s.name=="ridge_core")
    return [Spec("cat_native_ohe","cat","daily",encoding="native_ohe"),Spec("ridge_region_all",inputs="region_all",alpha=alpha)]


def run(prior_only=False):
    methods=prior_baselines() if prior_only else additional()
    output_tag="prior_baselines" if prior_only else "extra"
    for code in CODES:
        p=with_oof(baseline_panel(read_parquet(CACHE/f"panel_{code}.parquet")),code)
        truth=truth_for(code)
        rows=[]
        for month,t in p[p.month.isin(MONTHS)].groupby("month"):
            optional={} if prior_only else {s.name:s for s in extra_specs(code)}
            extra=[]
            for name in [*methods,*optional]:
                spec=optional.get(name,Spec(name,"baseline"))
                info={}
                z=None
                if spec.family=="baseline":
                    z=values(t,name)
                else:
                    z,_,info=fit_one(p,t,spec,code)
                m,d=rank_evaluation(t,truth[month],truth[str(pd.Period(month)-1)],z)
                quantity_metrics(m,d,t)
                rows.append(dict(code=code,month=month,model=name,config_hash=spec.key,kind="point",status="ok",**m,**info))
                extra.append(d.assign(model=name,code=code,kind="point"))
            write_parquet(pd.concat(extra,ignore_index=True),CACHE/f"{output_tag}_{code}_{month}.parquet")
        pd.DataFrame(rows).to_csv(OUT/f"monthly_{output_tag}_{code}.csv",index=False)
        print(code,"additional comparisons complete",flush=True)


if __name__=="__main__":
    from threadpoolctl import threadpool_limits
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--prior-baselines",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(2):
        run(args.prior_baselines)
