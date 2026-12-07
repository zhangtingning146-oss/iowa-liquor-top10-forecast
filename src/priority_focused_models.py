"""Matched training objectives fitted only to completed rolling label months."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import stage3
from .adaptive_probability import read_parquet,write_parquet
from .business_models import LEAN
from .deepening_models import gains,representation
from .priority_focused_data import ADAPT,BUS,CACHE,END,OUT,START,candidate_evaluation,load,prior,split
from .ranking_refinement import STATES
from .system_study_models import choose_columns,model_for

FIELDS=("ridge_flow","ridge_lean","lgb_reg_daily","lambda")
PRIOR=("prior10","prior20","prior_boundary","prior_continuous","prior_signals")
LABEL=("actual10","actual20","actual_entrant","actual_boundary")
SCALE=("scale_absolute","scale_squared","size","priority_scaled")
SELECTED_POOLS=("last20","last30","last50","dynamic")

WEIGHTS={
    "uniform":"Uniform weight, one for every training row",
    "prior10":"Past full-category rank 1–10",
    "prior20":"Past full-category rank 1–20",
    "prior_boundary":"Ranks 6–20 get full emphasis, 1–5 half",
    "prior_continuous":"Declining quadratic weight around prior rank 10, over ranks 1–30",
    "prior_signals":"Mean of prior boundary emphasis, expanding stores and positive 4-week growth flags",
    "actual10":"Completed training labels only: actual Top 10",
    "actual20":"Completed training labels only: actual Top 20",
    "actual_entrant":"Completed training labels only: actual Top 10 outside prior Top 10",
    "actual_boundary":"Completed training labels only: actual rank 8–15",
    "scale_absolute":"Weighted squared loss using inverse historical mean absolute changes",
    "scale_squared":"Weighted squared loss using inverse historical mean squared changes",
    "size":"Weighted squared loss using inverse historical mean absolute level",
    "priority_scaled":"Product of 6–20 emphasis and inverse historical mean squared changes",
}


def emphasis(train, origin, rule, multiple):
    if train.empty or train.month.max()>=origin:
        raise ValueError("Weighting is restricted to completed training labels")
    r=train.past_rank
    boundary=r.between(6,20).astype(float)+.5*r.le(5)
    flags={
        "uniform":np.zeros(len(r)),
        "prior10":r.le(10),"prior20":r.le(20),"prior_boundary":boundary,
        "prior_continuous":np.square(np.maximum(0,1-r.sub(10).abs().fillna(100)/20)),
        "prior_signals":(boundary+train.s_growth14.ge(4)+train.d_growth28.ge(24))/3,
    }
    if rule in LABEL:
        r=train.actual_rank
        flags[rule]={"actual10":r.le(10),"actual20":r.le(20),
            "actual_entrant":r.le(10)&~train.past_top,"actual_boundary":r.between(8,15)}[rule]
    raw=1+(multiple-1)*np.asarray(flags.get(rule,boundary if rule=="priority_scaled" else flags["uniform"]),dtype=float)
    zero=np.zeros(len(train),dtype=bool)
    if rule in SCALE:
        name={"scale_absolute":"mase_scale","size":"abs_scale"}.get(rule,"rmsse_scale")
        d=train[name].to_numpy()
        valid=np.isfinite(d)&(d>0)
        zero=~valid
        standardized=np.ones(len(train))
        if valid.any():
            multiplier=np.median(d[valid])/d[valid]
            standardized[valid]=multiplier.clip(max=np.quantile(multiplier,.95))
        raw*=standardized
    assert np.isfinite(raw).all() and (raw>0).all()
    return raw/raw.mean(),int(zero.sum())


def recipe():
    rows=[]
    def add(method, rule="uniform", multiple=1, objective="standard", window=24, pool="full"):
        key=f"{method}/{rule}{multiple}/{objective}/{window}/{pool}"
        rows.append(dict(model=key,method=method,rule=rule,multiple=multiple,objective=objective,window=window,pool=pool))
    for method in FIELDS:
        for rule in PRIOR+LABEL:
            add(method,rule,3)
        for rule in ("prior_boundary","actual_entrant"):
            for ratio in (2,5,10):
                add(method,rule,ratio)
    for method in FIELDS[:3]:
        for rule in SCALE:
            add(method,rule,3 if rule=="priority_scaled" else 1)
    for loss in ("regression_l1","huber"):
        add("lgb_reg_daily",objective=loss)
    for label in ("binary","grade20","boundary"):
        add("lambda",objective=label)
    for method in ("ridge_lean","lgb_reg_daily","lambda"):
        for pool in SELECTED_POOLS:
            add(method,pool=pool)
    for method in ("ridge_flow","lgb_reg_daily","lambda"):
        for win in (36,"expanding"):
            for rule,mult in (("uniform",1),("prior_boundary",3)):
                add(method,rule,mult,window=win)
    return pd.DataFrame(rows)


def ranking_fusion(target, specialized, base, mask):
    # Convert to within-group ranks on both sides, then reassign baseline group scores.
    # The output only determines rank. It is never used as a forecast in bottle units.
    values=base.copy()
    selected=np.flatnonzero(mask)
    chosen=stage3.rank(target.loc[mask],specialized[mask]).item_no
    position={sku:i for i,sku in enumerate(target.item_no)}
    values[[position[sku] for sku in chosen]]=np.sort(base[selected])[::-1]
    return values


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    panel,_,by,sets=load()
    candidate_evaluation(panel,by,sets)
    c=recipe()
    c.to_csv(OUT/"experiment_configurations.csv",index=False)
    pd.Series(WEIGHTS,name="rule").rename_axis("weight").to_csv(OUT/"training_weight_definitions.csv")
    cache=read_parquet(ADAPT/"points.parquet")
    base=cache[cache.model.isin(["mean3","ewm","ridge_flow","ridge_lean","lgb_reg_daily","ridge_gate"])].pivot(
        index=["month","item_no"],columns="model",values="predicted_net")
    monthly=[]
    packed=[]
    D=choose_columns(panel,"D")
    fine=[x for x in read_parquet(BUS/"fine.parquet") if x.startswith("d_")]
    excludes=set(STATES)|set(STATES.values())
    cols={
        "ridge_flow":D+["int_positive","int_lines"],
        "ridge_lean":D+LEAN,
        "lgb_reg_daily":D+fine,
        "lambda":D+[k for k in panel if k.startswith(("store_","int_","th_","state_")) and k not in excludes],
    }
    label_fields={"month","item_no","recorded_bottles","actual_rank","past_rank"}
    assert not any(label_fields&set(x) for x in cols.values())
    records=[]
    for month,target in panel.groupby("month"):
        if not START<=month<=END:
            continue
        print(month,flush=True)
        known=panel[panel.month.lt(month)]
        pre=target[["month","item_no"]]
        idx=pd.MultiIndex.from_frame(pre)
        reference=base.reindex(idx)
        assert reference.notna().all().all()
        result={k:(reference[k].to_numpy(),"bottles") for k in reference}
        result["last_qty"]=(target.last_qty.to_numpy(),"bottles")
        for k in ("last","mean3","ewm"):
            # Optional restricted evaluation uses score support, not actual future labels.
            for n in (20,30,50):
                eligible=target.item_no.isin(sets[month][f"{k}{n}"]).to_numpy()
                restricted=(target.last_qty.to_numpy() if k=="last" else result[k][0])
                result[f"restricted_{k}{n}"]=(restricted,"bottles")
        transforms={}
        for rec in c.itertuples(index=False):
            method=rec.method
            key=(method,rec.window,rec.pool)
            if key not in transforms:
                train=known
                if rec.window!="expanding":
                    train=train[train.month.ge(prior(month,rec.window))]
                assert train.month.max()<month
                if rec.pool!="full":
                    masks=[g.item_no.isin(sets[m][rec.pool]) for m,g in train.groupby("month",sort=True)]
                    train=train.loc[pd.concat(masks)]
                rep=representation("ridge" if method.startswith("ridge") else method,cols[method])
                x=rep.fit_transform(train[cols[method]])
                z=rep.transform(target[cols[method]])
                transforms[key]=(train,x,z)
            train,x,z=transforms[key]
            weights,zero=emphasis(train,month,rec.rule,rec.multiple)
            family="ridge" if method.startswith("ridge") else "lgb_reg" if method=="lgb_reg_daily" else "lgb_rank"
            estimator=model_for(family)
            if family=="lgb_rank":
                y=gains(train,rec.objective)
                assert train.month.is_monotonic_increasing
                estimator.set_params(label_gain=list(range(21)))
                estimator.fit(x,y,group=train.groupby("month",sort=False).size().tolist(),sample_weight=weights)
            else:
                if rec.objective!="standard":
                    estimator.set_params(objective=rec.objective)
                estimator.fit(x,train.recorded_bottles,sample_weight=weights)
            score=estimator.booster_.predict(z,num_threads=2) if family.startswith("lgb") else estimator.predict(z)
            unit="bottles" if family!="lgb_rank" else "rank_score"
            if rec.pool!="full":
                interested=target.item_no.isin(sets[month][rec.pool]).to_numpy()
                if unit=="bottles":
                    score=np.where(interested,score,reference["ewm"])
                else:
                    # Place restricted ranks within the full EWM ordering without mixing units.
                    ewm_rank=stage3.rank(target,reference["ewm"].to_numpy()).set_index("item_no").predicted_rank
                    score=ranking_fusion(target,score,-target.item_no.map(ewm_rank).to_numpy(dtype=float),interested)
            result[rec.model]=(score,unit)
            records.append(dict(month=month,model=rec.model,train_first=train.month.min(),train_last=train.month.max(),
                 train_months=train.month.nunique(),train_rows=len(train),zero_or_undefined_scale=zero,
                 min_weight=weights.min(),max_weight=weights.max(),mean_weight=weights.mean(),
                 train_label_weight=rec.rule in LABEL, features="|".join(cols[method])))
        # Existing enhanced Lambda with identical feature recipe (matched historical baseline).
        train=known[known.month.ge(prior(month,24))]
        rep=representation("lgb_rank",cols["lambda"])
        x=rep.fit_transform(train[cols["lambda"]])
        est=model_for("lgb_rank").set_params(label_gain=list(range(21)))
        est.fit(x,gains(train,"standard"),group=train.groupby("month",sort=False).size().tolist(),
                sample_weight=np.ones(len(train)))
        result["lambda_enhanced"]=(est.booster_.predict(rep.transform(target[cols["lambda"]]),num_threads=2),"rank_score")
        stable=(target.past_rank.le(5)&target.top_count3.ge(2)).to_numpy()
        boundary=target.past_rank.between(6,20).to_numpy()
        ridge="ridge_lean/uniform1/standard/24/last20"
        tree="lgb_reg_daily/uniform1/standard/24/dynamic"
        base_qty=reference["ewm"].to_numpy()
        dual=np.where(stable,result[ridge][0],np.where(boundary,result[tree][0],base_qty))
        existing=np.where(stable,reference.ridge_lean,np.where(boundary,reference.lgb_reg_daily,base_qty))
        result["dual_specialist"]=(dual,"bottles")
        result["dual_global_heads"]=(existing,"bottles")
        result["blend_dual_specialist"]=(.5*dual+.5*base_qty,"bottles")
        for method,(score,unit) in result.items():
            assert np.isfinite(score).all()
            restricted=method.startswith("restricted_")
            group=target
            if restricted:
                group=target[target.item_no.isin(sets[month][method.removeprefix("restricted_")])]
                score=score[target.index.get_indexer(group.index)]
            ordered=stage3.rank(group,score)
            rr=ordered[["item_no","predicted_rank","score"]].assign(month=month,model=method,unit=unit,
                restricted=restricted,split=split(month))
            packed.append(rr)
        low=target.past_rank.between(4,7)|target.past_rank.between(18,22)
        for m in ("dual_specialist","dual_global_heads","blend_dual_specialist"):
            delta=result[m][0]-base_qty
            for i in np.flatnonzero(low):
                monthly.append(dict(month=month,item_no=target.item_no.iloc[i],model=m,past_rank=target.past_rank.iloc[i],
                    ewm=base_qty[i],prediction=result[m][0][i],delta=delta[i],actual=target.recorded_bottles.iloc[i]))
    pd.DataFrame(records).to_csv(OUT/"training_fold_audit.csv",index=False)
    pd.DataFrame(monthly).to_csv(OUT/"boundary_switch_checks.csv",index=False)
    write_parquet(pd.concat(packed,ignore_index=True),CACHE/"predictions.parquet")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
