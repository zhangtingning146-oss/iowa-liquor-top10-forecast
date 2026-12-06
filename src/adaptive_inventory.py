"""Continuous paths with purchase-only and total stock-capital controls."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_probability import CACHE, ROOT, MODELS, read_parquet

BUS = Path("data/processed/business_value_study")
FACTORS = (.7,.85,1.,1.15,1.3)
MULT = (.8,.9,1.,1.05,1.1,1.15,1.2,1.3,1.4,1.5)
SERVICES = ("equal_service","bottle_service","dollar_service","priority_service")


def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)


def settle(open_qty, arrives, demand, returns=0):
    supply=open_qty+arrives
    served=np.minimum(supply,demand)
    ending=supply-served+returns
    assert (ending>=-1e-7).all()
    assert np.allclose(ending+served,supply+returns)
    return served,ending


def allocate(ceiling, current, price, room, objective, weight, pack, marginal=None):
    wanted=np.where(price>0,np.maximum(ceiling-current,0),0)
    remaining=max(room,0)
    buy=np.zeros_like(price)
    if marginal is None:
        limits=wanted[None,:]
        values=np.ones_like(limits)
    else:
        levels=np.maximum.accumulate(np.maximum(marginal-current,0),axis=0)
        limits=np.diff(levels,axis=0,prepend=np.zeros((1,len(price))))
        values=np.broadcast_to(np.array([.875,.625,.375,.175,.075])[:,None],limits.shape)
    if objective in ("equal","priority","priority_stores"):
        utility=divide(weight,np.maximum(ceiling,1))
    elif objective=="dollars":
        utility=price
    else:
        utility=np.ones_like(price)
    value=divide(values*utility,price)
    order=np.argsort(-value.ravel(),kind="stable")
    row,col=np.unravel_index(order,value.shape)
    rates=price[col]
    qty=limits[row,col]
    # Whole units first, followed by an affordable residual pass in priority order.
    step=pack[col]
    if np.any(step>0):
        qty=np.floor(divide(qty,step))*step
    full=rates*qty
    room_before=np.maximum(remaining-np.cumsum(full)+full,0)
    affordable=divide(room_before,rates)
    partial=np.minimum(qty,affordable)
    if np.any(step>0):
        partial=np.floor(divide(partial,step)+1e-9)*step
    np.add.at(buy,col,partial)
    if np.any(step>0):
        remaining-=buy@price
        for i in col:
            if pack[i]>0 and wanted[i]-buy[i]+1e-8>=pack[i] and 0<price[i]*pack[i]<=remaining+1e-8:
                add=pack[i]*min(np.floor((wanted[i]-buy[i]+1e-8)/pack[i]),np.floor((remaining+1e-8)/(price[i]*pack[i])))
                buy[i]+=add
                remaining-=add*price[i]
    assert buy@price<=room+1e-5
    assert (buy<=wanted+1e-5).all()
    return buy


class Archive:
    def __init__(self):
        p=read_parquet(CACHE/"points.parquet")
        q=read_parquet(CACHE/"probabilities.parquet").query("mode=='nearest'")
        d=read_parquet(BUS/"target_daily.parquet")
        self.daily=d.assign(day=pd.to_datetime(d.day))
        d["month"]=self.daily.day.dt.strftime("%Y-%m")
        d=d.groupby(["month","item_no"])[["positive","returns"]].sum()
        self.ids=pd.Index(sorted(set(d.index.get_level_values(1))|set(p.item_no)))
        self.G=p.groupby(["month","model"])
        legacy=pd.read_csv(ROOT.parent/"business_value_study/probabilistic_product_forecasts.csv",dtype={"item_no":str})
        self.legacy=legacy.groupby("month")
        self.Q=q.groupby(["month","model"])
        self.profile=pd.read_csv(ROOT/"product_behavior_profiles.csv",dtype={"item_no":str}).set_index(["month","item_no"])
        store=read_parquet(BUS/"orders_day_store.parquet")
        store["month"]=pd.to_datetime(store.day).dt.strftime("%Y-%m")
        positive=store.groupby(["month","item_no"]).positive.sum()
        amount=store[store.positive.gt(0) & store.dollars.gt(0)].groupby(["month","item_no"]).dollars.sum()
        lines=store[store.positive.gt(0) & store.dollars.gt(0)].groupby(["month","item_no"]).positive.sum()
        self.reference=amount.groupby("month").sum()
        self.d=d
        self.first=d.reset_index().groupby("item_no").month.min().reindex(self.ids)
        self.observed_price=(amount/lines).unstack()
        self.observed_price=self.observed_price.reindex(columns=self.ids).sort_index()
        self.months=sorted(p[p.month.ge("2025-01")].month.unique())
        self.arrays={}
        self.targets={}
        self.coverage=[]
        for m in self.months:
            t=self.G.get_group((m,"ewm")).set_index("item_no")
            t=t.reindex(self.ids)
            profile=self.profile.loc[m].reindex(self.ids)
            legal=t.price.gt(0).to_numpy()
            candidate=t.predicted_net.notna().to_numpy()
            old_items=self.legacy.get_group(m).item_no
            assert set(old_items)==set(self.ids[candidate]) and old_items.is_unique
            past=self.observed_price[self.observed_price.index<m].ffill().iloc[-1]
            ref=past.where(past.gt(0)).to_numpy()
            mark=t.price.where(t.price.gt(0),0).fillna(0).to_numpy()
            buy_price=t.price.where(t.price.gt(0),0).fillna(0).to_numpy()
            assert np.all(~legal | candidate)
            observed=d.loc[m].reindex(self.ids,fill_value=0)
            y=observed.positive.to_numpy()
            ret=observed.returns.to_numpy()
            rank=profile.last_rank.to_numpy()
            priority=(rank>=1)&(rank<=20)
            prior=t.prior_positive.fillna(0).to_numpy()
            stores=profile.prior_store_count.fillna(0).to_numpy()
            pack=t.pack.where(t.pack.ge(1)&t.pack.eq(np.floor(t.pack)),0).fillna(0).to_numpy()
            first=self.first.eq(m).to_numpy()
            for name,mask in (("legal",legal),("first_observed_outside",~candidate&first),
                ("outside_with_prior_price",~candidate&~first&np.isfinite(ref)),
                ("outside_no_prior_price",~candidate&~first&~np.isfinite(ref)),
                ("candidate_no_price_with_prior_archive",candidate&~legal&np.isfinite(ref)),
                ("candidate_no_price_in_archive",candidate&~legal&~np.isfinite(ref)),
                ("legal_missing_case_pack",legal&(pack==0))):
                self.coverage.append(dict(month=m,group=name,skus=int(mask.sum()),demand_skus=int((mask&(y>0)).sum()),
                    demand_bottles=y[mask].sum(),total_bottles=y.sum(),share=y[mask].sum()/y.sum()))
            self.arrays[m]=(buy_price,mark,legal,y,ret,priority,prior,stores,pack,candidate)
        self.fixed=self.cap_reference(self.months[0])

    def cap_reference(self, month):
        return float(self.reference[self.reference.index<month].tail(3).mean())

    def point(self,month,model):
        return self.G.get_group((month,model)).set_index("item_no").predicted_positive.reindex(self.ids,fill_value=0).to_numpy()

    def target(self,month,policy):
        key=(month,policy)
        if key in self.targets:
            return self.targets[key]
        model,action=policy.split(":")
        if model=="legacy_joint":
            goal=self.legacy.get_group(month).set_index("item_no")[action].reindex(self.ids,fill_value=0).to_numpy()
            assert np.isfinite(goal).all() and (goal>=0).all()
            self.targets[key]=(goal,None)
            return self.targets[key]
        point=self.point(month,model)
        marginal=None
        if action=="point":
            goal=point
        elif action.startswith("x"):
            goal=point*float(action[1:])
        else:
            q=self.Q.get_group((month,model)).set_index("item_no").reindex(self.ids,fill_value=0)
            if action=="safety":
                goal=point+np.maximum(0,q.q75-q.q50)
            elif action=="behavior":
                profile=self.profile.loc[month].reindex(self.ids)
                goal=np.select([profile.regime.eq("stable_priority"),profile.regime.eq("cyclical"),
                    profile.regime.eq("intermittent")],[q.q80,q.q90,q.q60],default=q.q75)
            elif action=="marginal":
                goal=q.q95
                marginal=q[["q25","q50","q75","q90","q95"]].to_numpy().T
            else:
                goal=q[action]
        goal=np.asarray(goal)
        assert np.isfinite(goal).all() and (goal>=0).all()
        self.targets[key]=(goal,marginal)
        return goal,marginal


def ratio(a,b):
    return float(a/b) if b else np.nan


def path(src, months, policy, factor=1., constraint="capital_fixed", valuation="book",
         unit="continuous", objective="equal", initial=0, return_share=0, scope="continuous"):
    open_qty=np.zeros(len(src.ids))
    book=open_qty.copy()
    last_mark=open_qty.copy()
    previous_limit=None
    detail=[]; rows=[]
    for pos,month in enumerate(months):
        price,mark,legal,y,ret,priority,prior,stores,pack,candidate=src.arrays[month]
        mark=np.where(mark>0,mark,last_mark)
        last_mark=mark
        if pos==0 and initial:
            open_qty=np.where(legal,np.floor(prior*initial),0)
            book=price.copy()
        val=book if valuation=="book" else mark
        opening=open_qty@val
        limit=factor*(src.fixed if constraint in ("capital_fixed","flow_fixed") else src.cap_reference(month))
        capital=not constraint.startswith("flow")
        over=max(0.,opening-limit) if capital else 0.
        room=max(0.,limit-opening) if capital else limit
        revalued=bool(over>1e-6 and opening>open_qty@book+1e-6)
        cap_dropped=bool(over>1e-6 and previous_limit is not None and limit<previous_limit-1e-6)
        previous_limit=limit
        active=legal & (pack>0) if unit=="case" else legal
        purchase_price=np.where(active,price,0)
        weights=(1+np.log1p(prior*price) if objective=="priority" else
                 1+np.log1p(stores) if objective=="priority_stores" else np.ones_like(price))
        size=pack if unit=="case" else np.ones_like(price) if unit=="bottle" else np.zeros_like(price)
        goal,marginal=src.target(month,policy)
        buy=allocate(goal,open_qty,purchase_price,room,objective,weights,size,marginal)
        new=buy@price
        combined=open_qty+buy
        post=opening+new
        if capital:
            assert post <= max(limit,opening)+1e-5
            assert not (over>1e-6 and new>1e-6)
        if unit!="continuous":
            assert np.allclose(divide(buy,size),np.round(divide(buy,size)))
        average=divide(open_qty*book+buy*price,combined)
        # Return recovery is a scenario. Value recovered units from the opening/latest known unit cost.
        recovered=ret*return_share
        unit_value=np.where(average>0,average,np.where(book>0,book,mark))
        served,closing=settle(open_qty,buy,y,recovered)
        closing_book=closing@unit_value
        closing_fund=closing@(unit_value if valuation=="book" else mark)
        served_cost=served@unit_value
        before_returns=closing-recovered
        holding=(((combined+before_returns)/2)+recovered/2)@(unit_value if valuation=="book" else mark)
        # Equal across item-months with demand; amount service only where a legal prior price exists.
        unmet=y-served
        service=divide(served,y)
        active_demand=y>0
        dollar_mask=legal & active_demand
        rows.append(dict(scope=scope,month=month,policy=policy,factor=factor,constraint=constraint,valuation=valuation,
            unit=unit,objective=objective,initial=initial,return_share=return_share,limit=limit,opening_funds=opening,
            purchase=new,post_funds=post,closing_funds=closing_fund,closing_book=closing_book,
            holding_funds=holding,opening_over=over,revaluation_delta=opening-open_qty@book,
            over_revalued=revalued,over_cap_dropped=cap_dropped,
            served=served.sum(),demand=y.sum(),legal_served=served[legal].sum(),legal_demand=y[legal].sum(),
            dollar_served=served[dollar_mask]@price[dollar_mask],dollar_demand=y[dollar_mask]@price[dollar_mask],
            priority_served=served[priority].sum(),priority_demand=y[priority].sum(),n_service=active_demand.sum(),
            equal_served=service[active_demand].sum(),unmet=unmet.sum(),shortages=(unmet>1e-7).sum(),
            purchase_units=buy.sum(),opening_units=open_qty.sum(),closing_units=closing.sum(),recovered_units=recovered.sum(),
            served_cost=served_cost,conservation_error=open_qty.sum()+buy.sum()+recovered.sum()-served.sum()-closing.sum()))
        if constraint=="capital_fixed" and unit=="continuous" and objective=="equal" and scope=="continuous" and factor==1 and valuation=="book" and initial==0 and return_share==0 and policy in ("ewm:point","ewm:q75","lgb_reg_daily:q75","shrunken_recent_best:point"):
            idx=np.flatnonzero((y>0)|(combined>0))
            for j in idx:
                detail.append((month,src.ids[j],policy,price[j],open_qty[j],buy[j],y[j],served[j],closing[j],
                               closing[j]*unit_value[j],goal[j]))
        book=unit_value
        open_qty=closing
    return rows,detail


KEYS=["scope","policy","factor","constraint","valuation","unit","objective","initial","return_share"]


def summarize(rows):
    result=[]
    for key,t in rows.groupby(KEYS,sort=False):
        for period, g in [("all",t)]+list(t.groupby(t.month.str[:4])):
            result.append(dict(zip(KEYS,key,strict=True),period=period,months=len(g),
              equal_service=ratio(g.equal_served.sum(),g.n_service.sum()),bottle_service=ratio(g.served.sum(),g.demand.sum()),
              dollar_service=ratio(g.dollar_served.sum(),g.dollar_demand.sum()),priority_service=ratio(g.priority_served.sum(),g.priority_demand.sum()),
              legal_service=ratio(g.legal_served.sum(),g.legal_demand.sum()),mean_holding=g.holding_funds.mean(),
              peak_stock=g.post_funds.max(),last_stock=g.closing_funds.iloc[-1],procurement=g.purchase.sum(),
              turnover_annualized=ratio(g.served_cost.sum()*12/len(g),g.holding_funds.mean()),
              short_bottles=g.unmet.sum(),short_events=g.shortages.sum(),over_months=g.opening_over.gt(1e-6).sum(),
              largest_excess=g.opening_over.max(),capital_mean=g.limit.mean(),capital_max=g.limit.max()))
    return pd.DataFrame(result)


def run():
    archive=Archive()
    points=["mean3","ewm","ridge_flow","ridge_lean","lgb_reg_daily","shrunken_recent_best","ridge_gate"]
    primary=[m+":point" for m in points]
    standard=primary+[f"{m}:x{a}" for m,a in product(("ewm","mean3"),MULT) if a!=1]
    standard += [f"{model}:q{q}" for model,q in product(MODELS,(50,60,70,75,80,85,90,95))]
    standard += [f"{model}:{action}" for model,action in product(MODELS,("safety","behavior","marginal"))]
    standard += ["legacy_joint:"+level for level in ("q50","q75","q90")]
    common=primary+["ewm:q75","mean3:q75","lgb_reg_daily:q75","ewm:safety","mean3:safety","lgb_reg_daily:marginal","legacy_joint:q75"]
    rows=[];details=[]
    def collect(*args,**kwargs):
        result,d=path(archive,*args,**kwargs)
        rows.extend(result)
        details.extend(d)
    for pol,factor in product(standard,FACTORS):
        collect(archive.months,pol,factor)
    for pol,factor,constraint in product(common,FACTORS,("flow_fixed","flow_dynamic","capital_dynamic")):
        collect(archive.months,pol,factor,constraint)
    for pol in common:
        for unit,obj in product(("continuous","bottle","case"),("equal","bottles","dollars","priority","priority_stores")):
            if (unit,obj)!=("continuous","equal"):
                collect(archive.months,pol,unit=unit,objective=obj)
        collect(archive.months,pol,valuation="marked")
        collect(archive.months,pol,initial=.25)
        collect(archive.months,pol,return_share=.25)
        for year in ("2025","2026"):
            collect([m for m in archive.months if m.startswith(year)],pol,scope="restart_"+year)
    data=pd.DataFrame(rows)
    data.to_csv(ROOT/"inventory_monthly_paths.csv",index=False)
    stats=summarize(data)
    stats.to_csv(ROOT/"inventory_policy_comparison.csv",index=False)
    stats[stats.unit.ne("continuous")|stats.objective.ne("equal")].to_csv(ROOT/"inventory_integer_constraint_comparison.csv",index=False)
    pd.DataFrame(archive.coverage).to_csv(ROOT/"inventory_price_coverage.csv",index=False)
    pd.DataFrame(details,columns="month item_no policy purchase_price opening purchase actual_positive served closing closing_book_value target".split()).to_csv(ROOT/"inventory_selected_sku_paths.csv",index=False)
    core=stats[(stats.scope=="continuous")&(stats.unit=="continuous")&(stats.valuation=="book")&
               (stats.objective=="equal")&(stats.initial==0)&(stats.return_share==0)&(stats.constraint=="capital_fixed")]
    core.to_csv(ROOT/"service_at_equal_capital.csv",index=False)
    frontier=[];minimum=[]
    for (period,policy),g in core.groupby(["period","policy"]):
        for metric,target in product(SERVICES,(.8,.85,.9,.95)):
            feasible=g[g[metric]>=target].sort_values("capital_max")
            minimum.append(dict(period=period,policy=policy,metric=metric,target=target,achieved=not feasible.empty,
                 minimum_capital=feasible.capital_max.iloc[0] if len(feasible) else np.nan,
                 service_at_cap=feasible[metric].iloc[0] if len(feasible) else np.nan))
    for period,g in core.groupby("period"):
        for metric in SERVICES:
            ordered=g.sort_values(["mean_holding",metric],ascending=[True,False])
            previous=-1
            for r in ordered.itertuples():
                value=getattr(r,metric)
                nd=value>previous+1e-12
                previous=max(previous,value)
                frontier.append(dict(period=period,metric=metric,policy=r.policy,factor=r.factor,service=value,
                                     mean_holding=r.mean_holding,capital_limit=r.capital_max,pareto=nd))
    pd.DataFrame(minimum).to_csv(ROOT/"capital_at_equal_service.csv",index=False)
    pd.DataFrame(frontier).to_csv(ROOT/"service_capital_frontier.csv",index=False)
    checks=data.assign(after_order_over=data.post_funds-data.limit)
    checks=checks.groupby(["constraint","valuation","unit"],as_index=False).agg(months=("month","size"),
              max_open_over=("opening_over","max"),max_post_over=("after_order_over","max"),
              max_conservation_error=("conservation_error",lambda x:x.abs().max()))
    checks.to_csv(ROOT/"inventory_capital_constraint_checks.csv",index=False)
    paths=data[(data.scope=="continuous")&(data.factor==1)&(data.constraint=="capital_fixed")&(data.valuation=="book")
                 &(data.unit=="continuous")&(data.objective=="equal")&(data.initial==0)&(data.return_share==0)].copy()
    paths["service"]=paths.served/paths.demand
    base=paths[paths.policy.eq("ewm:point")].set_index("month")
    paths["service_delta"]=paths.service-paths.month.map(base.service)
    paths["holding_delta"]=paths.holding_funds-paths.month.map(base.holding_funds)
    paths[["month","policy","service_delta","holding_delta"]].to_csv(ROOT/"inventory_monthly_differences.csv",index=False)


if __name__=="__main__":
    run()
