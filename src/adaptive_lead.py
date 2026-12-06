"""Event-order sensitivity using observed daily positive order sequences."""
import numpy as np
import pandas as pd

from .adaptive_inventory import Archive, ROOT, allocate, divide, settle


def simulate(archive, months, daily, policy, scenario):
    start=pd.Period(months[0]).start_time
    end=pd.Period(months[-1]).end_time.normalize()
    dates=pd.date_range(start,end)
    cap=archive.fixed
    n=len(archive.ids)
    open_qty=np.zeros(n)
    book=np.zeros(n)
    pending={}
    pipeline=np.zeros(n)
    commit=0.
    goals={}
    rows=[]; events=[]
    for day in dates:
        month=day.strftime("%Y-%m")
        period=day.to_period("M")
        price,_,legal,_,_,priority,_,_,_,_=archive.arrays[month]
        if month not in goals:
            goals[month]=archive.target(month,policy)[0]
        arrival,acquisition=pending.pop(day,(np.zeros(n),np.zeros(n)))
        pipeline-=arrival
        commit-=acquisition.sum()
        combined=open_qty+arrival
        book=np.where(combined>0,divide(open_qty*book+acquisition,combined),book)
        open_qty=combined
        order,arrival_on=np.zeros(n),None
        order_cycle=7 if scenario=="weekly_7d" else period.days_in_month
        if (scenario=="weekly_7d" and (day-start).days%7==0) or (scenario!="weekly_7d" and day.day==1):
            # Weekly replenishment uses the frozen month-start forecast rate and current position.
            # A month-ahead order uses the same estimate for the following month's rate/volume.
            goal=goals[month].copy()
            if scenario=="weekly_7d":
                goal=goal*14/period.days_in_month
            arrival_on=day if scenario=="monthly_0d" else day+pd.offsets.MonthBegin(1) if scenario=="monthly_1m" else day+pd.Timedelta(days=7)
            before=open_qty@book+commit
            projected=open_qty+pipeline
            if scenario=="monthly_1m":
                expected_outflow=archive.point(month,policy.split(":")[0])
                projected=np.maximum(projected-expected_outflow,0)
            order=allocate(goal,projected,price,max(0,cap-before),"equal",np.ones(n),np.zeros(n))
            acquisition=order*price
            order_cost=acquisition.sum()
            assert before+order_cost<=cap+1e-5
            events.append(dict(policy=policy,scenario=scenario,order_on=day,arrival_on=arrival_on,
                model_data_through=period.start_time-pd.Timedelta(days=1),
                inventory_state_through=day-pd.Timedelta(days=1) if not (arrival>0).any() else day,
                forecast_month=month,schedule_days=order_cycle,units=order.sum(),purchase_cost=order_cost,
                committed_funds=before+order_cost,previous_pipeline=commit,new_pipeline=commit+order_cost if arrival_on>day else commit))
            if arrival_on==day:
                new_open=open_qty+order
                book=np.where(new_open>0,divide(open_qty*book+acquisition,new_open),book)
                open_qty=new_open
            else:
                existing,previous=pending.get(arrival_on,(np.zeros(n),np.zeros(n)))
                pending[arrival_on]=(existing+order,previous+acquisition)
                pipeline+=order
                commit+=order_cost
        y=daily.get(day,np.zeros(n))
        served,closing=settle(open_qty,np.zeros(n),y)
        rows.append(dict(policy=policy,scenario=scenario,day=day,month=month,demand=y.sum(),served=served.sum(),
            priority_demand=y[priority].sum(),priority_served=served[priority].sum(),holding=((open_qty+closing)/2)@book,
            ending=closing@book,pipeline_funds=commit,pipeline_units=pipeline.sum(),order_bottles=order.sum(),
            monthly_sku_demand=y,monthly_sku_served=served))
        assert (pipeline>=-1e-6).all() and commit>=-1e-5
        open_qty=closing
    return rows,events


def run():
    src=Archive()
    d=src.daily.groupby(["day","item_no"]).positive.sum()
    daily={m:g.droplevel("day").reindex(src.ids,fill_value=0).to_numpy() for m,g in d.groupby(level="day")}
    paths=[]; detail=[]; event_log=[]
    for pol in ("ewm:point","ewm:safety","ewm:q75","mean3:q75","lgb_reg_daily:q75","ridge_lean:point",
                "shrunken_recent_best:point"):
        for scenario in ("monthly_0d","monthly_7d","weekly_7d","monthly_1m"):
            rows,events=simulate(src,src.months,daily,pol,scenario)
            event_log.extend(events)
            df=pd.DataFrame(rows)
            sums=[]
            for month,g in df.groupby("month"):
                demand=np.stack(g.monthly_sku_demand).sum(axis=0)
                served=np.stack(g.monthly_sku_served).sum(axis=0)
                positive=demand>0
                sums.append(dict(policy=pol,scenario=scenario,month=month,served=g.served.sum(),demand=g.demand.sum(),
                      equal_sum=divide(served,demand)[positive].sum(),equal_n=positive.sum(),holding=g.holding.mean(),
                      peak_pipeline=g.pipeline_funds.max(),priority_served=g.priority_served.sum(),
                      priority_demand=g.priority_demand.sum(),closing_pipeline=g.pipeline_funds.iloc[-1],
                      worst_daily_service=divide(g.served.to_numpy(),g.demand.to_numpy())[g.demand.gt(0)].min()))
            g=pd.DataFrame(sums)
            detail.extend(sums)
            for period,r in [("all",g),*g.groupby(g.month.str[:4])]:
                paths.append(dict(policy=pol,scenario=scenario,period=period,months=len(r),bottle_service=r.served.sum()/r.demand.sum(),
                    equal_service=r.equal_sum.sum()/r.equal_n.sum(),priority_service=r.priority_served.sum()/r.priority_demand.sum(),
                    mean_holding=r.holding.mean(),peak_pipeline=r.peak_pipeline.max(),closing_pipeline=r.closing_pipeline.iloc[-1],
                    min_monthly_service=(r.served/r.demand).min()))
    pd.DataFrame(paths).to_csv(ROOT/"lead_time_sensitivity.csv",index=False)
    pd.DataFrame(detail).to_csv(ROOT/"lead_time_monthly.csv",index=False)
    pd.DataFrame(event_log).to_csv(ROOT/"lead_time_order_events.csv",index=False)


if __name__=="__main__":
    run()
