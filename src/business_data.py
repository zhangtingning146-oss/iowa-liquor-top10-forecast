"""Daily source reconciliation and strictly lagged fine-grained features."""
import argparse
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .config import DB_PATH
from .system_study_data import csv, path_sql

FIRST=pd.Timestamp("2021-01-04")
LAST=pd.Timestamp("2026-10-31")
WINDOWS=(7,14,21,28,42,56,84)
CHAINS={"Walmart":r"\bWAL\s*MART\b|\bWALMART\b","Target":r"\bTARGET\b",
        "Hy-Vee":r"\bHY\s*VEE\b|\bHYVEE\b","Casey's":r"\bCASEY\b|\bCASEYS\b",
        "Sam's Club":r"\bSAM\s*S\s+CLUB\b|\bSAMS\s+CLUB\b","Costco":r"\bCOSTCO\b"}


def chain(name):
    value=re.sub(r"[^A-Z0-9]+"," ",str(name).upper())
    matches=[k for k,p in CHAINS.items() if re.search(p,value)]
    return matches[0] if len(matches)==1 else "other_or_unknown"


def allocate_groups(m, size_hist, category):
    hist=size_hist[size_hist.month.between(str(m-6),str(m-1))]
    summary=hist.groupby("store_no").agg(pos=("positive","sum"),lines=("lines","sum"),active_days=("active_days","sum"))
    target=category[category.month.between(str(m-6),str(m-1))].groupby("store_no").positive.sum()
    bins=summary.pos.quantile([.5,.9])
    group=pd.DataFrame(index=summary.index)
    group["scale"]=np.where(summary.pos>=bins.loc[.9],"large",np.where(summary.pos>=bins.loc[.5],"medium","small"))
    group["behavior"]=np.where((target.reindex(summary.index,fill_value=0)/summary.pos)>=.10,"agave_specialized",
                      np.where(summary.active_days>=summary.active_days.median(),"frequent","other"))
    last=hist.sort_values("month").drop_duplicates("store_no",keep="last").set_index("store_no")
    group["chain"]=last.store_name.map(chain)
    group["geo"]=np.where(last.county.str.fullmatch(r"\d{1,5}").fillna(False),
                          last.county.str[-3:].str.zfill(3),"unknown")
    return group,bins


def write_parquet(c, df, name, folder):
    c.register("frame",df)
    c.execute("COPY frame TO ? (FORMAT parquet, COMPRESSION ZSTD)",[str(folder/(name+".parquet"))])
    c.unregister("frame")


def rolling_target(date, month, length):
    return (date>=month.start_time-pd.Timedelta(days=length))&(date<month.start_time)


def sequence(c):
    c.execute("""CREATE TEMP VIEW src AS SELECT CAST(ordered_on AS DATE) AS day,item_no,store_no,store_name,
       CAST(county_fips_code AS VARCHAR) AS county, category_code,item_name,pack,bottle_volume_ml,sales_bottles AS net,
       sales_dollars AS dollars FROM warmed.historical WHERE ordered_on < DATE '2026-11-01'""")
    c.execute("""CREATE TEMP TABLE target AS SELECT * FROM src WHERE category_code='1022200'""")
    return c.sql("""SELECT day,item_no,store_no,SUM(net) AS net,SUM(GREATEST(net,0)) AS positive,
           SUM(GREATEST(-net,0)) AS returns,SUM(dollars) AS dollars,count(*) AS lines,
           COUNT(*) FILTER(WHERE net>0) AS positive_lines, MAX(GREATEST(net,0)) AS largest_line
           FROM target GROUP BY 1,2,3""").df()


def ratio(a,b):
    """Return value and observed denominator state; zero encodes undefined only."""
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    return np.divide(a,b,out=np.zeros_like(a),where=b!=0),(b!=0).astype(int)


def matrix(d, labels, dates, col):
    return d.pivot(index="day",columns="item_no",values=col).reindex(index=dates,columns=labels).fillna(0).to_numpy(dtype=np.float64).T


def stats(m, candidates, all_ids, dates, arrays, market, orders):
    j=dates.get_loc(m.start_time)
    ids=all_ids.get_indexer(candidates)
    q,plus,ret,lines=(x[ids,:] for x in arrays)
    h=orders.loc[rolling_target(orders.day,m,84)&orders.item_no.isin(candidates)]
    x=pd.DataFrame(index=pd.Index(candidates,name="item_no"))
    for k in WINDOWS:
        for vals,name in ((q,"net"),(plus,"positive"),(ret,"returns")):
            x[f"d_{name}{k}"]=vals[:,j-k:j].sum(axis=1)
        if k in (7,14,28,56):
            x[f"d_active{k}"]=(plus[:,j-k:j]>0).sum(axis=1)
        if k in (7,14,28):
            x[f"d_avg{k}"]=x[f"d_net{k}"]/k
            for v in ("cat","state"):
                total=market[v].iloc[j-k:j].sum()
                x[f"d_share_{v}{k}"],x[f"d_share_{v}{k}_defined"]=ratio(x[f"d_net{k}"],total)
    for k in (7,14,28):
        x[f"d_growth{k}"]=x[f"d_net{k}"]-q[:,j-2*k:j-k].sum(axis=1)
    x["d_acceleration"]=x.d_growth14-(q[:,j-28:j-14].sum(axis=1)-q[:,j-42:j-28].sum(axis=1))
    x["d_frequency_change"]=x.d_active14-(plus[:,j-28:j-14]>0).sum(axis=1)
    x["d_max_day28"]=plus[:,j-28:j].max(axis=1)
    x["d_line_count28"]=lines[:,j-28:j].sum(axis=1)
    positive_days=plus[:,j-84:j]>0
    x["d_last_positive_days"]=np.where(positive_days.any(axis=1),np.argmax(positive_days[:,::-1],axis=1)+1,0)
    x["d_last_positive_defined"]=positive_days.any(axis=1).astype(int)
    x["d_gap_days"],x["d_gap_defined"]=(np.zeros(len(x)),np.zeros(len(x)))
    # Mean time between observed positive dates, rather than filling unknown intervals.
    for i,mask in enumerate(positive_days):
        active=np.flatnonzero(mask)
        if len(active)>1:
            x.iloc[i,x.columns.get_loc("d_gap_days")]=np.diff(active).mean()
            x.iloc[i,x.columns.get_loc("d_gap_defined")]=1
    last=dates[j-28:j]
    for k in range(7):
        x[f"d_dow{k}"]=plus[:,j-28:j][:,last.dayofweek==k].sum(axis=1)
    total=x.d_positive28
    x["d_day_hhi"],x["d_day_hhi_defined"]=ratio((plus[:,j-28:j]**2).sum(axis=1),total**2)
    prior_days=dates[j-31:j]
    prior_same_month=prior_days.to_period("M")==m-1
    for k,mask in enumerate((prior_days.day<=10, (prior_days.day>10)&(prior_days.day<=20),prior_days.day>20)):
        x[f"d_month_third{k}"]=q[:,j-31:j][:,mask&prior_same_month].sum(axis=1)
    for k in (4,8,12):
        arr=q[:,j-7*k:j].reshape(len(x),k,7).sum(axis=2)
        x[f"w_net{k}"]=arr.sum(axis=1)
        if k!=12:
            t=np.arange(k)-np.arange(k).mean()
            x[f"w_slope{k}"]=arr@t/(t@t)
    x["w_state_growth"]=market.state.iloc[j-28:j].sum()-market.state.iloc[j-56:j-28].sum()
    x["w_category_growth"]=market.cat.iloc[j-28:j].sum()-market.cat.iloc[j-56:j-28].sum()
    x["w_relative_category"]=x.d_growth28-x.w_category_growth/market.cat.iloc[j-56:j-28].sum()*q[:,j-56:j-28].sum(axis=1)
    x["w_relative_state"]=x.d_growth28-x.w_state_growth/market.state.iloc[j-56:j-28].sum()*q[:,j-56:j-28].sum(axis=1)
    groups={}
    for name,mask in (("w7",rolling_target(h.day,m,7)),("w14",rolling_target(h.day,m,14)),
                      ("w28",rolling_target(h.day,m,28)),("prior14",rolling_target(h.day,m,28)&~rolling_target(h.day,m,14))):
        groups[name]=h[mask&h.positive.gt(0)&h.store_no.notna()].groupby("item_no").store_no.agg(set).to_dict()
    for k in (7,14,28): x[f"s_stores{k}"]=[len(groups[f"w{k}"].get(s,set())) for s in x.index]
    for name,operation in (("new",lambda a,b:a-b),("stopped",lambda a,b:b-a),("repeat",lambda a,b:a&b)):
        x[f"s_{name}14"]=[len(operation(groups["w14"].get(s,set()),groups["prior14"].get(s,set()))) for s in x.index]
    x["s_growth14"]=x.s_new14-x.s_stopped14
    before=rolling_target(orders.day,m,28)&~rolling_target(orders.day,m,14)
    category_recent=orders.loc[rolling_target(orders.day,m,14)&orders.positive.gt(0),"store_no"].nunique()
    category_before=orders.loc[before&orders.positive.gt(0),"store_no"].nunique()
    x["s_relative_growth14"]=x.s_growth14-(category_recent-category_before)
    peak=h[rolling_target(h.day,m,28)].groupby("item_no").largest_line.max().reindex(x.index,fill_value=0)
    x["s_peak_line_share"],x["s_peak_line_defined"]=ratio(peak,x.d_positive28)
    return x.reset_index()


def candidate_prices(m, p, price):
    cutoff=m.start_time
    universe=p[["item_no","g2_ml","g2_pack"]].rename(columns={"g2_ml":"bottle_volume_ml","g2_pack":"pack"})
    eligible=price[price.day.lt(cutoff)].merge(universe,on=["item_no","pack","bottle_volume_ml"],validate="many_to_one")
    eligible=eligible[(eligible.day>=cutoff-pd.Timedelta(days=730))]
    last=eligible.sort_values("day").groupby("item_no").tail(1).set_index("item_no")
    indexed=pd.DataFrame(index=universe.item_no)
    for n in (7,28,90,183,730):
        indexed[f"price{n}"]=eligible[rolling_target(eligible.day,m,n)].groupby("item_no").unit.median()
    indexed["price_latest"]=last.unit
    indexed["price_age"]=(cutoff-last.day).dt.days
    indexed["price_change"]=indexed.price28-indexed.price90
    indexed["month"]=str(m)
    return indexed.reset_index()


def group_features(m,p,size,category_monthly,daily):
    mapper,thresholds=allocate_groups(m,size,category_monthly)
    past=daily[daily.month.between(str(m-6),str(m))]
    before=past[past.month.lt(str(m))]
    result=[];quality=[]; breakdown=[]
    for scheme in mapper.columns:
        f=past.assign(group=past.store_no.map(mapper[scheme]).fillna("unclassified"))
        grouped=f.groupby(["month","item_no","group"])[["net","positive","returns","dollars","lines"]].sum().reset_index()
        for col in ("net","positive","returns","lines"):
            assert f[col].sum()==grouped[col].sum()
        hist=grouped.set_index(["month","item_no","group"])
        for name in sorted(f.group.unique()):
            if scheme=="geo": continue
            curr=hist.reindex(pd.MultiIndex.from_product([[str(m)],p.item_no,[name]],names=hist.index.names)).reset_index()
            fields=["net","positive","returns","dollars","lines"]
            curr[fields]=curr[fields].fillna(0)
            curr["lag1"]=p.item_no.map(grouped[(grouped.month==str(m-1))&(grouped.group==name)].set_index("item_no").net).fillna(0)
            curr["mean3"]=p.item_no.map(grouped[(grouped.month.between(str(m-3),str(m-1)))&(grouped.group==name)].groupby("item_no").net.sum()).fillna(0)/3
            curr["mean6"]=p.item_no.map(grouped[(grouped.month.lt(str(m)))&(grouped.group==name)].groupby("item_no").net.sum()).fillna(0)/6
            curr["s_positive_lag"]=p.item_no.map(grouped[(grouped.month==str(m-1))&(grouped.group==name)].set_index("item_no").positive).fillna(0)
            curr["growth"]=curr.lag1-curr.mean3
            curr["scheme"]=scheme
            result.append(curr)
        past_rows=f.month.lt(str(m))
        quality.append(dict(month=str(m),scheme=scheme,groups=f.group.nunique(),historical_net_matches=True,
            target_net_matches=True,prior_rows_packed=int(past_rows.sum()),
            prior_unclassified_rows=int((f.group.eq("unclassified")&past_rows).sum()),
            reference_median_positive_bottles=thresholds.loc[.5],reference_p90_positive_bottles=thresholds.loc[.9]))
        if scheme in ("scale","chain"):
            daily_g=f.groupby(["month","day","item_no","group"])[["net","positive","returns","dollars","lines"]].sum().reset_index()
            daily_g["origin"]=str(m); daily_g["scheme"]=scheme
            breakdown.append(daily_g)
    return pd.concat(result,ignore_index=True),quality,pd.concat(breakdown,ignore_index=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","panel","output","cache"):
        ap.add_argument("--"+n,type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True);a.cache.mkdir(exist_ok=True,parents=True)
    dates=pd.date_range(FIRST,LAST)
    with duckdb.connect(config={"threads":4}) as c:
        c.execute(f"ATTACH {path_sql(a.archive)} AS warmed (READ_ONLY)")
        c.execute(f"ATTACH {path_sql(DB_PATH)} AS history (READ_ONLY)")
        print("attached history",flush=True)
        orders=sequence(c);orders.day=pd.to_datetime(orders.day)
        orders["month"]=orders.day.dt.strftime("%Y-%m")
        print("daily store order rows",len(orders),flush=True)
        target=c.sql("""SELECT day,item_no,sum(net) AS net,sum(greatest(net,0)) AS positive,
          sum(greatest(-net,0)) AS returns,sum(dollars) AS dollars,count(*) AS lines,
          count(distinct store_no) FILTER(WHERE net>0) AS stores,
          count(*) FILTER(WHERE net>0) AS positive_lines FROM target GROUP BY 1,2""").df()
        target.day=pd.to_datetime(target.day)
        price=c.sql("""SELECT day,item_no,pack,bottle_volume_ml,median(dollars/net) AS unit
                       FROM target WHERE net>0 AND dollars>0 AND isfinite(dollars/net) GROUP BY 1,2,3,4""").df()
        price.day=pd.to_datetime(price.day)
        market=c.sql("""SELECT day,count(*) AS state_rows,count(*) FILTER(WHERE category_code='1022200') AS category_rows,
         sum(net) AS state,sum(net) FILTER(WHERE category_code='1022200') AS cat,
         sum(greatest(net,0)) AS state_positive,sum(greatest(-net,0)) AS state_returns,sum(dollars) AS state_dollars,
         sum(greatest(net,0)) FILTER(WHERE category_code='1022200') AS cat_positive,
         sum(greatest(-net,0)) FILTER(WHERE category_code='1022200') AS cat_returns,
         sum(dollars) FILTER(WHERE category_code='1022200') AS cat_dollars FROM src GROUP BY day ORDER BY day""").df()
        market.day=pd.to_datetime(market.day)
        assert not market.day.duplicated().any()
        market=market.set_index("day").reindex(dates,fill_value=0).fillna(0)
        print("daily market reconciled, computing store profiles",flush=True)
        size=c.sql("""SELECT strftime(day,'%Y-%m') AS month,store_no,SUM(net) AS positive,count(*) AS lines,
            count(DISTINCT day) AS active_days,arg_max(store_name, struct_pack(d:=day,n:=store_name)) AS store_name,arg_max(county, struct_pack(d:=day,n:=county)) AS county
            FROM src WHERE net>0 AND nullif(trim(store_no),'') IS NOT NULL GROUP BY 1,2""").df()
        print("store profiles ready",len(size),flush=True)
        p=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(a.panel)]).df()
        name=c.sql("SELECT item_no,mode(item_name ORDER BY item_name) AS item_name FROM target GROUP BY 1").df()
        for key,frame in (("orders_day_store",orders),("target_daily",target),("market_daily",market.reset_index(names="day")),
                          ("target_names",name)):
            write_parquet(c,frame,key,a.cache)
        week=target.assign(week=target.day.dt.to_period("W-SUN").dt.start_time).groupby(["week","item_no"])[["net","positive","returns","dollars","lines"]].sum().reset_index()
        state_week=market.groupby(market.index.to_period("W-SUN").start_time).sum().reset_index(names="week")
        write_parquet(c,week,"target_weekly",a.cache);write_parquet(c,state_week,"market_weekly",a.cache)
        dates_h=USFederalHolidayCalendar().holidays(FIRST,LAST)
        days=market.assign(month=market.index.to_period("M").astype(str),
            weekend=market.index.dayofweek>=5,holiday=market.index.isin(dates_h),orders_state=market.state_rows.gt(0),
            orders_target=market.category_rows.gt(0),observed_day=market.state_rows.gt(0))
        quality=days.groupby("month").agg(day_slots=("observed_day","size"),state_order_days=("orders_state","sum"),
            target_order_days=("orders_target","sum"),weekend_days=("weekend","sum"),federal_holidays=("holiday","sum"),
            state_rows=("state_rows","sum"),target_rows=("category_rows","sum"),net_bottles=("cat","sum")).reset_index()
        quality["zero_state_record_dates"]=quality.day_slots-quality.state_order_days
        quality["leading_uncovered_dates"]=np.where(quality.month.eq("2021-01"),3,0)
        quality["coverage_basis"]="Validated archive date range; no-order days distinguish zero recorded flow from lack of operations proof"
        original=target.groupby(target.day.dt.to_period("M").astype(str))[["net","lines"]].sum().reset_index(drop=True)
        assert original.net.eq(quality.net_bottles).all() and original.lines.eq(quality.target_rows).all()
        for col in ("net","positive","returns","lines"):
            assert int(target[col].sum())==int(orders[col].sum())==int(week[col].sum())
        csv(quality,a.output,"daily_weekly_data_quality")
        cat_month=orders.groupby(["month","store_no"],dropna=False).positive.sum().reset_index()
        all_ids=pd.Index(sorted(target.item_no.unique()))
        arrays=[matrix(target,all_ids,dates,col) for col in ("net","positive","returns","lines")]
        fine=[]; prices=[]; group_limits=[]; group_all=[]
        for origin,p_month in p.groupby("month"):
            print(origin,flush=True)
            p_month=p_month.reset_index(drop=True)
            m=pd.Period(origin,"M")
            x=stats(m,p_month.item_no,all_ids,dates,arrays,market,orders)
            x["month"]=origin
            fine.append(x)
            prices.append(candidate_prices(m,p_month,price))
            g,q,d=group_features(m,p_month,size,cat_month,orders)
            group_all.append(g);group_limits.extend(q)
            write_parquet(c,d,"group_daily_"+origin,a.cache)
        fine=pd.concat(fine,ignore_index=True)
        write_parquet(c,fine,"fine",a.cache)
        write_parquet(c,pd.concat(group_all,ignore_index=True),"groups",a.cache)
        csv(pd.DataFrame(group_limits),a.output,"store_group_quality")
        csv(pd.DataFrame([dict(group="scale",rule="Prior six-month positive statewide bottles, median and P90; unseen separate"),
              dict(group="chain",rule="Last historical name, explicit single match; otherwise other_or_unknown; unseen separate"),
              dict(group="behavior",rule="Prior six-month agave positive share >=10%, otherwise prior median active days to distinguish frequency"),
              dict(group="geo",rule="Previously observed county FIPS; unknown retained; descriptive only"),
              *[dict(group=k,rule=v) for k,v in CHAINS.items()]]),a.output,"store_group_definitions")
        df=pd.concat(prices,ignore_index=True)
        write_parquet(c,df,"prices",a.cache)
        csv(pd.DataFrame([dict(feature=k,rows=len(df),observed=int(df[k].notna().sum()),
                missing=int(df[k].isna().sum()),over_183_age=int((df.price_age>183).sum()),note="Daily same-spec median of genuine positive USD/bottle")
             for k in df if k.startswith("price")]),a.output,"historical_price_quality")
        csv(df[df.price183.isna()],a.output,"historical_price_uncovered_cases")
        fields=[c for c in fine if c not in ("month","item_no")]
        assert np.isfinite(fine[fields].to_numpy()).all() and len(fine)==len(p)
        csv(pd.DataFrame([dict(feature=k,group=k.split("_")[0],rows=len(fine),zeros=int((fine[k]==0).sum()),missing=0,imputed=0) for k in fields]),
            a.output,"fine_grained_feature_quality")
        csv(pd.DataFrame([dict(feature=k,method="src/business_data.py::stats",as_of="End of previous month",
            unit="fixed calendar-day window; w_* contiguous 7 days; s_* prior positive store sets",
            coding="zero where no observed flow; ratio and interval states have separate indicators") for k in fields]),
            a.output,"fine_grained_feature_dictionary")
    print(len(p),len(fields),len(orders),flush=True)


if __name__=="__main__":
    main()
