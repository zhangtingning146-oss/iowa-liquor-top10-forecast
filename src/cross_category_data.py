"""Read-only archive aggregation and calendar-safe category panels."""
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .business_data import FIRST, LAST, matrix, stats, candidate_prices
from .adaptive_probability import read_parquet, write_parquet

OUT=Path("outputs/cross_category_study")
CACHE=Path("data/processed/cross_category_study")
MONTHS=pd.period_range("2021-01","2026-10",freq="M").astype(str).tolist()
EVAL=[m for m in MONTHS if m>="2025-01"]
START=MONTHS.index("2022-07")
WH="whiskey_all"
ARCHIVE=Path("data/processed/system_study_data_retry/study.duckdb")
SOURCE=Path("data/processed/iowa_liquor.duckdb")


def timed(log,name,fn,category="",mode="computed"):
    t=perf_counter()
    result=fn()
    log.append(dict(step=name,category=category,mode=mode,seconds=perf_counter()-t))
    return result


def archive():
    c=duckdb.connect(config={"threads":4})
    c.execute(f"ATTACH '{ARCHIVE.as_posix()}' AS warmed (READ_ONLY)")
    c.execute(f"ATTACH '{SOURCE.as_posix()}' AS history (READ_ONLY)")
    c.execute("""CREATE VIEW orders AS SELECT ordered_on AS day, left(cast(ordered_on AS varchar),7) AS month,
       category_code code,category_name,item_no,item_name,store_no,pack,bottle_volume_ml,vendor_number vendor,
       sales_bottles net,sales_dollars dollars FROM warmed.historical
       WHERE ordered_on>=DATE '2021-01-04' AND ordered_on<DATE '2026-11-01'""")
    return c


def grouped_source(c):
    c.execute("""CREATE TEMP VIEW classified AS
        SELECT * REPLACE( coalesce(code,'unclassified') AS code) FROM orders
        UNION ALL SELECT * REPLACE('whiskey_all' AS code) FROM orders WHERE starts_with(code,'101')""")


def extract(log,reuse=False):
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    names=("monthly","market","mapping","state_daily")
    if reuse and all((CACHE/(n+".parquet")).exists() for n in names):
        return [timed(log,n,lambda n=n:read_parquet(CACHE/(n+".parquet")),mode="cached") for n in names]
    with archive() as c:
        mapping=timed(log,"raw archive scan and category names",lambda:c.sql("""SELECT year(day) AS year,code,category_name,
             count(*) lines,sum(net) net,count(distinct item_no) skus
             FROM orders GROUP BY ALL ORDER BY 1,2,3""").df())
        grouped_source(c)
        monthly=timed(log,"monthly SKU and same-store amounts",lambda:c.sql("""WITH s AS
            (SELECT code,month,item_no,store_no,sum(net) net,sum(greatest(0,net)) pos,sum(greatest(0,-net)) ret,
              sum(dollars) dollars,count(*) lines FROM classified GROUP BY ALL)
            SELECT code,month,item_no,sum(net) net,sum(pos) pos,sum(ret) ret,sum(dollars) dollars,sum(lines) lines,
                count(store_no) FILTER(WHERE pos>0) stores,max(pos) max_store
            FROM s GROUP BY ALL ORDER BY 1,2,3""").df())
        market=timed(log,"category-month aggregate",lambda:c.sql("""SELECT code,month,count(*) lines, sum(net) net,
            sum(greatest(net,0)) pos,sum(greatest(-net,0)) ret,sum(dollars) dollars,
            count(distinct item_no) skus,count(distinct store_no) stores,
            count(*) FILTER(WHERE item_no IS NULL) unkeyed FROM classified GROUP BY ALL ORDER BY 1,2""").df())
        daily=timed(log,"state daily aggregate",lambda:c.sql("SELECT day,sum(net) state FROM orders GROUP BY day").df())
        for n,frame in zip(names,(monthly,market,mapping,daily),strict=True):
            timed(log,"cache write "+n,lambda:write_parquet(frame,CACHE/(n+".parquet")))
    return monthly,market,mapping,daily


def grids(item):
    keyed=item[item.item_no.notna()]
    ids=pd.Index(sorted(keyed.item_no.unique()))
    def col(k, fill=0):
        return keyed.pivot(index="month",columns="item_no",values=k).reindex(index=MONTHS,columns=ids).fillna(fill).to_numpy()
    return ids,col("net"),col("pos"),col("lines")>0,col("stores")


def full_ranks(q,seen):
    # ID is the deterministic tie break because columns are pre-sorted.
    r=np.full(q.shape,np.nan)
    for j in range(len(q)):
        ii=np.flatnonzero(seen[j])
        order=ii[np.argsort(-q[j,ii],kind="stable")]
        r[j,order]=np.arange(1,len(order)+1)
    return r


def candidates(seen,j,lookback=6):
    return seen[max(0,j-lookback):j].any(axis=0)


def month_features(code,j,ids,q,pos,seen,stores,r,market,state):
    m=MONTHS[j]
    ix=np.flatnonzero(candidates(seen,j))
    h=q[j-12:j,ix]; si=seen[j-12:j,ix]; previous=r[j-1,ix]
    prior=q[j-1,ix]; past=market.loc[MONTHS[:j]]
    s=pd.DataFrame(dict(code=code,month=m,item_no=ids[ix],actual_qty=q[j,ix],actual_rank=r[j,ix],observed=seen[j,ix],
          past_rank=previous,last=prior,mean3=h[-3:].mean(axis=0),mean6=h[-6:].mean(axis=0),
          weighted6=np.average(h[-6:],axis=0,weights=np.arange(1,7)),year=h[0]))
    s["ewm"]=pd.DataFrame(h).ewm(halflife=3,adjust=False).mean().iloc[-1].to_numpy()
    for lag in (1,2,3,6,12):
        s[f"g1_lag{lag}"]=h[-lag];s[f"g1_seen{lag}"]=si[-lag].astype(int)
    for n in (3,6,12):
        s[f"g1_mean{n}"]=h[-n:].mean(axis=0)
        s[f"g1_std{n}"]=h[-n:].std(axis=0)
        s[f"g1_count{n}"]=si[-n:].sum(axis=0)
    scale=np.abs(h[-6:]).mean(axis=0)
    s["g1_growth"]=(s.mean3-s.mean6)/(1+np.abs(s.mean6))
    s["g1_recency"]=np.argmax(si[::-1],axis=0)+1
    s["g1_rank"]=previous
    s["g1_share"]=prior/past.net.iloc[-1] if past.net.iloc[-1]!=0 else np.nan
    s["g1_top_count"]=np.sum(r[:j,ix]<=10,axis=0)
    s["g1_positive"]=pos[j-1,ix]
    s["g1_line_frequency"]=si[-6:].mean(axis=0)
    s["g3_category"]=past.net.iloc[-1];s["g3_state"]=state.iloc[j-1]
    s["g3_growth"]=past.net.iloc[-3:].mean()/past.net.iloc[-6:].mean()-1 if past.net.iloc[-6:].mean()!=0 else np.nan
    tenth=q[j-1,r[j-1]==10]
    s["g3_threshold"]=tenth[0] if len(tenth) else np.nan
    s["g3_threshold_gap"]=prior-s.g3_threshold
    s["g3_hhi"]=np.square(pos[j-1]/pos[j-1].sum()).sum() if pos[j-1].sum() else np.nan
    s["g3_active"]=seen[j-1].sum()
    s["scale_cat"]=past.pos.iloc[-6:].mean()/max(1,seen[j-6:j].sum(axis=1).mean())
    s["g4_sin"]=np.sin(2*np.pi*(pd.Period(m).month-1)/12);s["g4_cos"]=np.cos(2*np.pi*(pd.Period(m).month-1)/12)
    start=pd.Period(m).start_time; stop=(pd.Period(m)+1).start_time
    holidays=USFederalHolidayCalendar().holidays(start,stop-pd.Timedelta(days=1))
    s["g4_workdays"]=np.busday_count(start.date(),stop.date(),holidays=holidays.to_numpy(dtype="datetime64[D]"))
    s["g4_holidays"]=len(holidays)
    s["g5_stores"]=stores[j-1,ix]; s["g5_stores3"]=stores[j-3:j,ix].mean(axis=0)
    s["g5_per_store"]=np.divide(prior,stores[j-1,ix],out=np.full(len(ix),np.nan),where=stores[j-1,ix]>0)
    covered=max(1,j-24)
    changes=np.diff(q[covered:j,ix],axis=0)
    s["mase_scale"]=np.abs(changes).mean(axis=0);s["rmsse_scale"]=np.square(changes).mean(axis=0)
    s["aud_size"]=scale
    return s,ix


def enrich(c,code,panel,state_daily,log,*,write_store_cache=True):
    cond="starts_with(code,'101')" if code==WH else f"code='{code}'"
    base=f"FROM orders WHERE {cond} AND item_no IS NOT NULL"
    store=timed(log,"daily store aggregation",lambda:c.sql(f"""SELECT day,item_no,store_no,sum(net) net,
          sum(greatest(net,0)) positive,sum(greatest(-net,0)) AS "returns",sum(dollars) dollars,count(*) lines,
          count(*) FILTER(WHERE net>0) positive_lines,max(greatest(net,0)) largest_line
          {base} GROUP BY 1,2,3""").df(),code)
    spec=c.sql(f"""SELECT month,item_no,pack,bottle_volume_ml,vendor,item_name,count(*) n,max(day) as last_day
          {base} GROUP BY 1,2,3,4,5,6 ORDER BY month,item_no,n,last_day,pack,bottle_volume_ml,vendor,item_name""").df()
    price=c.sql(f"""SELECT day,item_no,pack,bottle_volume_ml,median(dollars/net) unit
          {base} AND net>0 AND dollars>0 AND isfinite(dollars/net) GROUP BY 1,2,3,4""").df()
    price.day=pd.to_datetime(price.day)
    store.day=pd.to_datetime(store.day)
    d=timed(log,"daily and weekly preparation",lambda:store.groupby(["day","item_no"],as_index=False)[["net","positive","returns","lines"]].sum(),code)
    dates=pd.date_range(FIRST,max(LAST,pd.Period(panel.month.max()).start_time))
    labels=pd.Index(sorted(d.item_no.unique()))
    arrays=[matrix(d,labels,dates,col) for col in ("net","positive","returns","lines")]
    market=state_daily.set_index("day").reindex(dates,fill_value=0)
    market["cat"]=d.groupby("day").net.sum().reindex(dates,fill_value=0).to_numpy()
    pieces=[]
    t=perf_counter()
    for month,f in panel.groupby("month"):
        origin=pd.Period(month)
        fine=stats(origin,f.item_no,labels,dates,arrays,market,store)
        last=spec[spec.month.lt(month)].drop_duplicates("item_no",keep="last")
        g=f.merge(last[["item_no","pack","bottle_volume_ml","vendor","item_name"]],on="item_no",how="left",validate="1:1")
        g["g2_pack"]=g.pack;g["g2_ml"]=g.bottle_volume_ml;g["g2_vendor"]=g.vendor
        z=candidate_prices(origin,g,price)
        g=g.merge(fine,on="item_no",validate="1:1").merge(z[["item_no","price_latest","price_age","price_change"]],on="item_no",validate="1:1")
        g["g7_price"]=g.price_latest;g["g7_age"]=g.price_age;g["g7_change"]=g.price_change
        g["g5_lines"]=g.d_line_count28
        g["g5_intensity"]=np.divide(g.d_positive28,g.d_line_count28,out=np.full(len(g),np.nan),where=g.d_line_count28>0)
        for k in ("new","stopped","repeat","growth"):
            g[f"g5_{k}"]=g[f"s_{k}14"]
        pieces.append(g)
    log.append(dict(step="daily weekly lag features and prior same-spec prices",category=code,mode="computed",seconds=perf_counter()-t))
    if write_store_cache:
        timed(log,"store-day case cache",lambda:write_parquet(store,CACHE/f"store_{code}.parquet"),code)
    return pd.concat(pieces,ignore_index=True)
