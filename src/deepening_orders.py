"""Read-only order evidence, entrant histories, and candidate features."""
import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import DB_PATH
from .system_study_data import csv, path_sql

MONTH="month"
BASE_START=pd.Period("2021-01",freq="M")
STORE_RULES={
    "store_lag1":"Positive-purchase distinct stores, previous month",
    "store_lag2":"Positive-purchase distinct stores, 2 months before",
    "store_change":"Previous month distinct stores minus 2 months before",
    "store_average3":"Mean monthly distinct stores in prior 3 complete months",
    "store_average6":"Mean monthly distinct stores in prior 6 complete months",
    "store_avg_change":"Prior 3-month store average less prior 6-month average",
    "store_recent_new":"Stores observed in prior 3 months but not prior months 4-6",
    "store_recent_stopped":"Stores observed months 4-6 but not in prior 3 months",
    "store_recent_repeat":"Stores observed across both 3-month windows",
    "store_recent_union":"Distinct stores purchasing in prior 3 months",
    "store_consecutive":"Store-set intersection of months t-1 and t-2",
    "store_all_three":"Stores with a positive purchase in each of t-1, t-2, t-3",
    "store_overlap":"Jaccard of consecutive months; zero state if both sets empty",
    "store_overlap_defined":"Union of previous two store sets is nonempty",
    "store_category_coverage":"Previous SKU stores / positive category stores",
}
INTENSITY_RULES={
    "int_defined":"Previous month had identified stores and positive purchases",
    "int_positive":"Previous month positive bottles; natural zero with no orders",
    "int_each":"Previous month mean positive bottles per purchasing store; zero state if undefined",
    "int_median":"Previous month median purchasing-store positive bottles; zero state if undefined",
    "int_sd":"Previous month population SD across purchasing stores; zero state if undefined",
    "int_top_one":"Largest store share; zero state when undefined",
    "int_top_five":"Five largest stores share; zero state when undefined",
    "int_hhi":"Previous month sum of squared positive store shares; zero state if undefined",
    "int_hhi_change":"Prior 3 minus 6 month average HHI, only months with defined HHI; zero state if neither window has a value",
    "int_hhi_change_defined":"There is at least one month with defined HHI in prior three months",
    "int_large_share":"Previous month share of positive bottles from order lines of at least 24 bottles; zero state if no orders",
    "int_line_defined":"Previous month had positive order lines",
    "int_order_average":"Previous month mean positive bottles per positive order line; zero state if no orders",
    "int_lines":"Previous month positive order-line count",
}
THRESHOLD_RULES={
    "th_distance":"Lag 1 signed net bottles minus full-category lag 1 rank-10 bottles",
    "th_ratio":"Lag 1 signed net bottles / full-category lag 1 rank-10 bottles",
    "th_distance3":"Mean three calendar-month quantity less mean three rank-10 thresholds",
    "th_share_gap":"Lag 1 signed category share less rank-10 category share",
    "th_near3":"Count in prior 3 months purchasing at least 80% of the full-category rank-10 volume",
    "th_top15":"Count true full-category ranks 1-15 in previous six months",
    "th_top20":"Count true full-category ranks 1-20 in previous six months",
    "th_growth_gap":"Signed quantity change from t-2 to t-1 less nonnegative t-2 shortfall to rank 10",
    "th_relative_store":"SKU store change divided by prior category stores less category fractional change",
    "state_last_top":"Historical last-month full-category Top 10 indicator",
    "state_recent":"First observed category order occurred within previous 3 months",
    "state_return":"Was Top 10 before last month; outside Top 10 last month",
    "state_prior_top6":"Number of Top 10 months in prior six months",
}


def read_history(con, archive, actual):
    con.execute(f"ATTACH {path_sql(archive)} AS warmed (READ_ONLY)")
    con.execute(f"ATTACH {path_sql(DB_PATH)} AS history (READ_ONLY)")
    con.execute(f"ATTACH {path_sql(actual)} AS released (READ_ONLY)")
    con.execute("""CREATE TEMP VIEW target_orders AS
        SELECT CAST(ordered_on AS DATE) AS order_day,item_no,item_name,store_no,county_fips_code,
               sales_bottles AS bottles,sales_dollars AS dollars,pack,bottle_volume_ml,vendor_number
        FROM warmed.historical
        WHERE category_code='1022200' AND ordered_on<'2026-11-01'
        UNION ALL SELECT order_date,item_no,im_desc,store_no,county_fips_code,bottles,dollars,
                        CAST(pack AS INTEGER),CAST(bottle_volume_ml AS INTEGER),vendor_number
        FROM released.official WHERE category_code='1022200'
            AND order_date>=DATE '2026-11-01' AND order_date<DATE '2026-12-01'""")
    rows=con.sql("""SELECT strftime(order_day,'%Y-%m') AS month,item_no,
        mode(item_name ORDER BY item_name) AS item_name,sum(bottles) AS qty,round(sum(dollars),2) AS net_dollars,
        sum(bottles) FILTER(WHERE bottles>0) AS positive, count(*) FILTER(WHERE bottles>0) AS line_count,
        max(bottles) FILTER(WHERE bottles>0) AS max_line,
        sum(bottles) FILTER(WHERE bottles>=24) AS large_bottles,
        count(DISTINCT county_fips_code) FILTER(WHERE bottles>0 AND nullif(trim(county_fips_code),'') IS NOT NULL) AS county_count,
        count(*) FILTER(WHERE bottles>0 AND nullif(trim(county_fips_code),'') IS NULL) AS missing_county,
        count(*) AS order_count
        FROM target_orders WHERE item_no IS NOT NULL
        GROUP BY 1,2 ORDER BY month,qty DESC,net_dollars DESC,item_no""").df()
    stores=con.sql("""SELECT strftime(order_day,'%Y-%m') AS month,item_no,store_no,sum(bottles) AS bottles
        FROM target_orders WHERE bottles>0 AND nullif(trim(store_no),'') IS NOT NULL
        AND item_no IS NOT NULL GROUP BY 1,2,3""").df()
    top_lines=con.sql("""SELECT strftime(order_day,'%Y-%m') AS month,item_no,store_no,order_day,bottles
        FROM target_orders WHERE bottles>0 AND item_no IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY strftime(order_day,'%Y-%m'),item_no
                      ORDER BY bottles DESC,order_day,store_no)=1""").df()
    rows["rank"]=rows.groupby("month").cumcount()+1
    rows["share"]=rows.qty/rows.groupby("month").qty.transform("sum")
    for field in ("positive","max_line","large_bottles"):
        # The SQL conditional sum is empty exactly when no qualifying positive lines exist.
        rows[field]=rows[field].fillna(0)
    return rows,stores,top_lines


def history_tables(rows, stores):
    index={(pd.Period(r.month,"M"),r.item_no):r for r in rows.itertuples()}
    by_store={}
    for (m,sku),items in stores.groupby(["month","item_no"],sort=False):
        by_store[pd.Period(m,"M"),sku]=dict(zip(items.store_no,items.bottles,strict=True))
    category=stores.groupby("month").store_no.nunique()
    first={sku:pd.Period(m,"M") for sku,m in rows.groupby("item_no").month.min().items()}
    previous_top={sku:set(pd.PeriodIndex(h.month,freq="M")) for sku,h in rows[rows["rank"].le(10)].groupby("item_no")}
    thresholds={pd.Period(r.month,"M"):(r.qty,r.share) for r in rows[rows["rank"].eq(10)].itertuples()}
    assert all(q>0 for q,_ in thresholds.values()) and category.gt(0).all()
    return index,by_store,category,first,previous_top,thresholds


def values_for(origin, sku, tables):
    index,by_store,category,first,previous_top,thresholds=tables
    assert origin-6>=BASE_START
    months=[origin-i for i in range(1,7)]
    rows=[index.get((m,sku)) for m in months]
    state=[by_store.get((m,sku),{}) for m in months]
    ss=[set(i) for i in state]
    counts=np.array([len(s) for s in ss])
    prev3=set.union(*ss[:3]); old3=set.union(*ss[3:])
    union=ss[0]|ss[1]
    quantity=np.array([r.qty if r else 0 for r in rows])
    places=np.array([r.rank if r else np.inf for r in rows])
    caps=np.array([thresholds[m][0] for m in months])
    prev_cat=category.loc[str(months[0])]
    prev2_cat=category.loc[str(months[1])]
    shares=np.sort(np.array(list(state[0].values()),dtype=float))[::-1]
    hhi=[sum((v/sum(d.values()))**2 for v in d.values()) for d in state if d]
    hhi3=[sum((v/sum(d.values()))**2 for v in d.values()) for d in state[:3] if d]
    r=rows[0]
    v=dict(store_lag1=counts[0],store_lag2=counts[1],store_change=counts[0]-counts[1],
        store_average3=counts[:3].mean(),store_average6=counts.mean(),
        store_avg_change=counts[:3].mean()-counts.mean(),store_recent_new=len(prev3-old3),
        store_recent_stopped=len(old3-prev3),store_recent_repeat=len(prev3&old3),store_recent_union=len(prev3),
        store_consecutive=len(ss[0]&ss[1]),store_all_three=len(ss[0]&ss[1]&ss[2]),
        store_overlap=len(ss[0]&ss[1])/len(union) if union else 0,store_overlap_defined=int(bool(union)),
        store_category_coverage=counts[0]/prev_cat,int_defined=int(bool(len(shares))),
        int_positive=r.positive if r else 0,int_each=shares.mean() if len(shares) else 0,
        int_median=np.median(shares) if len(shares) else 0,int_sd=shares.std() if len(shares) else 0,
        int_top_one=shares[0]/shares.sum() if len(shares) else 0,
        int_top_five=shares[:5].sum()/shares.sum() if len(shares) else 0,
        int_hhi=(shares**2).sum()/shares.sum()**2 if len(shares) else 0,
        int_hhi_change=np.mean(hhi3)-np.mean(hhi) if hhi3 else 0,
        int_hhi_change_defined=int(bool(hhi3)),int_large_share=r.large_bottles/r.positive if r and r.positive else 0,
        int_line_defined=int(bool(r and r.line_count)),
        int_order_average=r.positive/r.line_count if r and r.line_count else 0,int_lines=r.line_count if r else 0,
        th_distance=quantity[0]-caps[0],th_ratio=quantity[0]/caps[0],
        th_distance3=(quantity[:3]-caps[:3]).mean(),th_share_gap=(r.share if r else 0)-thresholds[months[0]][1],
        th_near3=int((quantity[:3]>=.8*caps[:3]).sum()),th_top15=int((places<=15).sum()),th_top20=int((places<=20).sum()),
        th_growth_gap=quantity[0]-quantity[1]-max(0,caps[1]-quantity[1]),
        th_relative_store=(counts[0]-counts[1]-(prev_cat-prev2_cat))/prev2_cat,
        state_last_top=int(places[0]<=10),state_recent=int(sku in first and 0<origin.ordinal-first[sku].ordinal<=3),
        state_return=int(places[0]>10 and any(m<origin-1 for m in previous_top.get(sku,set()))),
        state_prior_top6=int((places<=10).sum()))
    return v


def cases(rows, tables, top_lines):
    idx,store,_,first,prior,threshold=tables
    max_line=top_lines.set_index(["month","item_no"])
    results=[]
    for r in rows[rows["rank"].le(10)&rows.month.ge("2022-01")].itertuples():
        m=pd.Period(r.month,"M")
        prev=idx.get((m-1,r.item_no))
        kind="retained" if prev and prev.rank<=10 else "entrant"
        before=first[r.item_no]
        if kind=="retained": typ="retained"
        elif m.ordinal-before.ordinal<=3: typ="first observed in past three months or current month"
        elif any(k<m-1 for k in prior.get(r.item_no,set())): typ="past Top 10 return"
        elif prev and 11<=prev.rank<=20: typ="from ranks 11–20"
        else: typ="from below rank 20 or unranked"
        now=store.get((m,r.item_no),{})
        old=store.get((m-1,r.item_no),{})
        dominant=max(now,key=now.get) if now else ""
        line=max_line.loc[(r.month,r.item_no)] if (r.month,r.item_no) in max_line.index else None
        row=dict(month=r.month,item_no=r.item_no,item_name=r.item_name,kind=kind,entrant_type=typ,
                 first_observed=str(before),first_observed_this_month=before==m,rank=r.rank,qty=r.qty,
                 stores=len(now),new_stores=len(set(now)-set(old)),lost_stores=len(set(old)-set(now)),
                 top_store=dominant,top_store_bottles=now.get(dominant,0),top_store_share=max(now.values())/sum(now.values()) if now else np.nan,
                 top_line_store=line.store_no if line is not None else "",top_line_day=line.order_day if line is not None else "",
                 max_order_bottles=r.max_line,max_order_share=r.max_line/r.positive if r.positive else np.nan,
                 concentrated_order=r.max_line>=.25*r.positive if r.positive else False,
                 county_count=r.county_count,positive_lines_missing_county=r.missing_county)
        for k in (1,2,3,6):
            t=m-k
            h=idx.get((t,r.item_no))
            st=store.get((t,r.item_no),{})
            b=h.qty if h else 0
            row.update({f"qty_{k}":b,f"gain_vs_{k}":r.qty-b,f"rank_{k}":h.rank if h else np.nan,
                f"share_{k}":h.share if h else 0,f"stores_{k}":len(st),f"store_gain_vs_{k}":len(now)-len(st),
                f"order_avg_{k}":h.positive/h.line_count if h and h.line_count else np.nan,
                f"store_hhi_{k}":sum((v/sum(st.values()))**2 for v in st.values()) if st else np.nan,
                f"gap_{k}":b-threshold[t][0]})
        results.append(row)
    return pd.DataFrame(results)


def describe_structure(rows, profile, out):
    x=rows[rows["rank"].isin([10,11,15,20])].pivot(index="month",columns="rank",values="qty")
    x.columns=["bottles_at_"+str(k) for k in x.columns]
    x=x.reset_index()
    x["rank10_11_gap"]=x.bottles_at_10-x.bottles_at_11
    x["rank10_11_relative_gap"]=x.rank10_11_gap/x.bottles_at_10
    x["calendar_month"]=x.month.str[-2:]
    csv(x,out,"competitive_threshold_monthly")
    seasonal=x.groupby("calendar_month").agg(months=("month","size"),median_threshold=("bottles_at_10","median"),
        median_10_11_gap=("rank10_11_gap","median"),median_relative_gap=("rank10_11_relative_gap","median"))
    csv(seasonal.reset_index(),out,"competitive_threshold_seasonality")
    geo=profile.groupby("kind").agg(rows=("kind","size"),median_counties=("county_count","median"),
                                  lines_missing_county=("positive_lines_missing_county","sum"))
    csv(geo.reset_index(),out,"geographic_description")


def build(args):
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    with duckdb.connect() as c:
        rows,stores,lines=read_history(c,args.archive,args.actual)
        panel=c.execute("SELECT * FROM read_parquet(?) ORDER BY month,item_no",[str(args.features)]).df()
    tables=history_tables(rows,stores)
    truth=rows[rows["rank"].le(20)].copy()
    csv(truth,out,"full_category_top20")
    prof=cases(rows,tables,lines)
    csv(prof,out,"entrant_case_analysis")
    describe_structure(rows,prof,out)
    entry=prof[prof.kind.eq("entrant")]
    csv(entry.groupby("entrant_type").agg(slots=("item_no","size"),distinct_items=("item_no","nunique"),
              first_seen_this_month=("first_observed_this_month","sum"),median_bottles_gain=("gain_vs_1","median"),
              median_store_gain=("store_gain_vs_1","median"),median_new_stores=("new_stores","median"),
              concentrated_single_line=("concentrated_order","sum")).reset_index(),out,"entrant_type_summary")
    full=rows[["month","item_no","rank","qty","share"]]
    csv(full,out,"full_category_item_ranks")
    ext=pd.DataFrame([values_for(pd.Period(r.month,"M"),r.item_no,tables) for r in panel.itertuples()])
    assert np.isfinite(ext.to_numpy()).all()
    assert ext.store_lag1.eq(panel.g1_stores1).all()
    csv(pd.DataFrame([dict(feature=k,definition=v) for k,v in (STORE_RULES|INTENSITY_RULES).items()]),
        out,"store_feature_dictionary")
    csv(pd.DataFrame([dict(feature=k,definition=v) for k,v in THRESHOLD_RULES.items()]),out,"threshold_feature_dictionary")
    flags={**{k:"int_defined" for k in ("int_each","int_median","int_sd","int_top_one","int_top_five","int_hhi")},
           "int_hhi_change":"int_hhi_change_defined","int_order_average":"int_line_defined",
           "int_large_share":"int_line_defined","store_overlap":"store_overlap_defined"}
    csv(pd.DataFrame([dict(feature=col,rows=len(ext),missing=int(ext[col].isna().sum()),
        zeros=int(ext[col].eq(0).sum()),undefined_state=int(ext[flags[col]].eq(0).sum()) if col in flags else 0,
        artificial_numeric_imputations=0) for col in ext]),out,"extended_feature_quality")
    with duckdb.connect() as c:
        c.register("panel",pd.concat([panel,ext],axis=1))
        c.execute("COPY panel TO ? (FORMAT parquet)",[str(args.cache)])
    print(f"{len(panel)} unchanged candidate rows; {len(ext.columns)} new store/threshold/state columns; {len(entry)} entrants",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","actual","features","output","cache"):
        p.add_argument("--"+n,type=Path,required=True)
    args=p.parse_args()
    build(args)


if __name__=="__main__":
    main()
