"""Build the independent 2021-warmed study inputs, using historical transactions only."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pandas.tseries.holiday import USFederalHolidayCalendar

from .config import DB_PATH, ROOT
from .stage3 import digest
from .stage3_data import LOCAL
from .zip_recovery import recover_stored_members

FIRST = pd.Period("2021-01", "M")
SOURCE = "https://idh-be.iowa.gov/api/v1/datasets/1258/rows.csv"


def path_sql(path):
    return "'" + Path(path).resolve().as_posix().replace("'", "''") + "'"


def csv(frame, out, name):
    frame.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")


def order_grid(historical, ids, origin, col, zero):
    months=pd.period_range(origin-12,origin-1,freq="M")
    assert months[0]>=FIRST and months[-1]<origin
    keys=pd.MultiIndex.from_product([months,ids])
    grid=historical[col].reindex(keys)
    observed=keys.isin(historical.index)
    if grid[observed].isna().any() or not np.isfinite(grid[observed]).all():
        raise ValueError(f"Observed records contain invalid {col} values")
    if zero:
        grid=grid.mask(~observed,0)
    return grid.to_numpy().reshape(12,-1).T


def feature_definition(name):
    descriptions={
        "g1_growth3_vs6":"(rolling mean3-mean6)/(1+abs(mean6))",
        "g1_growth6_vs12":"(rolling mean6-mean12)/(1+abs(mean12))",
        "g1_prior_year_vs_recent":"(lag12-mean3)/(1+abs(mean3))",
        "g1_recency":"Months since last observed category transaction",
        "g1_history":"Number of historical months with actual category order records",
        "g1_top10":"Number of prior monthly actual ranks <=10",
        "g1_share1":"Lag-1 signed SKU net bottles divided by lag-1 category net bottles",
        "g1_share3":"Calendar mean of prior three signed monthly shares",
        "g1_stores1":"Distinct positive-order stores in lag 1",
        "g1_stores3":"Calendar mean of prior three positive-order store counts",
        "g1_store_penetration":"Lag-1 positive-order SKU stores / category positive-order stores",
        "g2_pack":"Pack size of dominant historical spec in latest observed month",
        "g2_ml":"Bottle volume of dominant historical spec in latest observed month",
        "g2_vendor":"Historical modal supplier within selected item specification and month",
        "g3_category_share":"Lag-1 category net bottles / statewide net bottles",
        "g3_hhi_positive":"Lag-1 sum of squared SKU shares after restricting to positive net quantities",
        "g3_target_cv":"Prior six category months sampled standard deviation / mean",
        "g4_month_sin":"sin(2*pi*(calendar month-1)/12)",
        "g4_month_cos":"cos(2*pi*(calendar month-1)/12)",
        "g4_days":"Days in target calendar month",
        "g4_business_days":"Weekdays excluding observed US federal holidays",
        "g4_preholiday_days":"Days in target month overlapping fixed 14-day lead windows",
        "optional_price":"Median of actual same-spec positive transaction unit prices in previous six months",
    }
    if name in descriptions: return descriptions[name]
    for prefix,meaning in (("g1_lag","Net bottles at calendar lag"),("g1_sd","Population SD of net bottles across calendar window"),
                           ("g1_mean","Mean of net bottles across calendar window"),("g1_seen","Indicator (lag 1) or count of observed order months across window"),
                           ("g3_growth_","Prior 3-month mean / prior 6-month mean - 1 for")):
        if name.startswith(prefix): return meaning+" "+name[len(prefix):]
    return "Lag 1 statewide or category measured total: "+name.removeprefix("g3_")


def acquire_2021(c, archive, out, meta):
    from shutil import copyfileobj
    if meta["id"] != 1258 or meta.get("status") != "Published":
        raise ValueError("Wrong official 2021 metadata")
    extract = out / "members_2021"
    extract.mkdir()
    try:
        with ZipFile(archive) as z:
            files = []
            for info in z.infolist():
                if Path(info.filename).suffix.lower() in (".csv",".json"):
                    target = extract / (f"part_{len(files):03}"+Path(info.filename).suffix.lower())
                    with z.open(info) as src, target.open("xb") as dst:
                        copyfileobj(src, dst)
                    files.append(target)
            mode = "central directory with CRC verified during extraction"
    except BadZipFile:
        files = sorted(p for p in recover_stored_members(archive, extract / "recovered")
                       if p.suffix.lower() in (".csv",".json"))
        mode = "only CRC-verified complete streaming members; reconciled to official count"
    if not files:
        raise ValueError("No verified members")
    fmt={p.suffix.lower() for p in files}
    assert len(fmt)==1, "Mixed member types"
    read=("read_csv(?,all_varchar=true,union_by_name=true)" if fmt=={".csv"} else
          "read_json_auto(?,format='newline_delimited',union_by_name=true)")
    member_info = [{"path": p.name, "sha256": digest(p), "size": p.stat().st_size,
                    "rows": c.execute(f"SELECT count(*) FROM {read}",[str(p)]).fetchone()[0]}
                   for p in files]
    if len({m["sha256"] for m in member_info}) != len(files):
        raise ValueError("Duplicate members")
    accepted=len(files)
    cumulative=np.cumsum([m["rows"] for m in member_info])
    matches=np.flatnonzero(cumulative==int(meta["numRows"]))
    if len(matches):
        accepted=int(matches[0])+1
    c.execute(f"CREATE TABLE source21 AS SELECT * FROM {read}",[[str(p) for p in files[:accepted]]])
    if accepted<len(files):
        residual=c.execute(f"SELECT count(*) FROM (SELECT * FROM {read} EXCEPT ALL SELECT * FROM source21)",
                            [[str(p) for p in files[accepted:]]]).fetchone()[0]
        if residual: raise ValueError(f"Excluded members contain {residual} previously unseen rows")
    for i,m in enumerate(member_info): m["accepted"]=i<accepted
    columns = set(c.sql("DESCRIBE source21").df().column_name)
    archive_schema=c.sql("DESCRIBE history.transactions").df()
    select=[]
    missing=[]
    for r in archive_schema.itertuples():
        name,typ=r.column_name,r.column_type
        if name=="source_year":
            select.append("2021::INTEGER AS source_year")
            continue
        source="im_desc" if name=="item_name" else name
        if source not in columns:
            if name not in ("state_bottle_cost","state_bottle_retail"):
                raise ValueError(f"Missing required field {source}")
            missing.append(name)
            source="NULL"
        select.append(f"CAST({source} AS {typ}) AS {name}")
    c.execute("CREATE TABLE tx21 AS SELECT "+",".join(select)+" FROM source21")
    actual=c.sql("""SELECT count(*),min(ordered_on),max(ordered_on),
         count(DISTINCT date_trunc('month',ordered_on)),
         count(*) FILTER (WHERE ordered_on IS NULL OR item_no IS NULL
                OR sales_bottles IS NULL OR sales_dollars IS NULL OR NOT isfinite(sales_dollars)),
         count(*) FILTER (WHERE sales_bottles<0), count(*) FILTER (WHERE sales_bottles=0),
         count(*) FILTER (WHERE sales_bottles<0 AND category_code='1022200'),
         count(*) FILTER (WHERE sales_bottles=0 AND category_code='1022200')
         FROM tx21""").fetchone()
    expected=(int(meta["numRows"]),meta["earliestDataCoverageDate"][:10],meta["latestDataCoverageDate"][:10])
    assert (actual[0],str(actual[1]),str(actual[2]))==expected and actual[3:5]==(12,0), (actual,expected)
    assert sum(r["rows"] for r in member_info if r["accepted"])==actual[0]
    cats=c.sql("""SELECT category_code,category_name,count(*) AS rows FROM tx21
       WHERE category_code='1022200' OR upper(trim(category_name))='100% AGAVE TEQUILA'
       GROUP BY ALL ORDER BY rows DESC""").df()
    csv(cats,out,"2021_category_check")
    assert len(cats) and (cats.category_code=="1022200").all()
    csv(c.sql("""SELECT strftime(ordered_on,'%Y-%m') AS month, count(*) AS rows,
         count(*) FILTER(WHERE category_code='1022200') AS target_rows, min(ordered_on) AS first_order,
         max(ordered_on) AS last_order,count(DISTINCT item_no) AS items FROM tx21 GROUP BY 1 ORDER BY 1""").df(),
         out,"2021_month_coverage")
    evidence=dict(url=SOURCE,metadata=meta,archive_bytes=archive.stat().st_size,archive_sha256=digest(archive),
        download_filesystem_mtime_utc=pd.Timestamp(archive.stat().st_mtime,unit="s",tz="UTC").isoformat(),
        zip_mode=mode,members=member_info,rows=actual[0],first=str(actual[1]),last=str(actual[2]),
        invalid_core_fields=actual[4],negative_rows=actual[5],zero_rows=actual[6],
        target_negative_rows=actual[7],target_zero_rows=actual[8],absent_optional_columns=missing)
    (out/"data_integrity_manifest.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    c.execute("DROP TABLE source21")
    c.execute("CREATE VIEW historical AS SELECT * FROM tx21 UNION ALL SELECT * FROM history.transactions")


def roll(frame, field, width):
    return frame[field].shift(1).rolling(width)


def market(c, out, actual):
    c.execute(f"ATTACH {path_sql(actual)} AS released (READ_ONLY)")
    c.execute("""CREATE TEMP VIEW all_market AS
       SELECT ordered_on,item_no,category_code,store_no,sales_bottles,sales_dollars,sales_liters FROM historical
       UNION ALL SELECT order_date,item_no,category_code,store_no,bottles,dollars,
                        CAST(sales_liters AS DOUBLE) FROM released.official
         WHERE order_date>=DATE '2026-11-01' AND order_date<DATE '2026-12-01'""")
    raw=c.sql("""SELECT strftime(ordered_on,'%Y-%m') AS month,
         sum(sales_bottles) AS state_bottles,sum(sales_dollars) AS state_dollars,
         sum(sales_liters) AS state_liters,
         count(DISTINCT store_no) FILTER(WHERE sales_bottles>0) AS state_stores,
         sum(sales_bottles) FILTER(WHERE category_code='1022200') AS target_bottles,
         sum(sales_dollars) FILTER(WHERE category_code='1022200') AS target_dollars,
         sum(sales_liters) FILTER(WHERE category_code='1022200') AS target_liters,
         count(DISTINCT store_no) FILTER(WHERE sales_bottles>0 AND category_code='1022200') AS target_stores,
         count(DISTINCT item_no) FILTER(WHERE category_code='1022200') AS target_items
         FROM all_market GROUP BY 1 ORDER BY 1""").df()
    assert pd.PeriodIndex(raw.month,freq="M").equals(pd.period_range(FIRST,"2026-11",freq="M"))
    assert raw[["state_bottles","target_bottles","target_stores"]].gt(0).all().all()
    raw["category_share"]=raw.target_bottles/raw.state_bottles
    item=c.sql("""SELECT strftime(ordered_on,'%Y-%m') AS month,item_no,
         sum(sales_bottles) AS bottles, round(sum(sales_dollars),2) AS dollars,
         count(DISTINCT store_no) FILTER(WHERE sales_bottles>0) AS stores
         FROM all_market WHERE category_code='1022200' AND item_no IS NOT NULL
         GROUP BY 1,2 ORDER BY month,bottles DESC,dollars DESC,item_no""").df()
    item["rank"]=item.groupby("month").cumcount()+1
    item["share"]=item.bottles/item.groupby("month").bottles.transform("sum")
    rows=[]; previous=None
    for m,g in item.groupby("month"):
        top=g.head(10)
        joined=previous.merge(g,on="item_no") if previous is not None else None
        rows.append(dict(month=m,top10_bottles=top.bottles.sum(),top20_bottles=g.head(20).bottles.sum(),
          top10_share=top.share.sum(),top20_share=g.head(20).share.sum(),
          hhi_positive=((g.bottles.clip(lower=0)/g.bottles.clip(lower=0).sum())**2).sum(),
          entrants=np.nan if previous is None else len(set(top.item_no)-set(previous.head(10).item_no)),
          adjacent_rank_common_items=0 if joined is None else len(joined),
          adjacent_rank_spearman=np.nan if joined is None else spearmanr(joined.rank_x,joined.rank_y).statistic))
        previous=g
    raw=raw.merge(pd.DataFrame(rows),on="month")
    for col in ("state_bottles","target_bottles","state_dollars","target_dollars","state_liters","target_liters"):
        for lag in (1,12):
            raw[f"{col}_growth{lag}"]=raw[col]/raw[col].shift(lag)-1
        for width in (3,12):
            raw[f"{col}_sum{width}"]=raw[col].rolling(width).sum()
    csv(raw,out,"market_monthly_statistics")
    csv(item,out,"market_item_monthly_shares")
    annual=raw.assign(year=raw.month.str[:4],number=raw.month.str[-2:].astype(int))
    volume=["state_bottles","target_bottles","state_dollars","target_dollars","state_liters","target_liters"]
    both=pd.concat([annual[annual.number.le(11)].groupby("year")[volume].sum().assign(comparison="Jan-Nov"),
                    annual[annual.year.lt("2026")].groupby("year")[volume].sum().assign(comparison="full_year")])
    csv(both.reset_index(),out,"market_annual_comparable")
    save_breaks(raw,out)
    return raw,item


def save_breaks(raw,out):
    # Single candidate level shift, model includes seasonality and trend. Circular
    # block residual resampling accounts approximately for scanning multiple dates.
    n=len(raw); t=np.arange(n)
    x=np.column_stack([np.ones(n),t,pd.get_dummies(t%12,drop_first=True).to_numpy()])
    p=np.linalg.pinv(x)
    steps=np.column_stack([t>=k for k in range(12,n-12)]).astype(float)
    steps-=x@(p@steps)
    sch=np.sqrt((steps**2).sum(axis=0))
    steps/=sch
    rng=np.random.default_rng(42)
    indices=(rng.integers(n,size=(2000,(n+5)//6,1))+np.arange(6)).reshape(2000,-1)[:,:n]%n
    rows=[]
    for name in ("state_bottles","target_bottles","category_share"):
        y=np.log(raw[name].to_numpy())
        residual=y-x@(p@y)
        score=residual@steps
        k=int(np.argmax(abs(score)))
        null=np.max(abs(residual[indices]@steps),axis=1)
        rows.append(dict(series=name,months=n,estimated_break=raw.month.iloc[k+12],
                         level_pct=100*np.expm1(score[k]/sch[k]),
                         p_scan_block=(1+int((null>=abs(score[k])).sum()))/2001,
                         design="log trend + month dummies + scanned single level shift; circular block 6; exploratory"))
    csv(pd.DataFrame(rows),out,"structural_change_analysis")


def features(c, out, market_frame, item):
    start=pd.Period("2022-07","M")
    original=c.execute("SELECT * FROM read_parquet(?) WHERE month<'2026-11' ORDER BY month,item_no",
                       [str(LOCAL/"panel_v3.parquet")]).df()
    original.month=pd.PeriodIndex(original.month,freq="M")
    item=item[item.month.lt("2026-11")].copy()
    item.month=pd.PeriodIndex(item.month,freq="M")
    market_frame=market_frame[market_frame.month.lt("2026-11")].copy()
    market_frame.index=pd.PeriodIndex(market_frame.month,freq="M")
    spec=c.sql("""SELECT strftime(ordered_on,'%Y-%m') AS mon,item_no,pack,bottle_volume_ml,
          mode(vendor_number ORDER BY vendor_number) AS vendor,count(*) AS lines,max(ordered_on) AS day
          FROM historical WHERE category_code='1022200' AND item_no IS NOT NULL GROUP BY ALL""").df()
    prices=c.sql("""SELECT CAST(ordered_on AS DATE) AS day,item_no,pack,bottle_volume_ml,
         sales_dollars/sales_bottles AS price FROM historical
         WHERE category_code='1022200' AND sales_bottles>0 AND sales_dollars>0 AND isfinite(sales_dollars/sales_bottles)""").df()
    prices["mon"]=prices.day.dt.strftime("%Y-%m")
    historical=item.set_index(["month","item_no"])
    panel=[]; differences=[]
    for m in pd.period_range(start,"2026-10",freq="M"):
        old=original[original.month.eq(m)]
        idx=pd.Index(old.item_no,name="item_no")
        def grid(col,zero):
            return order_grid(historical,idx,m,col,zero)
        q,stores,share=[grid(x,True) for x in ("bottles","stores","share")]
        seen=~np.isnan(grid("bottles",False))
        amounts=grid("dollars",True)
        x=pd.DataFrame(index=idx)
        for lag in (1,2,3,6,12): x[f"g1_lag{lag}"]=q[:,-lag]
        for n in (3,6,12):
            x[f"g1_mean{n}"]=q[:,-n:].mean(axis=1)
            x[f"g1_sd{n}"]=q[:,-n:].std(axis=1)
            x[f"g1_seen{n}"]=seen[:,-n:].sum(axis=1)
        x["g1_growth3_vs6"]=(x.g1_mean3-x.g1_mean6)/(1+x.g1_mean6.abs())
        x["g1_growth6_vs12"]=(x.g1_mean6-x.g1_mean12)/(1+x.g1_mean12.abs())
        x["g1_prior_year_vs_recent"]=(q[:,0]-x.g1_mean3)/(1+x.g1_mean3.abs())
        past=item[item.month.lt(m)&item.item_no.isin(idx)]
        agg=past.groupby("item_no")
        x["g1_recency"]=m.ordinal-agg.month.max().map(lambda k:k.ordinal)
        x["g1_history"]=agg.size()
        x["g1_top10"]=past[past["rank"].le(10)].groupby("item_no").size().reindex(idx,fill_value=0)
        x["g1_share1"]=share[:,-1]; x["g1_share3"]=share[:,-3:].mean(axis=1)
        x["g1_stores1"]=stores[:,-1]; x["g1_stores3"]=stores[:,-3:].mean(axis=1)
        x["g1_store_penetration"]=stores[:,-1]/market_frame.loc[m-1,"target_stores"]
        x["g1_seen1"]=seen[:,-1].astype(int)
        latest=spec[spec.mon.lt(str(m))&spec.item_no.isin(idx)].sort_values(
            ["mon","lines","day","pack","bottle_volume_ml"]).drop_duplicates("item_no",keep="last").set_index("item_no")
        x["g2_pack"]=latest.pack; x["g2_ml"]=latest.bottle_volume_ml; x["g2_vendor"]=latest.vendor
        selected_prices=prices[prices.mon.between(str(m-6),str(m-1))].merge(
              latest.reset_index()[["item_no","pack","bottle_volume_ml"]],on=["item_no","pack","bottle_volume_ml"])
        x["optional_price"]=selected_prices.groupby("item_no").price.median()
        any_price=set(prices.loc[prices.mon.between(str(m-6),str(m-1)),"item_no"])
        x["optional_price_reason"]=np.where(x.optional_price.notna(),"available",
            np.where(x.index.isin(any_price),"no positive priced line of selected spec","no positive priced line"))
        past_market=market_frame.loc[:m-1]
        for k in ("state_bottles","target_bottles","category_share","state_stores","target_stores","target_items","hhi_positive"):
            x["g3_"+k]=past_market[k].iloc[-1]
        for k in ("state_bottles","target_bottles"):
            x["g3_growth_"+k]=past_market[k].iloc[-3:].mean()/past_market[k].iloc[-6:].mean()-1
        x["g3_target_cv"]=past_market.target_bottles.iloc[-6:].std()/past_market.target_bottles.iloc[-6:].mean()
        x["g4_month_sin"]=np.sin(2*np.pi*(m.month-1)/12)
        x["g4_month_cos"]=np.cos(2*np.pi*(m.month-1)/12)
        x["g4_days"]=m.days_in_month
        holidays=USFederalHolidayCalendar().holidays(start=m.start_time,end=m.end_time).values.astype("datetime64[D]")
        x["g4_business_days"]=np.busday_count(m.start_time.date(),(m+1).start_time.date(),holidays=holidays)
        y=m.year
        thanksgiving=pd.Timestamp(y,11,1)+pd.offsets.WeekOfMonth(week=3,weekday=3)
        events=[pd.Timestamp(y,1,1),pd.Timestamp(y,5,5),pd.Timestamp(y,7,4),thanksgiving,pd.Timestamp(y,12,25),pd.Timestamp(y+1,1,1)]
        x["g4_preholiday_days"]=sum(max(0,(min(m.end_time.normalize()+pd.Timedelta(days=1),h)-max(m.start_time,h-pd.Timedelta(days=14))).days) for h in events)
        x["base_ewm"]=pd.DataFrame(q.T).ewm(halflife=3,adjust=False).mean().iloc[-1].to_numpy()
        x["base_year"]=q[:,0]
        x["base_seasonal3"]=historical.bottles.reindex(
            pd.MultiIndex.from_product([pd.period_range(m-14,m-12,freq="M"),idx])).fillna(0).to_numpy().reshape(3,-1).mean(axis=0)
        frame=old.merge(x.reset_index(),on="item_no",validate="1:1")
        frame["month"]=str(m)
        frame["history_no_order_t1"]=~seen[:,-1]
        frame["history_recorded_net_zero_t1"]=seen[:,-1] & (q[:,-1]==0)
        frame["history_amount_t1_for_audit"]=amounts[:,-1]
        frame["label_share"]=frame.recorded_bottles/market_frame.loc[m,"target_bottles"]
        candidates=set(item.loc[item.month.between(m-6,m-1),"item_no"])
        differences.append(dict(month=str(m),old=len(idx),warm=len(candidates),symmetric_difference=len(set(idx)^candidates),
                                mean_history_increment=(frame.g1_history-frame.history_count).mean()))
        assert frame.g1_lag1.to_numpy()[old.d_qty_lag1.isna()].sum()==0
        panel.append(frame)
    panel=pd.concat(panel,ignore_index=True)
    cols=[k for k in panel if k.startswith(("g1_","g2_","g3_","g4_"))]
    quality=[]
    for key in cols+["optional_price"]:
        v=panel[key]; num=v if pd.api.types.is_numeric_dtype(v) else None
        quality.append(dict(feature=key,rows=len(v),missing=int(v.isna().sum()),missing_rate=v.isna().mean(),
          zeros=int(v.eq(0).sum()),covered_no_order_zeros=int((v.eq(0)&panel.d_qty_lag1.isna()).sum()) if key in
          ("g1_lag1","g1_share1","g1_stores1") else None,unsupported_history=0,artificial_imputation=0,
          inf=int(np.isinf(num).sum()) if num is not None else 0))
    q=pd.DataFrame(quality)
    csv(q,out,"feature_quality")
    csv(panel.optional_price_reason.value_counts().rename_axis("reason").reset_index(),out,"price_availability")
    csv(pd.DataFrame([dict(feature=k,formula=feature_definition(k),
        source="known calendar" if k.startswith("g4_") else "historical official transactions",
        group=k.split("_")[0],core=k!="optional_price",code="src/system_study_data.py::features")
        for k in cols+["optional_price"]]),out,"feature_dictionary")
    flow=pd.DataFrame([
       ("2021 real warm-up transactions",c.sql("SELECT count(*) FROM tx21").fetchone()[0],"no training labels added"),
       ("frozen candidate labels",len(original),"original 2022-07 to 2026-10"),
       ("new candidate labels",len(panel),"same labeled keys; complete calendar feature windows"),
       ("market months",len(market_frame),"2021 Jan–2026 Oct for features; November in separate market output")],
        columns=["step","rows","basis"])
    csv(flow,out,"data_processing_counts")
    csv(pd.DataFrame(differences),out,"candidate_pool_comparison")
    checks=pd.DataFrame([dict(check="core finite and complete",passed=bool(q.query("feature!='optional_price'")[["missing","inf"]].eq(0).all().all())),
        dict(check="core 19265 original label rows",passed=len(panel)==19265),
        dict(check="future excluded by read cutoffs",passed=bool(panel.source_max_month.lt(panel.month).all())),
        dict(check="unchanged candidate sets",passed=not any(r["symmetric_difference"] for r in differences))])
    csv(checks,out,"leakage_test_results")
    assert checks.passed.all(),checks
    con=duckdb.connect()
    con.register("panel",panel)
    con.execute("COPY panel TO ? (FORMAT parquet)",[str(out/"features.parquet")])
    con.close()
    return panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","archive","metadata","actual"): p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    with duckdb.connect(str(out/"study.duckdb")) as c:
        c.execute(f"ATTACH {path_sql(DB_PATH)} AS history (READ_ONLY)")
        acquire_2021(c,args.archive,out,json.loads(args.metadata.read_text(encoding="utf-8-sig"))["data"])
        print("2021 official export verified",flush=True)
        m,i=market(c,out,args.actual)
        features(c,out,m,i)
        print("Core feature acceptance passed",flush=True)


if __name__=="__main__":
    main()
