"""Point-in-time inputs for the advanced study, through October 2026."""
import numpy as np
import pandas as pd

from . import cross_category_data as cross

CACHE = cross.CACHE.with_name("advanced_forecasting_study")
OUT = cross.OUT.with_name("advanced_forecasting_study")
ORIGIN = "2026-11"
CODES = ("1022200", "1031100", "1031200", "1011200", "1012100")
HISTORY = cross.MONTHS
GEO = ("store_no", "store_name", "store_address", "store_city", "store_zip_code",
       "county_fips_code", "county_name")
FILTER = "ordered_on >= DATE '2021-01-04' AND ordered_on < DATE '2026-11-01'"


def asof_records(con, until):
    con.execute("""CREATE OR REPLACE TEMP VIEW clipped AS
        SELECT *, left(cast(ordered_on AS varchar),7) AS m,
               CASE WHEN regexp_full_match(trim(county_fips_code),'19[0-9]{3}')
                    THEN trim(county_fips_code)
                    WHEN regexp_full_match(trim(county_fips_code),'[0-9]{1,3}')
                    THEN '19'||lpad(trim(county_fips_code),3,'0') END AS fips,
               nullif(upper(trim(store_city)),'') AS city
        FROM warmed.historical WHERE """ + FILTER +
        " AND ordered_on < DATE '" + pd.Period(until).start_time.date().isoformat() + "'")


def field_audit(con):
    parts = []
    for field in GEO:
        clean = f"nullif(trim({field}),'')"
        stats = con.sql(f"""SELECT year(ordered_on) AS year, count(*) AS rows,
            count(*)-count({clean}) missing,count(distinct {clean}) distinct_values
            FROM clipped GROUP BY 1 ORDER BY 1""").df()
        changes = con.sql(f"""SELECT year(ordered_on) AS year,count(*) changed_stores FROM
            (SELECT ordered_on,store_no,{clean} val FROM clipped WHERE store_no IS NOT NULL)
            WHERE val IS NOT NULL GROUP BY 1,store_no HAVING count(distinct val)>1""").df()
        stats["stores_with_multiple_values"] = stats.year.map(changes.year.value_counts()).fillna(0).astype(int)
        stats["field"] = field
        stats["missing_rate"] = stats.missing/stats.rows
        parts.append(stats)
    return pd.concat(parts, ignore_index=True)


def aggregate(con, code):
    params = [code]
    store = con.execute("""WITH sm AS (
      SELECT m,store_no,sum(greatest(sales_bottles,0)) volume,count(*) frequency,
             count(distinct item_no) assortment FROM clipped GROUP BY ALL),
    profile AS (
      SELECT *,sum(volume) OVER h prior_volume,sum(frequency) OVER h prior_frequency,
        avg(assortment) OVER h prior_assortment,stddev_pop(volume) OVER h prior_volatility
      FROM sm WINDOW h AS (PARTITION BY store_no ORDER BY cast(m||'-01' AS date)
        RANGE BETWEEN INTERVAL '6 months' PRECEDING AND INTERVAL '1 month' PRECEDING))
    SELECT t.m,t.item_no,t.store_no,t.fips,t.city,t.vendor_number,t.pack,t.bottle_volume_ml,
      sum(t.sales_bottles) net,sum(greatest(t.sales_bottles,0)) pos,count(*) AS lines,
      max(greatest(t.sales_bottles,0)) peak,max(prior_volume) prior_volume,
      max(prior_frequency) prior_frequency,max(prior_assortment) prior_assortment,
      max(prior_volatility) prior_volatility
    FROM clipped t LEFT JOIN profile p USING (m,store_no)
    WHERE t.category_code=? AND t.item_no IS NOT NULL GROUP BY ALL""", params).df()
    price = con.execute("""SELECT m,item_no,pack,bottle_volume_ml,
      median(sales_dollars/sales_bottles) AS unit,max(ordered_on) AS last_day,
      count(*) AS price_rows,
      count(*) FILTER(WHERE abs(state_bottle_retail-sales_dollars/sales_bottles)<=.02) AS matches_retail
      FROM clipped WHERE category_code=? AND sales_bottles>0 AND sales_dollars>0
        AND isfinite(sales_dollars/sales_bottles)
        AND pack>0 AND bottle_volume_ml>0 GROUP BY ALL""", params).df()
    return store, price


def prepare_geo(store, population):
    store = store.copy()
    store['pop'] = store.fips.map(population)
    store['weighted_pop'] = store.pos * store['pop']
    store['known_pop_pos'] = store.pos.where(store['pop'].notna())
    columns = ("county_count","city_count","county_hhi","geo_share","market_growth",
               "new_county","lost_county","county_repeat","avg_county_rank",
               "county_continuity3","county_yoy")
    regions, shops, peer = {}, {}, {}
    masses = store.groupby(["m","fips"]).pos.sum()
    prior_counties = {}
    for month, block in store.groupby("m", sort=True):
        by_sku = block.loc[block.pos.gt(0)].groupby("item_no", sort=False)
        s = by_sku.agg(city_count=("city","nunique"),pos=("pos","sum"),
                       population=("weighted_pop","sum"),covered=("known_pop_pos","sum"))
        county = block[block.fips.notna()].groupby(["item_no","fips"],as_index=False).pos.sum()
        county = county[county.pos.gt(0)].sort_values(["fips","pos","item_no"],ascending=[True,False,True])
        county['county_rank'] = county.groupby('fips').cumcount()+1
        county['mass'] = county.fips.map(masses.loc[month]) if month in masses.index else np.nan
        county['local_share'] = county.pos/county.mass.replace(0,np.nan)
        for lag in (1,12):
            stamp = str(pd.Period(month)-lag)
            old = county.fips.map(masses.loc[stamp]) if stamp in masses.index else np.nan
            county[f'growth{lag}'] = (county.mass-old)/(1+old)
        summed = county.groupby('item_no').pos.transform('sum')
        county['sq'] = (county.pos/summed)**2
        g = county.groupby("item_no").agg(county_count=("fips","nunique"),county_hhi=("sq","sum"),
            geo_share=("local_share","mean"),market_growth=("growth1","mean"),
            avg_county_rank=("county_rank","mean"),county_yoy=("growth12","mean"))
        now = county.groupby('item_no').fips.agg(set).to_dict()
        old = prior_counties.get(str(pd.Period(month)-1),{})
        for sku in set(now)|set(old):
            prev = old.get(sku,set())
            current = now.get(sku,set())
            overlap = len(current & prev)
            older = set().union(*(prior_counties.get(str(pd.Period(month)-k),{}).get(sku,set()) for k in (1,2,3)))
            g.loc[sku,["new_county","lost_county","county_repeat","county_continuity3"]] = (
              len(current-prev),len(prev-current),overlap/len(current) if current else np.nan,
              len(current & older)/len(current) if current else np.nan)
        prior_counties[month] = now
        g = g.join(s[['city_count','population','covered']],how='outer')
        for key in columns:
            if key not in g:
                g[key] = np.nan
        g['ext_population'] = g.population/g.covered.replace(0,np.nan)
        regions[month] = g[[*columns,'ext_population']]
        agg = block.dropna(subset=['store_no']).groupby(['item_no','store_no'],as_index=False).agg(
            pos=('pos','sum'),lines=('lines','sum'),peak=('peak','max'),
            volume=('prior_volume','max'),frequency=('prior_frequency','max'),
            assortment=('prior_assortment','max'),volatility=('prior_volatility','max'))
        agg = agg[agg.pos.gt(0)]
        known = agg.drop_duplicates('store_no').volume.dropna()
        large = known.quantile(.9) if len(known) else np.inf
        agg['big'] = agg.pos.where(agg.volume.ge(large),0)
        agg['new'] = agg.pos.where(agg.volume.isna(),0)
        ss = agg.groupby('item_no').agg(positive=('pos','sum'),big=('big','sum'),new=('new','sum'),
            store_size=('volume','mean'),store_frequency=('frequency','mean'),
            store_assortment=('assortment','mean'),store_volatility=('volatility','mean'),
            largest_store=('pos','max'),largest_line=('peak','max'),order_lines=('lines','sum'))
        for key in ('big','new','largest_store','largest_line'):
            ss[key] /= ss.positive
        ss['purchase_intensity'] = ss.positive/ss.order_lines
        shops[month] = ss.drop(columns='positive')
        peers = block.groupby(['item_no','vendor_number','pack','bottle_volume_ml'],as_index=False).pos.sum()
        peers = peers.sort_values(['pos','vendor_number','pack','bottle_volume_ml']).drop_duplicates('item_no',keep='last')
        v = peers.groupby('vendor_number').pos.transform('sum')
        k = peers.groupby(['pack','bottle_volume_ml']).pos.transform('sum')
        peers['vendor_other'] = v-peers.pos
        peers['spec_other'] = k-peers.pos
        peers['vendor_frac'] = peers.pos/v.replace(0,np.nan)
        peers['spec_frac'] = peers.pos/k.replace(0,np.nan)
        counts = agg.groupby('store_no').item_no.nunique()
        agg['other_skus'] = agg.store_no.map(counts)-1
        peer[month] = peers.set_index('item_no')[['vendor_other','spec_other','vendor_frac','spec_frac']].join(
            agg.groupby('item_no').other_skus.mean().rename('co_store_skus'),how='outer')
    return regions, shops, peer


def rank_state(q, seen, raw):
    active = seen.sum(axis=1)
    known = np.cumsum(seen,axis=0)>0
    filled = np.where(seen,raw,np.where(known,active[:,None]+1,np.nan))
    fraction = (filled-1)/np.maximum(active[:,None],1)
    # Preserve post-entry natural zeros, with an explicit unknown mask before entry.
    return filled,fraction,np.where(known,q,np.nan)


def history_features(frame, j, idx, rank, percentile, q, seen, price):
    frame = frame.copy()
    frame['rank_raw'] = rank[j-1,idx]
    frame['rank_percentile'] = percentile[j-1,idx]
    frame['rank_no_orders'] = (~seen[j-1,idx]).astype(int)
    frame['rank_change'] = rank[j-2,idx]-rank[j-1,idx]
    for w in (3,6,12):
        h = pd.DataFrame(rank[j-w:j,idx])
        frame[f'rank_mean{w}'] = h.mean().to_numpy()
        frame[f'rank_pctmean{w}'] = pd.DataFrame(percentile[j-w:j,idx]).mean().to_numpy()
    h = pd.DataFrame(rank[j-12:j,idx])
    frame['rank_median12'] = h.median().to_numpy()
    frame['rank_sd12'] = h.std(ddof=0).to_numpy()
    for k in range(1,25):
        frame[f'seq{k}'] = q[j-k,idx] if j>=k else np.nan
    for k in range(1,13):
        frame[f'seen{k}'] = seen[j-k,idx].astype(int)
    for sku,spec in frame.groupby(['item_no','pack','bottle_volume_ml'],dropna=True):
        item,pack,ml=sku
        old=price.get((item,pack,ml))
        if old is None:
            continue
        month=frame.month.iloc[0]
        old=old[old.m.lt(month)]
        if old.empty:
            continue
        i=spec.index[0]
        frame.loc[i,'new_price_latest']=old.unit.iloc[-1]
        frame.loc[i,'new_price_age']=(pd.Period(month).start_time-old.last_day.iloc[-1]).days
        for w in (3,6,12):
            z=old[old.m.ge(str(pd.Period(month)-w))]
            if not z.empty:
                frame.loc[i,f'new_price_mean{w}']=z.unit.mean()
                if w==12:
                    frame.loc[i,'new_price_median']=z.unit.median()
                    age=np.array([pd.Period(month).ordinal-pd.Period(x).ordinal for x in z.m])
                    frame.loc[i,'new_price_weighted']=np.average(z.unit,weights=2.**(-age/3))
        if len(old)>=2:
            frame.loc[i,'new_price_change']=old.unit.iloc[-1]/old.unit.iloc[-2]-1
    return frame


def build():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    monthly,market,_,state_daily = cross.extract([],reuse=True)
    state = market[market.code.ne(cross.WH)].groupby('month').net.sum().reindex(HISTORY)
    population_file=OUT/'iowa_2020_census_counties.csv'
    population={} if not population_file.exists() else pd.read_csv(population_file,dtype={'fips':str}).set_index('fips').population.to_dict()
    with cross.archive() as con:
        asof_records(con,ORIGIN)
        if not (OUT/'regional_feature_audit.csv').exists():
            field_audit(con).to_csv(OUT/'regional_feature_audit.csv',index=False)
        for code in CODES:
            dest=CACHE/f'panel_{code}.parquet'
            if dest.exists():
                continue
            item=monthly[monthly.code.eq(code)]
            ids,q,pos,seen,shops=cross.grids(item)
            raw=cross.full_ranks(q,seen)
            rank,pct,seq=rank_state(q,seen,raw)
            history=cross.read_parquet(cross.CACHE/f'panel_{code}.parquet')
            extend=lambda a,fill: np.vstack((a,np.full((1,a.shape[1]),fill,dtype=a.dtype)))
            totals=market[market.code.eq(code)].set_index('month').reindex(HISTORY)
            months=cross.MONTHS
            try:
                cross.MONTHS=[*months,ORIGIN]
                nxt,ix=cross.month_features(code,len(months),ids,extend(q,0),extend(pos,0),
                    extend(seen,False),extend(shops,0),extend(raw,np.nan),totals,state)
                nxt=cross.enrich(con,code,nxt,state_daily,[],write_store_cache=False)
            finally:
                cross.MONTHS=months
            nxt[['actual_qty','actual_rank','observed']]=np.nan
            combined=pd.concat([history,nxt],ignore_index=True)
            st,price=aggregate(con,code)
            regs,stores,peers=prepare_geo(st,population)
            price_dict={k:v.sort_values('m') for k,v in price.groupby(['item_no','pack','bottle_volume_ml'])}
            price.groupby('m',as_index=False)[['price_rows','matches_retail']].sum().assign(code=code).to_csv(OUT/f'price_audit_{code}.csv',index=False)
            blocks=[]
            for m,f in combined.groupby('month',sort=True):
                j=([*HISTORY,ORIGIN]).index(m)
                indexes=ids.get_indexer(f.item_no)
                updated=history_features(f,j,indexes,rank,pct,seq,seen,price_dict)
                prev=str(pd.Period(m)-1)
                for table,prefix in ((regs,'region_'),(stores,'store_'),(peers,'peer_')):
                    updated=updated.join(table[prev].add_prefix(prefix),on='item_no',validate='many_to_one')
                blocks.append(updated)
            cross.write_parquet(pd.concat(blocks,ignore_index=True),dest)
            print(code,len(combined),len(nxt),flush=True)


if __name__=="__main__":
    build()
