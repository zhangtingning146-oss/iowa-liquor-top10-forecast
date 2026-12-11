"""Statewide screening, preregistered category selection and zero audits."""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .cross_category_data import (OUT,CACHE,MONTHS,EVAL,START,WH,archive,extract,timed,grids,full_ranks,
    candidates,month_features,enrich,write_parquet)

BASE=("last","mean3","mean6","weighted6","ewm","year")


def score(ids,values,true,previous,n):
    order=np.lexsort((ids,-values))
    order=order[:min(20,len(order))]
    best=ids[order]
    y={sku:i+1 for i,sku in enumerate(true[:10])}
    top=set(best[:10]); ts=set(y); old=set(previous[:10])
    entry=ts-old; retain=ts&old; exit_=old-ts
    gains=np.array([11-y[x] if x in y else 0 for x in best[:10]])
    dcg=np.dot(gains,1/np.log2(np.arange(2,2+len(gains))))
    d=np.dot(np.arange(10,0,-1),1/np.log2(np.arange(2,12)))
    return dict(precision=len(top&ts)/10,ndcg=dcg/d,exact=sum(y.get(k)==i for i,k in enumerate(best[:10],1))/10,
        entrants=len(entry),entrant_hits=len(top&entry),retained=len(retain),retained_hits=len(top&retain),
        exits=len(exit_),exit_hits=len(exit_-top),top20_hits=len(set(best)&set(true[:20])),
        top20_top10_hits=len(set(best)&ts),candidate_hits=len(set(ids)&ts),candidates=n)


def ranks(r,ids,j):
    idx=np.flatnonzero(np.isfinite(r[j]))
    return ids[idx[np.argsort(r[j,idx])]].tolist()


def save(df,name):
    pd.DataFrame(df).to_csv(OUT/(name+".csv"),index=False)


def baseline(ids,q,present,r,code,j):
    ix=candidates(present,j)
    h=q[j-12:j,ix]
    values=(h[-1],h[-3:].mean(axis=0),h[-6:].mean(axis=0),np.average(h[-6:],axis=0,weights=np.arange(1,7)),
        pd.DataFrame(h).ewm(halflife=3,adjust=False).mean().iloc[-1].to_numpy(),h[0])
    truth=ranks(r,ids,j); previous=ranks(r,ids,j-1)
    return [dict(code=code,month=MONTHS[j],model=m,**score(ids[ix].to_numpy(),v,truth,previous,ix.sum()))
            for m,v in zip(BASE,values,strict=True)]


def screen(monthly,market,mapping):
    state=market[market.code.ne(WH)].groupby("month")[["net","pos","dollars","lines"]].sum()
    summaries=[]; structure=[]; annual=[]; base=[]; eligible=[]
    for code,item in monthly.groupby("code"):
        ids,q,pos,seen,stores=grids(item)
        r=full_ranks(q,seen)
        totals=market[market.code.eq(code)].set_index("month").reindex(MONTHS,fill_value=0)
        start=len(MONTHS)-12
        period=totals[totals.index.str[-2:]<="10"].groupby(totals[totals.index.str[-2:]<="10"].index.str[:4])[["lines","net","pos","ret","dollars"]].sum()
        for year,row in period.iterrows():
            annual.append(dict(code=code,year=year,months="Jan-Oct",**row.to_dict()))
        p2021=period.loc["2021","net"]; p2026=period.loc["2026","net"]
        prior=totals.net.iloc[start-12:start].sum()
        runs=np.zeros(len(ids),int); max_runs=runs.copy()
        for s in seen:
            runs=np.where(s,runs+1,0);max_runs=np.maximum(runs,max_runs)
        valid=bool((seen[START-6:].sum(axis=1)>=20).all())
        if valid:
            eligible.append(code)
        summaries.append(dict(code=code,lines=totals.lines.sum(),net=totals.net.sum(),positive=totals.pos.sum(),
            returns=totals.ret.sum(),dollars=totals.dollars.sum(),net_share=totals.net.sum()/state.net.sum(),
            dollar_share=totals.dollars.sum()/state.dollars.sum(),sku_count=len(ids),mean_skus=seen.sum(axis=1).mean(),
            mean_stores=totals.stores.mean(),sku_24_continuous=(max_runs>=24).sum(),sku_36_continuous=(max_runs>=36).sum(),
            jan_oct_growth_2021_26=p2026/p2021-1 if p2021 else np.nan,
            last12_growth=totals.net.iloc[-12:].sum()/prior-1 if prior else np.nan,eligible=valid,unkeyed=totals.unkeyed.sum()))
        max_store=item.groupby("month").max_store.sum()
        for j,m in enumerate(MONTHS):
            if j<12 or not valid or min(seen[j].sum(),seen[j-1].sum())<15:
                continue
            top=r[j]<=10; old=r[j-1]<=10; denom=q[j].sum(); a=(r[j]<=15)&(r[j]>=8)
            joint=seen[j]&seen[j-1]
            active_prev=np.abs(q[j-12:j]).mean(axis=0)
            x=q[j,top]; earlier=q[j-1,top]
            bounds=q[j,np.argsort(np.nan_to_num(r[j],nan=1e9))[:11]]
            structure.append(dict(code=code,month=m,top1=q[j,r[j]==1].sum()/denom if denom else np.nan,
                top5=q[j,r[j]<=5].sum()/denom if denom else np.nan,top10=q[j,top].sum()/denom if denom else np.nan,
                hhi=np.square(pos[j]/pos[j].sum()).sum() if pos[j].sum()>0 else np.nan,
                spearman=spearmanr(r[j,joint],r[j-1,joint]).statistic if joint.sum()>=3 else np.nan,
                changes=(top&~old).sum(),repeat_top_frequency=np.mean((r[j-12:j,top]<=10).mean(axis=0)),
                first_entrant=(top&~np.any(r[:j]<=10,axis=0)).sum(),gap10_11=bounds[9]-bounds[10],
                gap8_15=np.ptp(q[j,a]),top_abs_change=np.abs(x-earlier).mean(),
                top_relative_change=np.mean(np.abs(x-earlier)/(1+active_prev[top])),
                largest_store_share=max_store.get(m,0)/pos[j].sum() if pos[j].sum()>0 else np.nan,
                intermittent=np.mean(seen[j-12:j,candidates(seen,j,12)].mean(axis=0)<.75),
                seasonal_rho=np.corrcoef(q[j],q[j-12])[0,1] if q[j].std() and q[j-12].std() else np.nan))
            if m in EVAL:
                base.extend(baseline(ids,q,seen,r,code,j))
    sumdf=pd.DataFrame(summaries)
    n=mapping.groupby(["code","category_name"],dropna=False).lines.sum().reset_index().sort_values("lines").drop_duplicates("code",keep="last")
    names=n.set_index("code").category_name
    sumdf["category_name"]=sumdf.code.map(names).fillna(sumdf.code.map({WH:"ALL WHISKIES (101 family)","unclassified":"UNCLASSIFIED"}))
    save(sumdf.sort_values("net",ascending=False),"category_market_summary")
    save(annual,"category_annual_market_trends")
    save(mapping,"official_category_name_history")
    w=mapping[mapping.code.fillna("").str.startswith("101")].copy()
    w["aggregation"]="101 prefix; count each order once; Whiskey Liqueur excluded"
    save(w,"whiskey_category_mapping")
    save(structure,"category_monthly_structure")
    save(pd.DataFrame(structure).groupby("code",as_index=False).mean(numeric_only=True),"category_competition_structure")
    bt=pd.DataFrame(base)
    bt["split"]=bt.month.str[:4]
    save(bt,"category_baseline_monthly")
    bs=bt.groupby(["code","split","model"],as_index=False).agg(
        precision=("precision","mean"),ndcg=("ndcg","mean"),exact=("exact","mean"),n=("month","size"),
        entrants=("entrants","sum"),entrant_hits=("entrant_hits","sum"),top20_hits=("top20_hits","mean"),
        top20_top10_hits=("top20_top10_hits","mean"),min_ndcg=("ndcg","min"),min_precision=("precision","min"))
    bs["entrant_recall"]=bs.entrant_hits/bs.entrants
    save(bs,"category_baseline_comparison")
    # Selection uses market totals through 2025 only and declared coverage rule, before new model training.
    early_net=market[market.month.lt("2026-01")].groupby("code").net.sum()
    choices={"1022200":"original Agave benchmark","1011200":"Straight Bourbon comparison",
             "1012100":"largest Canadian whiskey category before 2026","1031100":"largest American Vodka",
             "1031200":"flavored vodka peer","1081600":"large whiskey liqueur comparator outside whiskey group",
             WH:"aggregate whiskey; overlaps component categories, excluded from joint training"}
    assert all(k in eligible for k in choices)
    save([dict(code=k,name=sumdf.set_index("code").at[k,"category_name"],reason=reason,through_2025_net=early_net[k])
         for k,reason in choices.items()],"selected_categories")
    return list(choices),eligible,state


def audit(code,ids,q,seen,r,panel):
    coverage=[];cases=[];counts=[]
    for j in range(START,len(MONTHS)):
        m=MONTHS[j]
        truth=set(ranks(r,ids,j)[:10]); old=set(ranks(r,ids,j-1)[:10]); entry=truth-old
        for window in (3,6,12,70):
            p=set(ids[candidates(seen,j,window)])
            coverage.append(dict(code=code,month=m,window=window,n=len(p),hits=len(p&truth),ceiling=len(p&truth)/10,
                entrants=len(entry),entrant_hits=len(entry&p),missing=";".join(sorted(truth-p))))
        f=panel[panel.month.eq(m)];ix=ids.get_indexer(f.item_no)
        for k in (0,1,2,3,6,12):
            t=j-k; present=seen[t,ix]
            previous=seen[:t,ix].any(axis=0)
            recent=seen[max(0,t-6):t,ix].any(axis=0)
            for label,mask in (("all",np.ones(len(ix),bool)),("lt24",f.aud_size.lt(24)),
              ("24_to_99",f.aud_size.ge(24)&f.aud_size.lt(100)),("100_to_499",f.aud_size.ge(100)&f.aud_size.lt(500)),
              ("ge500",f.aud_size.ge(500))):
                x=np.asarray(mask)
                counts.append(dict(code=code,month=m,lag=k,size=label,n=x.sum(),no_records=(x&~present).sum(),
                    before_first=(x&~present&~previous).sum(),gap_recent=(x&~present&previous&recent).sum(),
                    long_inactive=(x&~present&previous&~recent).sum(),observed_net_zero=(x&present&(q[t,ix]==0)).sum(),
                    observed_negative=(x&present&(q[t,ix]<0)).sum()))
    for j in range(1,len(q)-1):
        gap=~seen[j]&(q[j-1]>0)&(q[j+1]>0)
        for i in np.flatnonzero(gap):
            cases.append(dict(code=code,month=MONTHS[j],item_no=ids[i],before=q[j-1,i],after=q[j+1,i],
                 minimum=min(q[j-1,i],q[j+1,i])))
    return coverage,counts,cases


def run(reuse=False):
    log=[]
    monthly,market,mapping,daily=extract(log,reuse)
    selected,eligible,state=timed(log,"statewide baseline selection",lambda:screen(monthly,market,mapping))
    cov=[];counts=[];gaps=[];truth=[];basic_frames=[]
    with archive() as c:
        for code,item in monthly[monthly.code.isin(eligible)].groupby("code"):
            ids,q,pos,seen,store=grids(item);r=full_ranks(q,seen)
            market_code=market[market.code.eq(code)].set_index("month").reindex(MONTHS,fill_value=0)
            g=timed(log,"candidate generation and monthly features",lambda:pd.concat(
                [month_features(code,j,ids,q,pos,seen,store,r,market_code,state.net)[0] for j in range(START,len(MONTHS))],
                ignore_index=True),code)
            basic_frames.append(g)
            if code not in selected:
                continue
            print(code,len(g),flush=True)
            for j in range(START-1,len(MONTHS)):
                ix=np.flatnonzero(seen[j])
                truth.append(pd.DataFrame(dict(code=code,month=MONTHS[j],item_no=ids[ix],rank=r[j,ix],qty=q[j,ix])))
            a,b,d=audit(code,ids,q,seen,r,g)
            cov.extend(a);counts.extend(b);gaps.extend(d)
            g=enrich(c,code,g,daily,log)
            timed(log,"feature cache save",lambda:write_parquet(g,CACHE/f"panel_{code}.parquet"),code)
    save(cov,"category_candidate_coverage")
    save(counts,"category_zero_value_audit")
    gap=pd.DataFrame(gaps)
    save(gap,"category_zero_gap_cases")
    save([dict(code=code,total=len(g),ge100=g.minimum.ge(100).sum(),ge500=g.minimum.ge(500).sum(),
               ge1000=g.minimum.ge(1000).sum(),ge2000=g.minimum.ge(2000).sum()) for code,g in gap.groupby("code")],"category_gap_summary")
    write_parquet(pd.concat(basic_frames,ignore_index=True),CACHE/"all_basic.parquet")
    write_parquet(pd.concat(truth,ignore_index=True),CACHE/"truth.parquet")
    save(log,"data_processing_runtime")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reuse",action="store_true")
    run(p.parse_args().reuse)
