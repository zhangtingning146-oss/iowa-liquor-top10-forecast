"""Year-separated input and candidate construction for the focused study."""
from pathlib import Path

import numpy as np
import pandas as pd

from .adaptive_probability import read_parquet
from .business_decisions import demand_table,history

OUT=Path("outputs/priority_focused_study")
CACHE=Path("data/processed/priority_focused_study")
BUS=Path("data/processed/business_value_study")
ADAPT=Path("data/processed/adaptive_inventory_study")
START="2025-01"
END="2026-10"
CUT="2026-10-31"


def prior(month, distance=1):
    return str(pd.Period(month)-distance)


def split(month):
    return "validation_2025" if month<"2026-01" else "exploratory_2026"


def leading(ids, values, n, ascending=False):
    table=pd.DataFrame({"item_no":ids,"score":values})
    return set(table.sort_values(["score","item_no"],ascending=[ascending,True],na_position="last").head(n).item_no)


def pools(frame, past):
    """Membership consumes only a dated, already-truncated ranking archive."""
    month=frame.month.iloc[0]
    if len(past) and past.month.max()>=month:
        raise ValueError("Candidate history must end before origin")
    ids=frame.item_no
    universe=set(ids)
    result={"full":universe}
    for name,score,asc in (("last",frame.past_rank,True),("mean3",frame.g1_mean3,False),("ewm",frame.base_ewm,False)):
        valid=frame.past_rank.notna() if asc else np.ones(len(ids),bool)
        for n in (15,20,30,50):
            result[f"{name}{n}"]=leading(ids[valid],score[valid],n,asc)
    for width in (3,6):
        history_rows=past[past.month.ge(prior(month,width))]
        for rank in (10,20):
            result[f"seen{width}_top{rank}"]=set(history_rows.loc[history_rows["rank"].le(rank),"item_no"])&universe
    base=result["ewm20"]
    eligible=~ids.isin(base)
    grow=frame.d_growth28.ge(24)&frame.d_positive28.ge(48)&frame.g1_growth3_vs6.gt(0)&eligible
    spread=frame.s_growth14.ge(4)&frame.d_positive28.ge(48)&eligible
    recover=past[past.month.ge(prior(month,12))&past["rank"].le(10)].groupby("item_no").size()
    form=ids.map(recover).fillna(0).ge(2)&~frame.past_rank.le(10)&eligible
    result["growth"]=base|leading(ids[grow],frame.d_growth28[grow],8)
    result["stores"]=base|leading(ids[spread],frame.s_growth14[spread],8)
    result["returning"]=base|leading(ids[form],frame.g1_mean6[form],8)
    result["dynamic"]=result["growth"]|result["stores"]|result["returning"]
    return result


def load():
    base=read_parquet(Path("data/processed/forecast_deepening_panel.parquet"))
    fine=read_parquet(BUS/"fine.parquet")
    price=read_parquet(BUS/"prices.parquet")[["month","item_no","price_latest","price_age"]]
    panel=base.merge(fine,on=["month","item_no"],validate="1:1").merge(price,on=["month","item_no"],how="left",validate="1:1")
    panel=panel[panel.month.le(END)].sort_values(["month","item_no"]).reset_index(drop=True)
    # Global names are display metadata only.
    rank=pd.read_csv("outputs/forecast_deepening/full_category_item_ranks.csv",dtype={"item_no":str})
    rank=rank[rank.month.le(END)].sort_values(["month","rank"])
    by={m:g for m,g in rank.groupby("month")}
    daily=read_parquet(BUS/"target_daily.parquet")
    daily.day=pd.to_datetime(daily.day)
    demand=demand_table(daily)
    sets={}
    for m,frame in panel.groupby("month"):
        idx=frame.index
        history_rows=rank[rank.month.lt(m)]
        r=by[prior(m)].set_index("item_no")["rank"]
        panel.loc[idx,"past_rank"]=frame.item_no.map(r).to_numpy()
        for n in (3,6):
            old_top=history_rows[history_rows.month.ge(prior(m,n)) & history_rows["rank"].le(10)]
            counts=old_top.groupby("item_no").size()
            panel.loc[idx,f"top_count{n}"]=frame.item_no.map(counts).fillna(0).to_numpy()
            panel.loc[idx,f"seen_top{n}"]=frame.item_no.isin(old_top.item_no).to_numpy()
        covered=min(24,pd.Period(m).ordinal-pd.Period("2021-02").ordinal)
        vols=history(demand,m,frame.item_no,"net",covered)
        changes=np.diff(vols,axis=0)
        panel.loc[idx,"abs_scale"]=np.abs(vols[-12:]).mean(axis=0)
        panel.loc[idx,"mase_scale"]=np.abs(changes).mean(axis=0)
        panel.loc[idx,"rmsse_scale"]=(changes**2).mean(axis=0)
        panel.loc[idx,"last_qty"]=vols[-1]
        today=panel.loc[idx]
        sets[m]=pools(today,history_rows)
    panel["past_top"]=panel.past_rank.le(10)
    return panel,rank,by,sets


DEFINITIONS={
    "full":"Original dynamic six-month pool",
    "growth":"EWM20 plus up to 8; d_growth28 >=24, d_positive28>=48, g1_growth3_vs6>0; largest growth first",
    "stores":"EWM20 plus up to 8; s_growth14>=4 and d_positive28>=48; largest store expansion first",
    "returning":"EWM20 plus up to 8; >=2 Top10 months last 12, outside prior Top10; prior mean6",
    "dynamic":"Union of growth, stores and returning",
}


def candidate_evaluation(panel,by,sets):
    rows=[];missed=[]
    for month,g in panel[panel.month.between(START,END)].groupby("month"):
        t=by[month].head(10)
        old=set(by[prior(month)].head(10).item_no)
        entrants=set(t.item_no)-old
        known=g.set_index("item_no")
        for name,ids in sets[month].items():
            top=set(t.item_no)
            hits=len(top&ids)
            top5=len(set(t.head(5).item_no)&ids)
            rows.append(dict(month=month,split=split(month),pool=name,n=len(ids),full=len(g),
                hits=hits,top5_hits=top5,entrant_hits=len(entrants&ids),entrant_count=len(entrants),
                precision_ceiling=hits/10,omissions=10-hits,compression=1-len(ids)/len(g)))
            for a in t[t.item_no.isin(top-ids)].itertuples():
                hist=known.loc[a.item_no] if a.item_no in known.index else pd.Series(dtype=float)
                fields={k:hist.get(k,np.nan) for k in ("past_rank","last_qty","g1_mean3","base_ewm","d_growth28",
                       "s_stores14","s_growth14","s_peak_line_share","price_latest","seen_top6")}
                missed.append(dict(month=month,pool=name,item_no=a.item_no,actual_qty=a.qty,actual_rank=a.rank,
                    entrant=a.item_no in entrants,in_full=a.item_no in sets[month]["full"],
                    rescued_growth=a.item_no in sets[month]["growth"],rescued_stores=a.item_no in sets[month]["stores"],
                    rescued_returning=a.item_no in sets[month]["returning"],**fields))
    p=pd.DataFrame(rows)
    p.to_csv(OUT/"candidate_pool_monthly.csv",index=False)
    agg=p.groupby(["split","pool"],as_index=False).agg(months=("month","size"),average_n=("n","mean"),
        top10_coverage=("precision_ceiling","mean"),top5_hits=("top5_hits","sum"),entrant_hits=("entrant_hits","sum"),
        entrant_n=("entrant_count","sum"),min_monthly_coverage=("precision_ceiling","min"),compression=("compression","mean"))
    agg["top5_coverage"]=agg.top5_hits/(5*agg.months)
    agg["entrant_coverage"]=agg.entrant_hits/agg.entrant_n
    agg["precision_ceiling"]=agg.top10_coverage
    agg.to_csv(OUT/"candidate_pool_coverage.csv",index=False)
    pd.DataFrame(missed).to_csv(OUT/"candidate_pool_missed_products.csv",index=False)
    definitions={}
    for n in sets[START]:
        definitions[n]=(DEFINITIONS[n] if n in DEFINITIONS else
            "Union of historical category ranks, intersected with the original universe" if n.startswith("seen") else
            "First N ordered by declared prior rank/three-month mean/EWM; ID breaks ties")
    pd.Series(definitions,name="rule").rename_axis("pool").to_csv(OUT/"candidate_pool_definitions.csv")
