"""Reevaluate archived replacement inputs under several fixed decision thresholds."""
import itertools
import numpy as np
import pandas as pd

from .adaptive_probability import read_parquet
from .priority_focused_data import ADAPT,load,prior
from .priority_replacements import SUPPORT,pair_examples,application
from .ranking_refinement import evaluate
from .feature_study_data import OUT,CACHE,MONTHS


def run():
    panel,_,truth,_=load()
    raw=read_parquet(ADAPT/"points.parquet")
    points=raw[raw.model.isin(("ewm","mean3")+SUPPORT)].pivot(
        index=["month","item_no"],columns="model",values="predicted_net").reset_index()
    actual=raw[raw.model.eq("ewm")][["month","item_no","prior_net","actual_net"]]
    points=points.merge(actual,on=["month","item_no"],validate="1:1").rename(columns={"prior_net":"last_qty"})
    points=points.merge(panel[["month","item_no","s_growth14","d_growth28","base_last"]],on=["month","item_no"],validate="1:1")
    points["error"]=(points[list(SUPPORT)].mean(axis=1)-points.actual_net).abs()
    rows=[]
    for m in MONTHS:
        t=points[points.month.eq(m)]
        old=points[points.month.between(prior(m,12),prior(m))]
        for basis in ("ewm","mean3","last_qty"):
            order,p=pair_examples(t,basis,old)
            p["consensus"]=p.support_gap.where(p.votes.eq(3))
            for fields,thresholds in (("support_gap",(0,.03,.06,.12,.18,.25)),
                    ("consensus",(0,.03,.06,.12,.18,.25)),("gap_uncertainty",(.25,.5,1,1.5))):
                for floor,count in itertools.product(thresholds,(1,2,3)):
                    changed,events=application(order,p,fields,floor,count,truth[m])
                    y=pd.DataFrame({"item_no":changed,"predicted_rank":np.arange(1,len(changed)+1)})
                    x=evaluate(y,truth[m],truth[prior(m)],len(changed))
                    rows.append(dict(month=m,basis=basis,criterion=fields,threshold=floor,maximum_replacements=count,
                        changes=len(events),net_hits=sum(a["net_hits"] for a in events),
                        added_hits=sum(a["incoming_hit"] for a in events),removed_real_hits=sum(1-a["outgoing_correct"] for a in events),
                        precision=x["precision"],ndcg=x["ndcg"],entrants=x["entrants"],entrant_hits=x["entrant_hits"]))
    record=pd.DataFrame(rows)
    key=["basis","criterion","threshold","maximum_replacements"]
    best=record[record.month.str.startswith("2025")].groupby(key,as_index=False).agg(ndcg=("ndcg","mean"),net_hits=("net_hits","sum"))
    best=best.sort_values(["basis","ndcg","net_hits"],ascending=[True,False,False]).drop_duplicates("basis")
    record=record.merge(best[key].assign(selected_2025=True),on=key,how="left",validate="many_to_one")
    record.to_csv(OUT/"replacement_threshold_sensitivity.csv",index=False)


if __name__=="__main__":
    run()
