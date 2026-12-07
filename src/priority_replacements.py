"""Finite and auditable replacements using archived one-step-ahead quantities."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .adaptive_probability import read_parquet
from .priority_focused_data import ADAPT,END,OUT,START,prior
from .ranking_refinement import evaluate

BASIS=("last_qty","mean3","ewm")
SUPPORT=("ridge_flow","ridge_lean","lgb_reg_daily")
X=("gap","support_gap","votes","incumbent_rank","entrant_rank","store_change","growth_change","disagreement","gap_uncertainty")


def ranked(prediction, method):
    return prediction.sort_values([method,"base_last","item_no"],ascending=[False,False,True]).item_no.tolist()


def pair_examples(frame, method, past_error):
    """Produces features only; target membership comes from a separate label join."""
    order=ranked(frame,method)
    ranking={sku:i+1 for i,sku in enumerate(order)}
    arrays=frame.set_index("item_no")
    advocates=frame.assign(support_score=frame[list(SUPPORT)].mean(axis=1))
    alternate=ranked(advocates,"support_score")[:20]
    challengers=[sku for sku in alternate if ranking[sku]>10][:8]
    defenders=order[5:10]
    previous=past_error.groupby("item_no").error.agg(["mean","size"])
    fallback=float(past_error.error.median()) if len(past_error) else np.nan
    rows=[]
    for a in challengers:
        cand=arrays.loc[a]
        for b in defenders:
            home=arrays.loc[b]
            change=(cand[list(SUPPORT)]-home[list(SUPPORT)]).to_numpy(dtype=float)
            n=max(24.,abs(home["ewm"]))
            estimate=lambda i:float(previous.loc[i,"mean"]) if i in previous.index and previous.loc[i,"size"]>=3 else fallback
            scale=np.hypot(estimate(a),estimate(b))
            rows.append(dict(incoming=a,outgoing=b,gap=(cand["ewm"]-home["ewm"])/n,
                support_gap=np.mean(change)/n,votes=(change>0).sum(),incumbent_rank=ranking[b],
                entrant_rank=ranking[a],store_change=cand.s_growth14-home.s_growth14,
                growth_change=(cand.d_growth28-home.d_growth28)/n,disagreement=np.std(change)/n,
                gap_uncertainty=np.mean(change)/scale if np.isfinite(scale) and scale>0 else np.nan,
                qty_delta=np.mean(change),benchmark_qty=home[method],dispersion=scale))
    return order,pd.DataFrame(rows)


def application(order,pairs,column,threshold,limit,truth):
    result=order.copy()
    selected=[]
    used=set()
    top=set(truth.head(10).item_no)
    for row in pairs[pairs[column].gt(threshold)].sort_values([column,"incoming","outgoing"],ascending=[False,True,True]).itertuples():
        if len(selected)>=limit:
            break
        if row.incoming in used or row.outgoing in used:
            continue
        i=result.index(row.outgoing)
        j=result.index(row.incoming)
        result[i],result[j]=result[j],result[i]
        used.update((row.incoming,row.outgoing))
        selected.append({**row._asdict(),"net_hits":int(row.incoming in top)-int(row.outgoing in top),
                    "incoming_hit":int(row.incoming in top),"outgoing_correct":int(row.outgoing not in top),
                    "outgoing_slot":i+1})
    return result,selected


def run(panel,by):
    cache=read_parquet(ADAPT/"points.parquet")
    points=cache[cache.model.isin(("ewm","mean3")+SUPPORT)].pivot(
        index=["month","item_no"],columns="model",values="predicted_net").reset_index()
    ewm=cache[cache.model.eq("ewm")][["month","item_no","prior_net","actual_net"]]
    points=points.merge(ewm,on=["month","item_no"],validate="1:1").rename(columns={"prior_net":"last_qty"})
    points=points.merge(panel[["month","item_no","s_growth14","d_growth28","base_last"]],on=["month","item_no"],validate="1:1")
    points["error"]=(points[list(SUPPORT)].mean(axis=1)-points.actual_net).abs()
    detail=[];metrics=[]; OOF=[]; selected_ranks=[]
    for month,frame in points.groupby("month"):
        assert month<=END
        hist=points[points.month.between(prior(month,12),prior(month))]
        truth=by[month]
        old=by[prior(month)]
        top=set(truth.head(10).item_no)
        for mode in BASIS:
            order,pairs=pair_examples(frame,mode,hist)
            if pairs.empty:
                continue
            valid=pairs.gap_uncertainty.notna()
            train_records=[x for x in OOF if x.basis.iloc[0]==mode and x.month.iloc[0]>=prior(month,12)]
            if train_records:
                t=pd.concat(train_records,ignore_index=True).dropna(subset=list(X))
                assert t.empty or t.month.max()<month
                pairs["classifier"]=np.nan
                if len(t) and t.net_label.nunique()>=2 and valid.any():
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=300))
                    model.fit(t[list(X)],t.net_label)
                    prob=model.predict_proba(pairs.loc[valid,list(X)])
                    pairs.loc[valid,"classifier"]=prob@model.classes_
            pairs["net_label"]=pairs.incoming.isin(top).astype(int)-pairs.outgoing.isin(top).astype(int)
            OOF.append(pairs.assign(month=month,basis=mode))
            if month<START:
                continue
            vanilla=evaluate(pd.DataFrame({"item_no":order,"predicted_rank":np.arange(1,len(order)+1)}),truth,old,len(order))
            policies={"qty_gap":("support_gap",.12),"consensus":("consensus",.06),
                "uncertainty":("gap_uncertainty",.5),"pair_classifier":("classifier",.15)}
            pairs["consensus"]=pairs.support_gap.where(pairs.votes.eq(3))
            for rule,(column,threshold) in policies.items():
                for limit in (1,2,3,5):
                    if column not in pairs:
                        continue
                    changed,events=application(order,pairs,column,threshold,limit,truth)
                    model_name=f"{mode}/{rule}/max{limit}"
                    scores=evaluate(pd.DataFrame({"item_no":changed,"predicted_rank":np.arange(1,len(order)+1)}),truth,old,len(order))
                    hits=sum(e["net_hits"] for e in events)
                    assert hits==scores["hits"]-vanilla["hits"]
                    metrics.append(dict(month=month,model=model_name,basis=mode,rule=rule,max_replacements=limit,
                        n_train_pairs=len(t) if train_records else 0,fit_through=t.month.max() if train_records and len(t) else "",
                        changes=len(events),delta_hits=hits,delta_ndcg=scores["ndcg"]-vanilla["ndcg"],
                        correct_in=sum(e["incoming_hit"] for e in events),wrong_in=sum(1-e["incoming_hit"] for e in events),
                        correct_out=sum(e["outgoing_correct"] for e in events),wrong_out=sum(1-e["outgoing_correct"] for e in events),
                        **scores))
                    for e in events:
                        detail.append(dict(month=month,model=model_name,**e))
                    selected_ranks.extend((month,model_name,sku,pos+1) for pos,sku in enumerate(changed[:20]))
    pd.DataFrame(metrics).to_csv(OUT/"ranking_replacement_metrics.csv",index=False)
    pd.DataFrame(detail).drop(columns="Index",errors="ignore").to_csv(OUT/"ranking_replacement_evidence.csv",index=False)
    pd.DataFrame(selected_ranks,columns=["month","model","item_no","predicted_rank"]).to_csv(OUT/"selective_top20_predictions.csv",index=False)
