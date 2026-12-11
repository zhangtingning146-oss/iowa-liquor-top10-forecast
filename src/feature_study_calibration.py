"""Chronological probability calibration and threshold sensitivity."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits

from .cross_category_models import matrix,training
from .feature_study_data import OUT,MONTHS
from .feature_study_search import Study


def logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def run():
    rows=[]; selected=[]
    for code in ("1031200","1022200"):
        s=Study(code)
        h=[]
        picked=None
        for m in list(pd.period_range("2024-01","2024-12",freq="M").astype(str))+list(MONTHS):
            t=s.groups[m];tr=training(s.p,m,24)
            cols=s.sets["core18"]
            x,z=matrix(tr,t,cols,"ridge")
            y=t.actual_rank.le(10).to_numpy()
            m0=LogisticRegression(C=.1,solver="liblinear",class_weight="balanced",random_state=42)
            m0.fit(x,tr.actual_rank.le(10))
            p=m0.predict_proba(z)[:,1]
            previous=pd.concat(h,ignore_index=True) if h else pd.DataFrame(columns=["month","prob","label"])
            ref=previous[previous.month.ge(str(pd.Period(m)-12))]
            assert not len(ref) or ref.month.max()<m
            if m in MONTHS:
                model=LogisticRegression(C=1.,solver="lbfgs").fit(logit(ref.prob.to_numpy()),ref.label)
                calibration=model.predict_proba(logit(p))[:,1]
                for variant,v in (("raw_weighted",p),("sigmoid_oof",calibration)):
                    for threshold in (.025,.05,.10,.15,.25,.5):
                        hit=y&(v>=threshold)
                        predictions=v>=threshold
                        rows.append(dict(code=code,month=m,variant=variant,threshold=threshold,
                          calibration_last=ref.month.max(),observations=len(ref),brier=brier_score_loss(y,v),
                          true_positive=hit.sum(),predicted_positive=predictions.sum(),positives=y.sum(),
                          logloss=-np.log(np.clip(np.where(y,v,1-v),1e-9,1)).mean()))
            h.append(pd.DataFrame(dict(month=m,prob=p,label=y)))
        p=pd.DataFrame([r for r in rows if r["code"]==code and r["month"].startswith("2025")])
        k=p.groupby(["variant","threshold"],as_index=False).agg(tp=("true_positive","sum"),npred=("predicted_positive","sum"),actual=("positives","sum"))
        k["f1"]=2*k.tp/(k.npred+k.actual)
        selected.append(k.sort_values(["f1","variant","threshold"],ascending=[False,True,True]).iloc[0].to_dict()|{"code":code})
    f=pd.DataFrame(rows)
    keys=["code","variant","threshold"]
    f.merge(pd.DataFrame(selected)[keys].assign(selected_2025=True),on=keys,how="left").to_csv(
        OUT/"logistic_calibration_thresholds.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
