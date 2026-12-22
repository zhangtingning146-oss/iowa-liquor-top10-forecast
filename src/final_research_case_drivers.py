"""Measure how subsets of observed input features affect representative forecasts."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import advanced_forecast_models as old
from .advanced_forecast_extra import extra_specs,values
from .final_research_evaluation import write
from .final_research_models import OUT,CODES,STAT,inputs,stat

GROUPS={
  "recent_bottles":("g1_lag","g1_mean","g1_std","d_net","w_slope","seq"),
  "historical_rank":("rank_","g1_rank","g1_top_count","past_rank"),
  "retail_coverage":("g5_stores","s_growth","s_stores","region_county","store_"),
}


def run():
    cases=pd.read_csv(OUT/"product_cases.csv",dtype={"code":str,"item_no":str})
    rows=[]
    for code in CODES:
        p,_=inputs(code)
        original=old.with_oof(old.baseline_panel(old.read_parquet(old.CACHE/f"panel_{code}.parquet")),code)
        recipes={s.name:s for s in [*old.specs(code),*extra_specs(code)]}
        available=cases[cases.code.eq(code)].groupby("case",sort=True).head(1)
        for row in available.itertuples(index=False):
            name=row.model
            if name in STAT:
                current=p[p.month.eq(row.month)].sort_values("item_no")
                before=p[p.month.lt(row.month)&p.month.ge(str(pd.Period(row.month)-(36 if name.startswith("policy") else 24)))].sort_values(["month","item_no"])
                estimator=lambda f:stat(name,p,before,f)
            elif name in recipes:
                current=original[original.month.eq(row.month)]
                estimator=lambda f:old.fit_one(original,f,recipes[name],code)[0]
            elif name in old.BASE or name.startswith(("season_","ewm_h")) or name in ("mean12","croston"):
                current=p[p.month.eq(row.month)].sort_values("item_no")
                estimator=lambda f:values(f,name)
            else:
                continue
            idx=np.flatnonzero(current.item_no.eq(row.item_no))
            if len(idx)!=1:
                continue
            i=idx[0]
            outputs=estimator(current)
            if not np.isclose(outputs[i],row.prediction_model,rtol=.001,atol=.001):
                continue
            for label,prefixes in GROUPS.items():
                fields=[col for col in current if col.startswith(prefixes) and pd.api.types.is_numeric_dtype(current[col])]
                median=current[fields].median()
                changed=current.astype({field:float for field in fields})
                changed.loc[current.index[i],fields]=median
                if name in ("last","mean3","weighted6","year","season75","ewm","ewm6"):
                    # Historical statistic baselines receive their derived quantities directly.
                    touched=[k for k in ("last","mean3","weighted6","year","ewm","ewm6","season75") if k in current]
                    if label=="recent_bottles":
                        changed.loc[current.index[i],touched]=current[touched].median()
                z=estimator(changed)
                ranks=lambda a:int(np.where(np.lexsort((current.item_no.to_numpy(),-a))==i)[0][0]+1)
                rows.append(dict(code=code,month=row.month,item_no=row.item_no,item_name=row.item_name,
                     model=name,case=row.case,feature_block=label,original_output=outputs[i],median_output=z[i],
                     change=z[i]-outputs[i],original_rank=ranks(outputs),median_rank=ranks(z),fields=len(fields)))
    write("case_feature_sensitivity",rows)


if __name__=="__main__":
    with threadpool_limits(2):
        run()
