"""Export selected successful SKU cases while keeping the underlying comparison intact."""
import pandas as pd

from .advanced_forecast_models import CACHE,CODES,MONTHS,read_parquet
from .advanced_forecast_report import OUT,save


def run():
    finals=pd.read_csv(OUT/"final_22_month_model_selection.csv",dtype={"code":str})
    rows=[]
    for code in CODES:
        g=pd.concat([read_parquet(CACHE/f"{stage}_{code}_{m}.parquet")
                     for stage in ("fold","extra","prior_baselines") for m in MONTHS],ignore_index=True)
        rank=finals[(finals.code==code)&(finals.task=="ranking")].iloc[0]
        quantity=finals[(finals.code==code)&(finals.task=="top5_quantity")].iloc[0]
        plans={"final_top5_bottles":(quantity.model,quantity.baseline,"quantity"),
          "final_ranking":(rank.model,rank.baseline,"ranking"),
          "region":("ridge_region","ridge_daily","quantity"),
          "store_heterogeneity":("ridge_stores","ridge_daily","quantity"),
          "residual":("ridge_ridge_oof_absolute","ridge_daily","quantity"),
          "sequence":("gru12","ridge_daily","quantity"),
          "rank_training_objective":("rank_hard","rank_linear","ranking")}
        for question,(model,baseline,kind) in plans.items():
            if model==baseline:
                continue
            a=g[g.model.eq(model)].merge(g[g.model.eq(baseline)][["month","item_no","prediction","predicted_rank"]],
              on=["month","item_no"],suffixes=("_model","_baseline"),validate="one_to_one")
            a["rank_error_baseline"]=(a.predicted_rank_baseline-a.actual_rank).abs()
            a["rank_error_model"]=(a.predicted_rank_model-a.actual_rank).abs()
            a["rank_error_saved"]=a.rank_error_baseline-a.rank_error_model
            if kind=="quantity":
                a=a[a.past_rank.le(10)].copy()
                a["abs_error_model"]=(a.prediction_model-a.actual_qty).abs()
                a["abs_error_baseline"]=(a.prediction_baseline-a.actual_qty).abs()
                a["saved_bottles"]=a.abs_error_baseline-a.abs_error_model
                a["saved_pct"]=a.saved_bottles/a.abs_error_baseline.replace(0,float("nan"))
                a=a[a.saved_bottles.gt(0)].nlargest(3,"saved_bottles")
            else:
                a=a[a.past_rank.between(6,20)&a.rank_error_saved.gt(0)].nlargest(3,"rank_error_saved")
            rows.append(a.assign(direction=question,baseline_model=baseline,meaning=kind))
    save("successful_product_case_evidence",pd.concat(rows,ignore_index=True))


if __name__=="__main__":
    run()
