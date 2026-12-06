"""Summarize measured audit artifacts and recalculate historical test metrics."""
import argparse
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from .config import ROOT
from .stage3_data import LOCAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    flow = pd.read_csv(out/"flow_measured.csv").set_index("stage").rows
    members = pd.read_csv(out/"source_members.csv")
    stages = [
        ("提取分片",int(members.rows.sum()),flow.transactions,"类型转换与 UNION ALL，无行删除","src/build_dataset.py:53–86"),
        ("筛选目标",flow.transactions,flow.tequila_transactions,"品类和日期约束","src/build_dataset.py:121–136"),
        ("商品月聚合",flow.tequila_transactions,flow.tequila_item_month,"按月及商品聚合净量","src/build_dataset.py:138–165"),
        ("旧版面板",flow.tequila_item_month,flow.tequila_panel,"首末有记录月份内补齐","src/build_dataset.py:181–204"),
        ("旧版特征",flow.tequila_panel,flow.modeling_monthly,"同样行数，追加滞后和滚动列","src/build_dataset.py:206–232"),
        ("第三阶段候选及特征",flow.tequila_item_month,flow.stage3_panel,"移窗重建，含11月评分候选","src/stage3.py:95–107"),
        ("历史候选",flow.stage3_panel,flow.stage3_historical_candidates,"排除385行无11月标签候选","src/stage3.py:221–244"),
        ("历史有记录标签",flow.stage3_historical_candidates,flow.stage3_observed_labels,"其余候选无目标月交易，零记录标签仍参与拟合","src/stage3.py:100–104"),
        ("正式候选评分",flow.stage3_frozen_candidates,flow.stage3_frozen_candidates,"只变列及顺序，逐项评分","src/stage3.py:226–244"),
        ("冻结截取",flow.stage3_frozen_candidates,flow.frozen_top10,"按预测分数及平局规则取前十","src/stage3.py:76–81,244–251"),
    ]
    table=pd.DataFrame(stages,columns=["step","input_rows","output_rows","reason","source"])
    table["row_delta"]=table.output_rows-table.input_rows
    table.to_csv(out/"data_flow_counts.csv",index=False,encoding="utf-8-sig")

    reference=pd.read_csv(ROOT/"outputs/stage3/monthly_metrics.csv").query("split=='test'")
    detail=pd.read_csv(LOCAL/"test_predictions_all.csv",dtype={"item_no":str})
    assert not detail.duplicated(["model","month","item_no"]).any()
    with duckdb.connect() as con:
        panel=con.execute("SELECT month,item_no,base_last,actual_rank,recorded_bottles FROM read_parquet(?)",
                          [str(LOCAL/"panel_v3.parquet")]).df()
    detail=detail.merge(panel,on=["month","item_no"],suffixes=("","_panel"),validate="many_to_one")
    np.testing.assert_allclose(detail.actual_rank,detail.actual_rank_panel,equal_nan=True)
    rows=[]
    discount=1/np.log2(np.arange(2,12))
    for (month,model), group in detail.groupby(["month","model"]):
        assert sorted(group.predicted_rank)==list(range(1,len(group)+1))
        top=group.sort_values("predicted_rank").head(10)
        gain=top.actual_rank.map(lambda k: 11-k if pd.notna(k) and 1<=k<=10 else 0)
        hits=int(top.actual_rank.le(10).sum())
        entrants=group.actual_rank.le(10)&group.base_last.lt(-10)
        mae=(group.score-group.recorded_bottles).abs().mean() if model in (
            "ridge","lgb_reg","mean3","weighted6") else np.nan
        rows.append(dict(month=month,model=model,candidates=len(group),hits=hits,precision=hits/10,
                         ndcg=gain.to_numpy()@discount/(np.arange(10,0,-1)@discount),mae=mae,
                         entrant_in_pool=int(entrants.sum()),entrant_hits=int((entrants&group.predicted_rank.le(10)).sum())))
    replay=pd.DataFrame(rows)
    joined=replay.merge(reference,on=["month","model"],suffixes=("","_ref"),validate="1:1")
    assert len(joined)==60
    for name in ["candidates","hits","precision","ndcg","mae","entrant_in_pool","entrant_hits"]:
        np.testing.assert_allclose(joined[name],joined[name+"_ref"],rtol=1e-10,atol=1e-10,equal_nan=True)
    replay.to_csv(out/"metrics_recalculated.csv",index=False,encoding="utf-8-sig")
    history=pd.read_csv(ROOT/"outputs/stage3/monthly_metrics.csv",dtype={"window":str})
    choices=pd.read_csv(ROOT/"outputs/stage3/validation_selection.csv",dtype={"window":str})
    validation=history.query("split in ['validation','ablation']").merge(
        choices[["model","window","variant"]],on=["model","window","variant"],validate="many_to_one")
    combined=pd.concat([validation.assign(period="2025 validation"),replay.assign(period="2026 original test")])
    summary=combined.groupby(["period","model"]).agg(months=("month","nunique"),precision=("precision","mean"),
        ndcg=("ndcg","mean"),mae=("mae","mean"),entrant_hits=("entrant_hits","sum"),
        entrant_in_pool=("entrant_in_pool","sum")).reset_index()
    summary["entrant_recall_in_pool"]=summary.entrant_hits/summary.entrant_in_pool
    summary.to_csv(out/"historical_model_comparison.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    main()
