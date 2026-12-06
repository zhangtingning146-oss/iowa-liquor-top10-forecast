import numpy as np
import pandas as pd
import pytest

from src.ranking_refinement import aggregate,evaluate,rank_inputs


def test_rank_populations_and_zero_points():
    months=pd.period_range("2024-01","2024-12",freq="M").astype(str)
    rows=[]
    for pos,month in enumerate(months):
        rows.append((month,"A",1))
        if pos%2:
            rows.extend([(month,"B",2),(month,"C",3)])
    history=pd.DataFrame(rows,columns=["month","item_no","rank"])
    a,b,missing,actual,lo,hi=rank_inputs(history,"2025-01",["A","B"])
    assert (lo,hi)==(1,3)
    assert missing[1].sum()==6 and np.isnan(actual[1,0])
    assert a[1,0]==0 and b[1,0]==2
    assert a[1,1]==pytest.approx(2/3) and b[1,1]==2
    assert aggregate(a,"year",12).tolist()==[1,0]
    # The score A normalized out monthly counts for the leader; B kept ordinal rank.
    assert (a[0]==1).all() and (b[0]==1).all()


def test_wrong_order_is_not_an_exact_hit_and_absence_is_penalized():
    ids=list("abcdefghij")
    truth=pd.DataFrame({"item_no":ids,"rank":np.arange(1,11)})
    previous=truth.copy()
    pred=pd.DataFrame({"item_no":["b","a",*ids[2:-1],"z"],"predicted_rank":np.arange(1,11)})
    result=evaluate(pred,truth,previous,20)
    assert result["hits"]==9 and result["exact_hits"]==7
    assert result["leader_hit"]==0 and result["top3_members"]==1 and result["exact_top3"]==pytest.approx(1/3)
    assert result["absent_candidates"]==1 and result["missing_rank_penalty"]==21
    assert result["full_rank_mae"]==pytest.approx(1.3)
    assert result["capped_rank_mae"]==pytest.approx(.3)
    assert result["entrant_recall"]!=result["entrant_recall"]
    assert result["retained_hits"]+result["entrant_hits"]==result["hits"]


def test_spearman_is_undefined_with_only_two_overlaps():
    ids=list("abcdefghij")
    truth=pd.DataFrame({"item_no":ids,"rank":range(1,11)})
    pred=pd.DataFrame({"item_no":[*ids[:2],*"klmnopqr"],"predicted_rank":range(1,11)})
    z=evaluate(pred,truth,truth,10)
    assert z["common_count"]==2 and np.isnan(z["spearman_common"])
