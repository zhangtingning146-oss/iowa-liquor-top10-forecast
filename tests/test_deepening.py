import numpy as np
import pandas as pd
import pytest

from src.deepening_macro import changes
from src.deepening_models import gains, ranking_vectors, score_rows, shortlist_rerank
from src.deepening_orders import history_tables, values_for


def test_macro_exact_months_and_real_gap_not_interpolated():
    idx=pd.PeriodIndex(["2024-11","2024-12","2025-08","2025-09","2025-11","2025-12"],freq="M")
    x=pd.Series([100,888,109,110,121,500],index=idx)
    v,obs,prior=changes(x,pd.Period("2025-12",freq="M"))
    assert str(obs)=="2025-11" and str(prior)=="2025-09"
    assert v["interval"]==2 and v["step"]==pytest.approx(50*np.log(121/110))
    assert v["yoy"]==pytest.approx(100*np.log(121/100))
    assert v["m3"]==pytest.approx(100*np.log(121/109))
    assert np.isnan(changes(x.drop(pd.Period("2024-11",freq="M")),pd.Period("2025-12",freq="M"))[0]["yoy"])


def test_order_features_are_invariant_to_target_and_future_orders():
    m=pd.Period("2025-01",freq="M")
    rows=[]
    stores=[]
    for q in pd.period_range(m-6,m+1,freq="M"):
        for i in range(1,12):
            rows.append(dict(month=str(q),item_no=str(i),qty=200-i,rank=i,share=.01,
                             positive=200-i,large_bottles=40,line_count=1))
            stores.append(dict(month=str(q),item_no=str(i),store_no="s"+str(i),bottles=200-i))
    rows,stores=pd.DataFrame(rows),pd.DataFrame(stores)
    past=rows.month.lt(str(m))
    original=history_tables(rows[past],stores[past])
    simulated=history_tables(rows,stores)
    assert values_for(m,"1",original)==values_for(m,"1",simulated)
    unknown=values_for(m,"future only",simulated)
    assert unknown["store_lag1"]==0 and unknown["int_defined"]==0 and unknown["int_hhi"]==0
    assert unknown["th_distance"]<0


def test_new_entry_recall_keeps_entries_outside_candidate_pool():
    ids=[str(x).zfill(2) for x in range(11)]
    target=pd.DataFrame(dict(item_no=ids,base_last=-np.arange(11),actual_rank=np.r_[np.arange(1,10),11,12],
        month="2025-01",recorded_bottles=100,past_top=True))
    truth=pd.DataFrame({"item_no":ids[:9]+["outside"],"rank":range(1,11)})
    old=pd.DataFrame({"item_no":ids[:10],"rank":range(1,11)})
    result,_=score_rows(target,-np.arange(11),"test","validation",truth,old,0,0,"none")
    assert result["entrants"]==1 and result["entrant_recall"]==0
    assert result["entrant_missing"]==1 and result["entrant_mean_rank_with_penalty"]==12


def test_average_ranks_do_not_add_scores_in_different_units():
    x=pd.DataFrame({"item_no":["a","b","c"],"base_last":[-1,-2,-3]})
    a=pd.Series([1,2,3],index=x.item_no)
    b=pd.Series([3000,2000,1000],index=x.item_no)
    assert (ranking_vectors(x,("a","b"),{"a":a,"b":b})==-2).all()
    y=pd.DataFrame({"actual_rank":[1,8,10,15,20,np.nan]})
    assert gains(y,"boundary").tolist()==[9,8,6,1,0,0]
    assert gains(y,"grade20").tolist()==[20,13,11,6,1,0]


def test_stage_two_rejects_first_stage_with_a_target_month_training_label():
    history={"2024-12":pd.DataFrame(),"2025-01":pd.DataFrame()}
    with pytest.raises(AssertionError):
        shortlist_rerank("2025-01",history,{"2024-12":"2024-12","2025-01":"2024-12"},[])
