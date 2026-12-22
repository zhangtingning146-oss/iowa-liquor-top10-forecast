import numpy as np
import pandas as pd
import pytest

from src.final_research_evaluation import choose,direct_pairs,ranks
from src.final_research_models import auxiliary,graph_store,policy_features


def test_unambiguous_pairs_and_forecast_tie():
    actual=pd.Series([1,2],index=["a","b"])
    pred=pd.Series([1],index=["a"])
    score,n=direct_pairs(actual,pred,["a","b","c"])
    assert score==(1+1+.5)/3
    assert n==3
    assert direct_pairs(actual,pred,["b","c"])[1]==1


def test_weighted_rank_error_counts_omitted_product():
    actual=pd.Series({"a":1,"b":2})
    pred=pd.Series({"a":1})
    weighted,ordinary=ranks(actual,pred,["a","b"],pd.Series({"a":.5,"b":2}))
    assert ordinary==.5
    assert weighted==.8


def test_selection_uses_provided_history_only():
    h=pd.DataFrame({"month":["2025-12","2025-12","2026-01","2026-01"],
                    "model":["a","b","a","b"],"precision":[.9,.8,0.,1.]})
    a=choose(h[h.month.lt("2026-01")],"precision",adaptive=True)
    assert a=="a"
    assert choose(h,"precision",adaptive=True)=="b"


def test_multihorizon_training_label_stops_before_forecast():
    old=pd.DataFrame({"month":["2026-08"],"item_no":["a"],"actual_qty":[2.]})
    with pytest.raises(ValueError,match="cross cutoff"):
        auxiliary("x",old,"2026-10",{})


def test_graph_ignores_same_month_and_future_transactions(monkeypatch):
    from src.final_research_models import previous
    base=pd.DataFrame({"day":pd.to_datetime(["2026-09-01"]*4),"item_no":["a","a","b","b"],
                       "store_no":["1","2","1","2"],"positive":1})
    future=base.assign(day=pd.Timestamp("2026-10-10"),item_no=["a","a","c","c"])
    monkeypatch.setattr(previous,"read_parquet",lambda _:base)
    expected=graph_store("x")("2026-10",np.array(["a","b","c"]))
    monkeypatch.setattr(previous,"read_parquet",lambda _:pd.concat([base,future]))
    obtained=graph_store("x")("2026-10",np.array(["a","b","c"]))
    np.testing.assert_array_equal(expected,obtained)
    assert expected[0,1]==1 and expected[0,2]==0


def test_policy_only_activates_at_effective_month():
    p=pd.DataFrame({"month":["2022-05","2022-12","2023-01","2023-07"],"g5_stores3":2})
    z,features=policy_features(p,"both")
    assert len(features)==4
    assert z.license_2023.tolist()==[0,0,1,1]
    assert z.agency_2023.tolist()==[0,0,0,1]
