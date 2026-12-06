"""Invariants for the isolated adaptive forecast and stock paths."""
import numpy as np
import pandas as pd
import pytest

from src.adaptive_forecasts import event_history, renewal
from src.adaptive_inventory import ROOT, allocate, settle
from src.adaptive_probability import historical_probabilities, index_donors


def test_future_orders_do_not_change_event_history():
    x=pd.DataFrame({"day":pd.to_datetime(["2026-05-11","2026-06-11","2026-07-11","2026-08-11"]),
                    "positive":[132,144,144,144],"dominant_share":[.9]*4})
    cutoff=pd.Timestamp("2026-09-01")
    future=pd.DataFrame({"day":[cutoff,cutoff+pd.Timedelta(days=44)],"positive":[10_000,20000],"dominant_share":[1.,1.]})
    pd.testing.assert_frame_equal(event_history(x,cutoff,120),event_history(pd.concat((x,future),ignore_index=True),cutoff,120))
    assert renewal([30,31,30],15,30)==1
    assert np.isnan(renewal([30],40,30))


@pytest.mark.parametrize("pack", [0.,1.,6.])
def test_investment_limit_and_conservation(pack):
    cap=158
    old=np.array([5.,4.,2.])
    price=np.array([9.,15.,4.])
    prior=old@price
    order=allocate(np.array([40.,20.,48.]),old,price,cap-prior,"equal",np.ones(3),np.full(3,pack))
    assert prior+order@price<=cap+1e-7
    if pack:
        np.testing.assert_array_equal(order%pack,np.zeros(3))
    demanded=np.array([18.,0.,12.])
    served,closing=settle(old,order,demanded)
    np.testing.assert_allclose(served+closing,old+order)
    assert (served<=demanded).all()
    assert np.allclose(allocate(old*3,old,price,0,"bottles",np.ones(3),np.ones(3)),0)


def test_probability_mass_and_proxy():
    probabilities=historical_probabilities(np.array([12,3,2,0,0,0,0,0,0,0,0,0]))
    assert np.isclose(probabilities.sum(),10)
    assert probabilities.max()<=1
    a=pd.DataFrame({"item_no":["5","6"],"abs_scale":[10,90],"regime":["stable","other"]})
    b=pd.DataFrame({"item_no":["5","7"],"abs_scale":[12,80],"regime":["stable","other"]})
    idx,exact=index_donors(a,b,"nearest")
    assert idx.tolist()==[0,1]
    assert exact.tolist()==[True,False]
    assert index_donors(a,b,"same_only")[0].tolist()==[0,-1]


def test_saved_cutoffs_common_candidates_and_capital():
    from src.adaptive_probability import CACHE, read_parquet
    if not (CACHE/"points.parquet").exists():
        pytest.skip("Generate local intermediate points before integration check")
    p=read_parquet(CACHE/"points.parquet")
    q=p.groupby(["month","model"]).item_no.agg(frozenset)
    assert (q.groupby(level=0).nunique()==1).all()
    assert p.month.max()=="2026-10"
    assert not p.duplicated(["month","model","item_no"]).any()
    gates=pd.read_csv(ROOT/"adaptive_model_selection.csv")
    assert (gates.prior_last<gates.month).all()
    if (ROOT/"inventory_monthly_paths.csv").exists():
        supply=pd.read_csv(ROOT/"inventory_monthly_paths.csv")
        k=supply[~supply.constraint.str.startswith("flow")]
        assert ((k.post_funds-k[["limit","opening_funds"]].max(axis=1))<1e-5).all()
        assert k.conservation_error.abs().max()<1e-5
    if (ROOT/"november_freeze_verification.csv").exists():
        assert pd.read_csv(ROOT/"november_freeze_verification.csv").passed.all()
