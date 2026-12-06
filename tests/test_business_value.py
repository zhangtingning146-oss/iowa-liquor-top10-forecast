import numpy as np
import pandas as pd
import pytest

from src.business_data import allocate_groups, ratio, stats
from src.business_decisions import continuous_plan, joint_draws
from src.business_models import intervals


def test_future_transaction_cannot_change_daily_and_store_inputs():
    m=pd.Period("2025-01",freq="M")
    days=pd.date_range("2024-08-01","2025-01-31")
    ids=pd.Index(["a"])
    q=[np.ones((1,len(days))) for _ in range(4)]
    market=pd.DataFrame({"cat":100.,"state":1000.},index=days)
    orders=pd.DataFrame({"day":days,"item_no":"a","store_no":"x","positive":3,"largest_line":3})
    changed=[v.copy() for v in q]
    for v in changed:v[:,days>=m.start_time]=999999
    alter=orders.copy()
    alter.loc[alter.day.ge(m.start_time),["positive","largest_line"]]=5000
    pd.testing.assert_frame_equal(stats(m,ids,ids,days,q,market,orders),stats(m,ids,ids,days,changed,market,alter))


def test_store_groups_fit_no_target_month_store_observation():
    m=pd.Period("2025-01",freq="M")
    size=pd.DataFrame(dict(month=["2024-12","2024-12","2025-01"],store_no=["A","B","future"],
                 positive=[20,200,90000],lines=[2,2,2],active_days=[1,2,3],
                 store_name=["Target","HY VEE","WALMART"],county=["1","11",None]))
    cat=size[["month","store_no","positive"]]
    before,edges=allocate_groups(m,size,cat)
    again,_=allocate_groups(m,size.iloc[:2],cat.iloc[:2])
    assert "future" not in before.index
    pd.testing.assert_frame_equal(before,again)


@pytest.mark.parametrize("objective",["bottles","equal_sku","dollars"])
def test_inventory_budget_and_unknown_cost(objective):
    y=np.array([10.,20.,40.]); costs=np.array([2.,4.,np.nan])
    opening=np.array([4.,2.,0.])
    q=continuous_plan(y,costs,30.,opening,objective)
    assert q[2]==0 and np.nansum(q*costs)<=30.
    assert (q<=y-opening).all()
    demand=np.array([9.,7.,20.])
    served=np.minimum(opening+q,demand)
    end=opening+q-served
    assert (end>=0).all() and np.allclose(opening+q,served+end)


def test_joint_samples_reuse_one_month_shock_across_skus():
    base=pd.Series([30.,30.],index=["a","b"])
    residual={"one":pd.DataFrame({"expectation":[30,30],"standardized":[1,1]},index=base.index),
              "two":pd.DataFrame({"expectation":[30,30],"standardized":[-1,-1]},index=base.index)}
    sample=joint_draws(base,np.array(["one","two","one"]),residual,np.random.default_rng(42),n=3)
    assert np.array_equal(sample[:,0],sample[:,1])
    assert sample[0,0]>30>sample[1,0]


def test_temporal_calendar_covers_all_days_and_short_final_segment():
    p=pd.DataFrame(dict(month=["2025-02"],item_no=["a"],g1_mean3=[20],g1_stores1=[4],g1_lag1=[30],
        g2_ml=[750],d_net14=[10],w_slope4=[0],recorded_bottles=[6]))
    daily=pd.DataFrame({"day":pd.to_datetime(["2025-02-01","2025-02-28"]),"item_no":"a",
                        "net":[2,4],"positive":[2,4]})
    day,week=intervals(p,daily)
    assert len(day)==28 and len(week)==4 and day.target.sum()==week.target.sum()==6
    p["month"]="2025-03";daily.day=pd.to_datetime(["2025-03-01","2025-03-31"])
    day,week=intervals(p,daily)
    assert len(day)==31 and week.length.tolist()==[7,7,7,7,3] and week.target.sum()==6


def test_ratio_distinguishes_undefined_and_true_zero():
    values,state=ratio([0,0,3],[5,0,6])
    np.testing.assert_array_equal(values,[0,0,.5])
    np.testing.assert_array_equal(state,[1,0,1])
