import numpy as np
import pandas as pd
import pytest

from src.cross_category_data import candidates,full_ranks
from src.cross_category_models import groups,matrix,training
from src.cross_category_screen import score


def test_returns_natural_zero_and_category_rank_ties():
    q=np.array([[30.,30.,-2.,0.],[3.,0.,5.,7.],[6.,4.,3.,0.]])
    seen=np.array([[True,True,True,False],[True,True,True,True],[True,True,True,False]])
    r=full_ranks(q,seen)
    assert list(r[0,:3])==[1.,2.,3.]
    assert np.isnan(r[0,3]) and r[1,1]==4
    a=candidates(seen,1,6)
    changed=seen.copy(); changed[1:,:]=False
    np.testing.assert_array_equal(a,candidates(changed,1,6))
    assert not a[3]


def test_query_groups_category_times_month():
    f=pd.DataFrame({"code":["x","x","x","y","y"],"month":["2025-01","2025-01","2025-02","2025-01","2025-01"]})
    assert groups(f)==[2,1,2]
    assert training(f,"2025-02",24).month.unique().tolist()==["2025-01"]
    with pytest.raises(AssertionError):
        groups(f.iloc[::-1])


def test_encoding_only_training_and_preserving_unknowns():
    a=pd.DataFrame({"x":[1.,3.,np.nan],"code":["known"]*3})
    b=pd.DataFrame({"x":[np.nan,500.],"code":["never","known"]})
    x,z=matrix(a,b,["x","code"],"ridge")
    assert z[0,1]==1 and z[0,0]==0 and z[0,2]==0
    assert x.shape[1]==z.shape[1]
    assert z[1,0]==498
    x,z=matrix(a,b,["x","code"],"lgb_rank")
    assert np.isnan(z[0,0]) and np.isnan(x[2,0])


def test_full_truth_counts_candidate_omission_and_rank_discount():
    truth=list("abcdefghij")
    a=np.array(list("abcdefghi")+["z"])
    v=score(a,np.arange(10,0,-1),truth,truth,len(a))
    assert v["precision"]==.9 and v["candidate_hits"]==9 and v["ndcg"]<1


def test_real_outputs_when_available():
    from src.cross_category_data import OUT
    if not (OUT/"leakage_test_results.csv").exists():
        pytest.skip("Run cross-category study to generate integration evidence")
    assert pd.read_csv(OUT/"leakage_test_results.csv").passed.all()
    checks=pd.read_csv(OUT/"november_freeze_verification.csv")
    assert len(checks)==6 and checks.passed.all()

def test_future_or_different_spec_price_cannot_enter_origin():
    from src.business_data import candidate_prices
    known=pd.DataFrame({"item_no":["7"],"g2_pack":[6],"g2_ml":[750]})
    price=pd.DataFrame({"day":pd.to_datetime(["2024-12-01","2024-12-30","2025-01-01","2025-02-04"]),
                        "item_no":["7"]*4,"pack":[6,12,6,6],"bottle_volume_ml":[750]*4,"unit":[20.,80.,90.,100.]})
    result=candidate_prices(pd.Period("2025-01"),known,price)
    assert result.price_latest.item()==20
    assert result.price_age.item()==31
