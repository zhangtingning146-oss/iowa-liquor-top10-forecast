import sqlite3
import numpy as np
import pandas as pd
import pytest

from src.feature_study_audit import residualize,spectrum
from src.feature_study_data import CACHE,OUT
from src.feature_study_search import cfg,conditional_grid,identity,ordered_labels


def test_hashed_duplicate_stages_and_parameter_changes():
    assert identity(cfg("ridge",stage="a"))==identity(cfg("ridge",stage="b"))
    assert identity(cfg("ridge",params={"alpha":30}))!=identity(cfg("ridge",params={"alpha":300}))
    assert identity(cfg("ridge",seed=42))!=identity(cfg("ridge",seed=43))


def test_conditional_model_sampling():
    configs=conditional_grid("lgb_reg",100)
    assert len(configs)>=95
    for c in configs:
        assert c["num_leaves"]<=2**c["max_depth"]
        assert c["subsample_freq"]==(c["subsample"]<1)


def test_singular_vif_and_constant_column():
    a=np.arange(100,dtype=float)
    b=np.tile([0.,1.],50)
    x=np.column_stack([a,b,a+2*b,np.ones(100)])
    sd,v,d,tol,dep,_=spectrum(x,["a","b","c","constant"])
    assert (d>tol).sum()==2
    assert all(np.isinf(v[k]) for k in ("a","b","c"))
    assert "constant" not in v and sd[-1]==0 and len(dep)==1


def test_two_way_demeaning_unbalanced_panel():
    f=pd.DataFrame(dict(item=["a","a","b","b","b"],month=[1,2,1,2,3],x=[3.,5.,6.,8.,9.]))
    x=residualize(f[["x"]],[f.item,f.month])
    assert np.abs(x.to_numpy()).max()<1e-7


def test_ranking_labels_keep_missing_out_of_relevance():
    p=pd.Series([1,10,11,20,np.nan])
    assert ordered_labels(p,"linear").tolist()==[10,1,0,0,0]
    assert ordered_labels(p,"top20").tolist()==[20,11,10,1,0]


def test_heldout_features_and_complete_evaluation():
    if not (CACHE/"trials_1022200.sqlite").exists():
        pytest.skip("Local experiment archive absent")
    from src.feature_study_search import Study
    s=Study("1022200")
    m="2025-01"
    ta,tr,x,z,cols=s.data(m,cfg("ridge"))
    assert tr.month.max()<m and len(ta)==len(z)==len(s.groups[m])
    s.groups[m]=ta.assign(actual_qty=1e9,actual_rank=1)
    s.memo.clear()
    _,_,xx,zz,_=s.data(m,cfg("ridge"))
    np.testing.assert_array_equal(x,xx)
    np.testing.assert_array_equal(z,zz)
    assert not {"actual_qty","actual_rank","observed"}&set(cols)


def test_unmodified_forecast_evidence_when_reported():
    if not (OUT/"november_freeze_verification.csv").exists():
        pytest.skip("Generate report to validate frozen files")
    checksum=pd.read_csv(OUT/"november_freeze_verification.csv")
    assert len(checksum)==6 and checksum.passed.all()
