import duckdb
import numpy as np
import pandas as pd

from src.advanced_forecast_data import CACHE,CODES,ORIGIN,asof_records,rank_state
from src.advanced_forecast_models import Spec,baseline_panel,make_matrix,relevance
from src.advanced_forecast_report import probabilities
from src.cross_category_data import candidates,read_parquet


def test_raw_cutoff_rejects_target_and_future_data():
    with duckdb.connect() as c:
        c.execute("ATTACH ':memory:' AS warmed")
        c.execute("""CREATE TABLE warmed.historical(ordered_on DATE, item_no VARCHAR,
                  county_fips_code VARCHAR,store_city VARCHAR, vendor_number VARCHAR)""")
        c.execute("INSERT INTO warmed.historical VALUES ('2025-02-12','x','19153','Des Moines','old')")
        asof_records(c,"2025-03")
        before=c.sql("SELECT * FROM clipped").df()
        c.execute("""INSERT INTO warmed.historical VALUES ('2025-03-01','x','19175','new town','new'),
                  ('2025-03-11','future','19175','new town','new'),
                  ('2026-11-01','x','19175','new town','new')""")
        asof_records(c,"2025-03")
        pd.testing.assert_frame_equal(before,c.sql("SELECT * FROM clipped").df())


def test_synthetic_candidate_and_tied_outside_rank_invariant_to_future():
    q=np.array([[2,0,0,0],[0,1,0,0],[3,0,4,0],[0,0,0,99]],dtype=float)
    seen=q>0
    raw=np.array([[1,np.nan,np.nan,np.nan],[np.nan,1,np.nan,np.nan],
                  [2,np.nan,1,np.nan],[np.nan,np.nan,np.nan,1]])
    rank,pct,seq=rank_state(q,seen,raw)
    np.testing.assert_array_equal(candidates(seen,2),[True,True,False,False])
    orig=rank[:2].copy()
    q[2:]=900
    seen[2:]=True
    np.testing.assert_array_equal(candidates(seen,2),[True,True,False,False])
    np.testing.assert_allclose(orig,rank_state(q,seen,raw)[0][:2],equal_nan=True)
    assert rank[1,0]==2 and pct[1,0]==1 and seq[1,0]==0
    assert np.isnan(seq[1,2])


def test_training_only_category_stats_and_unknown_vendors():
    train=pd.DataFrame(dict(month=['2025-01','2025-01','2025-02'],g2_vendor=['A','A','A'],
                            actual_qty=[60.,120.,30.],x=[1.,2.,3.]))
    future=pd.DataFrame(dict(month=['2025-03'],g2_vendor=['B'],actual_qty=[9999.],x=[100.]))
    a,b,_,info=make_matrix(train,future,['x','g2_vendor'],Spec('audit',encoding='history'))
    assert info['unknown_vendors']==1
    assert a[0,-2]==a[1,-2]==0.
    assert a[2,-2]==180/32
    assert b[0,-2]==0
    assert abs(a[:,0].mean())<1e-12


def test_bounded_integer_order_labels_and_full_top10_probability_mass():
    f=pd.DataFrame(dict(month=['2025-01']*12,actual_rank=np.arange(1,13),actual_qty=np.arange(12,0,-1)))
    for kind in ('linear','binary','top20','top30','band','volume','threshold','edge'):
        r=relevance(f,kind)
        assert min(r)>=0 and max(r)<=30 and np.issubdtype(r.dtype,np.integer)
    f=f.assign(item_no=np.arange(12),g1_mean3=10,prediction=np.arange(12),lo=0,hi=20)
    z=probabilities(f,f,'x')
    assert abs(z.p_top10.sum()-10)<1e-12


def test_november_features_have_no_labels():
    # This project-level check is also rerun by the evidence script for every saved panel.
    for code in CODES:
        path=CACHE/f'panel_{code}.parquet'
        if not path.exists():
            continue
        panel=read_parquet(path)
        target=panel[panel.month.eq(ORIGIN)]
        assert not target.empty and target[['actual_qty','actual_rank','observed']].isna().all().all()
        raw=baseline_panel(panel.copy())
        assert np.isfinite(raw.season75).all()
