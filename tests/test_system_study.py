import numpy as np
import pandas as pd
import pytest

from src.system_study_data import order_grid
from src.system_study_models import train_slice


def test_warmup_grid_keeps_return_and_ignores_target_and_future():
    origin=pd.Period("2022-07",freq="M")
    m=pd.PeriodIndex(["2021-07","2022-06","2022-07","2022-08"],freq="M")
    df=pd.DataFrame({"month":m,"item_no":["a"]*4,"bottles":[9,-3,999,999]}).set_index(["month","item_no"])
    a=order_grid(df,["a","b"],origin,"bottles",True)
    b=order_grid(df.iloc[:2],["a","b"],origin,"bottles",True)
    np.testing.assert_array_equal(a,b)
    assert a[0,0]==9 and a[0,-1]==-3 and a[1].sum()==0
    with pytest.raises(AssertionError):
        order_grid(df,["a"],pd.Period("2021-12",freq="M"),"bottles",True)


def test_windows_are_not_silently_shortened():
    p=pd.DataFrame({"month":["2022-07","2022-08","2022-09"]})
    assert train_slice(p,"2022-09",3) is None
    assert train_slice(p,"2022-09",2).month.tolist()==["2022-07","2022-08"]

@pytest.mark.parametrize("invalid",[np.nan,np.inf])
def test_grid_rejects_invalid_values_in_observed_orders(invalid):
    dates=pd.PeriodIndex(["2022-06"],freq="M")
    item=pd.DataFrame({"month":dates,"item_no":["a"],"bottles":[invalid]}).set_index(["month","item_no"])
    with pytest.raises(ValueError,match="Observed records"):
        order_grid(item,["a","b"],pd.Period("2022-07",freq="M"),"bottles",True)
