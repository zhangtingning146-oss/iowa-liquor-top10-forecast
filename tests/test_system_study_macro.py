from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.system_study_macro import daily_months, first_date, fx_calendar
from src.system_study_macro_experiments import attach, recipes


def test_fx_uses_only_complete_historical_publication_days():
    expected = fx_calendar()
    assert pd.Timestamp("2021-01-20") not in expected
    assert pd.Timestamp("2021-06-18") in expected
    feb = expected[expected.to_period("M") == pd.Period("2026-02")]
    frame = pd.DataFrame({"observation":feb,"value":np.arange(1,len(feb)+1,dtype=float)})
    qualified = daily_months(frame,feb).iloc[0]
    assert qualified.value == np.mean(frame.value)
    assert qualified.expected_days == qualified.observed_days
    incomplete = daily_months(frame.iloc[:-1],feb).iloc[0]
    assert np.isnan(incomplete.value) and incomplete.observed_days == len(frame)-1


def test_first_release_confirms_the_day_and_previous_day(monkeypatch):
    when=date(2025,1,19)
    def archive(series, vintage, raw):
        frame=pd.DataFrame({"observation":[pd.Timestamp("2024-12-01")],
                            "value":[17 if vintage>=when else np.nan]})
        return frame,dict(series=series,vintage=str(vintage))
    monkeypatch.setattr("src.system_study_macro.download",archive)
    verified,probes=first_date("IAUR",pd.Period("2024-12"),date(2025,1,31),None,fx_calendar())
    assert verified["release_verified"] and verified["release_date"]=="2025-01-19"
    assert any(p["vintage"]=="2025-01-18" and not p["visible"] for p in probes)


def test_macro_matrix_has_all_52_origins_and_rejects_future_release():
    month = pd.period_range("2022-07","2026-10",freq="M")
    day = (month.to_timestamp()-pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    panel = pd.DataFrame({"month":month.astype(str), "g2_ml":750, "g1_mean3":100})
    one = pd.DataFrame(dict(series="IAUR",month=panel.month,observation_month=(month-2).astype(str),
               release_date=day,macro_vintage=day,proved_released_by=day,value=3.,legally_available=True))
    other = one.assign(series="UNRATE",value=4.)
    integrated,names = attach(panel,pd.concat([one,other]))
    assert len(integrated)==52 and names==["IAUR","UNRATE"]
    assert len(list(recipes(names)))==8
    one.loc[0,"release_date"]="2022-07-01"
    with pytest.raises(AssertionError):
        attach(panel,pd.concat([one,other]))
