import numpy as np
import pandas as pd
import pytest

from src.stage3 import evaluate, fit_score, rank
from src.stage3_data import features


def test_future_rows_cannot_change_features_or_candidates():
    origin = pd.Period("2024-08", "M")
    prior = pd.DataFrame({
        "item_no": ["A", "A", "A"], "month": [origin-3, origin-2, origin-1],
        "bottles": [4, 20, 10], "rank": [15, 11, 3], "stores": [2, 6, 4],
        "share": [.01, .04, .02],
    })
    specs = prior[["item_no", "month"]].assign(
        pack=[6, 6, 12], bottle_volume_ml=750, item_name="Old", vendor="1",
        last_order=lambda d: d.month.dt.to_timestamp(), lines=2, price=[9, 10, 12])
    expected = features(prior, specs, origin)
    future = prior.iloc[:2].assign(month=origin, item_no=["A", "B"], bottles=9999)
    future_specs = specs.iloc[:2].assign(month=origin, item_no=["A", "B"], item_name="Future", price=999)
    actual = features(pd.concat([prior, future]), pd.concat([specs, future_specs]), origin)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.item_no.tolist() == ["A"]
    assert pd.isna(actual.p_change.iloc[0])  # Different previous pack
    assert actual.d_avg3.iloc[0] == pytest.approx(34/3)
    assert actual.s_stores.iloc[0] == 4 and actual.d_rank.iloc[0] == 3
    assert actual.source_max_month.iloc[0] == origin-1


def test_same_period_labels_are_rejected():
    rows = pd.DataFrame({"month": [pd.Period("2026-10", "M")]})
    with pytest.raises(ValueError, match="precede"):
        fit_score("ridge", rows, rows)


def test_ndcg_uses_global_ideal_order_even_with_missing_candidates():
    frame = pd.DataFrame({"actual_rank": np.arange(2, 12), "base_last": -11,
                          "item_no": list("ABCDEFGHIJ")})
    correct_order = evaluate(rank(frame, -frame.actual_rank), "lgb_rank")
    reversed_order = evaluate(rank(frame, frame.actual_rank), "lgb_rank")
    assert correct_order["precision"] == reversed_order["precision"] == 0.9
    assert reversed_order["ndcg"] < correct_order["ndcg"] < 1
