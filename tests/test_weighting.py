import numpy as np
import pandas as pd

from dax15lv.weighting import inverse_volatility_weights


def test_weights_sum_to_one():
    vol = pd.Series({"A": 0.10, "B": 0.20, "C": 0.40})
    weights = inverse_volatility_weights(vol, members={"A", "B", "C"})
    assert np.isclose(weights.sum(), 1.0)


def test_lower_volatility_gets_higher_weight():
    vol = pd.Series({"A": 0.10, "B": 0.20, "C": 0.40})
    weights = inverse_volatility_weights(vol, members={"A", "B", "C"})
    assert weights["A"] > weights["B"] > weights["C"]


def test_equal_volatility_gives_equal_weights():
    vol = pd.Series({"A": 0.25, "B": 0.25, "C": 0.25})
    weights = inverse_volatility_weights(vol, members={"A", "B", "C"})
    assert np.isclose(weights["A"], 1 / 3)
    assert np.isclose(weights["B"], 1 / 3)
    assert np.isclose(weights["C"], 1 / 3)


def test_known_weight_calculation():
    vol = pd.Series({"A": 1.0, "B": 2.0, "C": 4.0})
    weights = inverse_volatility_weights(vol, members={"A", "B", "C"})
    assert np.isclose(weights["A"], 4 / 7)
    assert np.isclose(weights["B"], 2 / 7)
    assert np.isclose(weights["C"], 1 / 7)


def test_only_selected_members_are_weighted():
    vol = pd.Series({"A": 0.10, "B": 0.20, "C": 0.40, "D": 0.05})
    weights = inverse_volatility_weights(vol, members={"A", "B"})
    assert set(weights.index) == {"A", "B"}


def test_near_zero_volatility_dominates_weight():
    # documents the concentration risk flagged in the open decisions log:
    # a near-zero vol stock can swamp the index if not guarded against
    vol = pd.Series({"A": 0.001, "B": 0.20, "C": 0.20})
    weights = inverse_volatility_weights(vol, members={"A", "B", "C"})
    assert weights["A"] > 0.9
