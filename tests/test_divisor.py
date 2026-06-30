import numpy as np
import pandas as pd

from dax15lv.divisor import (
    continuity_divisor,
    index_level,
    market_value,
    rebase_divisor,
    shares_from_weights,
)


def test_inception_level_equals_base_level():
    weights = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    prices = pd.Series({"A": 100.0, "B": 50.0, "C": 20.0})
    shares = shares_from_weights(weights, prices)

    divisor = rebase_divisor(shares, prices, base_level=1000.0)
    level = index_level(shares, prices, divisor)

    assert np.isclose(level, 1000.0)


def test_rebalance_does_not_jump_index_level():
    weights_old = pd.Series({"A": 0.5, "B": 0.5})
    prices_t0 = pd.Series({"A": 100.0, "B": 100.0})
    shares_old = shares_from_weights(weights_old, prices_t0)
    divisor_old = rebase_divisor(shares_old, prices_t0, base_level=1000.0)

    # prices move before the next rebalance date
    prices_t1 = pd.Series({"A": 120.0, "B": 90.0, "C": 50.0})
    level_before = index_level(shares_old, prices_t1, divisor_old)

    # rebalance: brand new basket/weights at the same t1 prices
    weights_new = pd.Series({"A": 0.2, "B": 0.3, "C": 0.5})
    shares_new = shares_from_weights(weights_new, prices_t1)
    divisor_new = continuity_divisor(level_before, shares_new, prices_t1)
    level_after = index_level(shares_new, prices_t1, divisor_new)

    assert np.isclose(level_after, level_before)
    assert divisor_new != divisor_old


def test_stock_split_does_not_jump_index_level():
    weights = pd.Series({"A": 0.5, "B": 0.5})
    prices_before = pd.Series({"A": 100.0, "B": 100.0})
    shares = shares_from_weights(weights, prices_before)
    divisor = rebase_divisor(shares, prices_before, base_level=1000.0)
    level_before_split = index_level(shares, prices_before, divisor)

    # A undergoes a 2-for-1 split: price halves, share count in the basket is untouched
    prices_after_split = prices_before.copy()
    prices_after_split["A"] = prices_before["A"] / 2

    # without a divisor fix, market value (and thus level) would have dropped ~25%
    naive_level = index_level(shares, prices_after_split, divisor)
    assert naive_level < level_before_split * 0.9

    new_divisor = continuity_divisor(level_before_split, shares, prices_after_split)
    level_after_split = index_level(shares, prices_after_split, new_divisor)

    assert np.isclose(level_after_split, level_before_split)
    assert new_divisor != divisor


def test_market_value_equals_sum_of_weights_at_construction_prices():
    weights = pd.Series({"A": 0.4, "B": 0.35, "C": 0.25})
    prices = pd.Series({"A": 80.0, "B": 60.0, "C": 30.0})
    shares = shares_from_weights(weights, prices)

    assert np.isclose(market_value(shares, prices), weights.sum())
