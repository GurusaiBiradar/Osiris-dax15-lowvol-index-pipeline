import numpy as np
import pandas as pd
import pytest

from dax15lv.volatility import TRADING_DAYS_PER_YEAR, daily_returns, trailing_volatility, trailing_volatility_asof


def prices_from_returns(returns: list[float], start_price: float = 100.0) -> pd.Series:
    dates = pd.bdate_range("2024-01-02", periods=len(returns) + 1)
    levels = [start_price]
    for r in returns:
        levels.append(levels[-1] * (1 + r))
    return pd.Series(levels, index=dates)


def test_daily_returns_matches_pct_change():
    prices = prices_from_returns([0.01, -0.02, 0.03])
    result = daily_returns(prices.to_frame("A"))["A"]
    expected = prices.pct_change()
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_zero_volatility_for_constant_prices():
    prices = pd.Series([100.0] * 10, index=pd.bdate_range("2024-01-02", periods=10))
    vol = trailing_volatility(prices.to_frame("A"), window=5)["A"]
    assert vol.dropna().eq(0.0).all()


def test_known_alternating_return_volatility():
    returns = [0.01, -0.01] * 5  # 10 returns, window will use the last 6
    prices = prices_from_returns(returns)
    window = 6
    vol = trailing_volatility(prices.to_frame("A"), window=window)["A"]

    last_window_returns = np.array(returns[-window:])
    expected = last_window_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    assert np.isclose(vol.iloc[-1], expected)


def test_nan_before_window_filled():
    returns = [0.01, -0.01, 0.02, -0.02]
    prices = prices_from_returns(returns)
    vol = trailing_volatility(prices.to_frame("A"), window=4)["A"]
    assert vol.iloc[:-1].isna().all()
    assert pd.notna(vol.iloc[-1])


def test_asof_matches_rolling_value():
    returns = [0.01, -0.015, 0.02, -0.005, 0.012, -0.018, 0.007]
    prices = prices_from_returns(returns)
    window = 4
    rolling = trailing_volatility(prices.to_frame("A"), window=window)["A"]

    asof_date = prices.index[5]
    snapshot = trailing_volatility_asof(prices.to_frame("A"), asof_date, window=window)["A"]

    assert np.isclose(snapshot, rolling.loc[asof_date])


def test_multi_column_independent_volatility():
    low_vol_returns = [0.001, -0.001] * 5
    high_vol_returns = [0.05, -0.05] * 5
    low_vol_prices = prices_from_returns(low_vol_returns)
    high_vol_prices = prices_from_returns(high_vol_returns)

    prices = pd.DataFrame({"LOW": low_vol_prices, "HIGH": high_vol_prices})
    vol = trailing_volatility(prices, window=6)

    assert vol["HIGH"].iloc[-1] > vol["LOW"].iloc[-1]
