import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change()


def trailing_volatility(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    returns = daily_returns(prices)
    # stdev of daily returns scales to annual stdev by sqrt(trading days/year)
    return returns.rolling(window=window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def trailing_volatility_asof(
    prices: pd.DataFrame, asof_date, window: int
) -> pd.Series:
    history = prices.loc[:asof_date]
    returns = daily_returns(history).tail(window)
    return returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
