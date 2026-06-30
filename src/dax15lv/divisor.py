import pandas as pd


def shares_from_weights(weights: pd.Series, prices: pd.Series) -> pd.Series:
    return weights / prices.loc[weights.index]


def market_value(shares: pd.Series, prices: pd.Series) -> float:
    return (shares * prices.loc[shares.index]).sum()


def index_level(shares: pd.Series, prices: pd.Series, divisor: float) -> float:
    return market_value(shares, prices) / divisor


def rebase_divisor(shares: pd.Series, prices: pd.Series, base_level: float) -> float:
    return market_value(shares, prices) / base_level


def continuity_divisor(old_level: float, new_shares: pd.Series, prices: pd.Series) -> float:
    return market_value(new_shares, prices) / old_level
