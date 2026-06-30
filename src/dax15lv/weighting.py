import pandas as pd


def inverse_volatility_weights(volatility: pd.Series, members: set[str]) -> pd.Series:
    selected = volatility.loc[list(members)]
    inverse = 1.0 / selected
    return inverse / inverse.sum()
