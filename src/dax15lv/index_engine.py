from dataclasses import dataclass

import pandas as pd

from .divisor import continuity_divisor, index_level, market_value, rebase_divisor, shares_from_weights
from .selection import select_constituents
from .volatility import trailing_volatility_asof
from .weighting import inverse_volatility_weights

DEFAULT_BASE_LEVEL = 1000.0


@dataclass
class IndexState:
    members: set[str]
    shares: pd.Series
    divisor: float


def rebalance(
    state: IndexState | None,
    prices: pd.Series,
    volatility: pd.Series,
    base_level: float = DEFAULT_BASE_LEVEL,
) -> IndexState:
    current_members = state.members if state is not None else set()
    new_members = select_constituents(volatility, current_members)
    weights = inverse_volatility_weights(volatility, new_members)
    new_shares = shares_from_weights(weights, prices)

    if state is None:
        new_divisor = rebase_divisor(new_shares, prices, base_level)
    else:
        level_before = index_level(state.shares, prices, state.divisor)
        new_divisor = continuity_divisor(level_before, new_shares, prices)

    return IndexState(members=new_members, shares=new_shares, divisor=new_divisor)


def apply_corporate_action(state: IndexState, last_level: float, prices: pd.Series) -> IndexState:
    # membership and share counts are untouched by a split/dividend event —
    # only the divisor is re-pegged so the level doesn't jump on the action date.
    new_divisor = continuity_divisor(last_level, state.shares, prices)
    return IndexState(members=state.members, shares=state.shares, divisor=new_divisor)


@dataclass
class BacktestResult:
    levels: pd.Series
    rebalance_log: list[dict]


def run_backtest(
    price_history: pd.DataFrame,
    rebalance_dates,
    lookback_window: int,
    corporate_action_dates=None,
    base_level: float = DEFAULT_BASE_LEVEL,
) -> BacktestResult:
    rebalance_dates = set(rebalance_dates)
    corporate_action_dates = set(corporate_action_dates or [])
    state: IndexState | None = None
    levels = {}
    rebalance_log = []
    last_level = None

    for date in price_history.index:
        prices_today = price_history.loc[date]

        if state is not None and date in corporate_action_dates:
            state = apply_corporate_action(state, last_level, prices_today)

        if date in rebalance_dates:
            vol_asof = trailing_volatility_asof(price_history, date, lookback_window)
            state = rebalance(state, prices_today, vol_asof, base_level)
            mv = market_value(state.shares, prices_today)
            rebalance_log.append(
                {
                    "date": date,
                    "members": set(state.members),
                    "weights": (state.shares * prices_today.loc[state.shares.index]) / mv,
                    "divisor": state.divisor,
                }
            )

        if state is not None:
            last_level = index_level(state.shares, prices_today, state.divisor)
            levels[date] = last_level

    return BacktestResult(levels=pd.Series(levels, name="index_level"), rebalance_log=rebalance_log)
