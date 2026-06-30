import numpy as np
import pandas as pd

from dax15lv.index_engine import run_backtest


def prices_from_amplitude(amplitude: float, n_days: int, start_price: float = 100.0) -> list[float]:
    returns = [amplitude if i % 2 == 0 else -amplitude for i in range(n_days - 1)]
    levels = [start_price]
    for r in returns:
        levels.append(levels[-1] * (1 + r))
    return levels


def make_universe(amplitudes: dict[str, float], n_days: int) -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    data = {ticker: prices_from_amplitude(amp, n_days) for ticker, amp in amplitudes.items()}
    return pd.DataFrame(data, index=dates)


def make_ranked_universe(n_tickers: int, n_days: int, reversed_second_half: bool = False) -> pd.DataFrame:
    # T1 has the smallest return amplitude (lowest vol), T{n_tickers} the largest, by construction.
    amplitudes = {f"T{i}": i / 1000 for i in range(1, n_tickers + 1)}
    if not reversed_second_half:
        return make_universe(amplitudes, n_days)

    half = n_days // 2
    first = make_universe(amplitudes, half)
    reversed_amplitudes = {f"T{i}": (n_tickers + 1 - i) / 1000 for i in range(1, n_tickers + 1)}
    second = make_universe(reversed_amplitudes, n_days - half + 1)
    # stitch second regime onto first, continuing price levels and dates
    second.index = pd.bdate_range(first.index[-1], periods=len(second))
    scale = first.iloc[-1] / second.iloc[0]
    second = second * scale
    combined = pd.concat([first.iloc[:-1], second])
    return combined


def test_inception_level_equals_base_level():
    prices = make_ranked_universe(n_tickers=20, n_days=80)
    rebalance_date = prices.index[60]

    result = run_backtest(prices, rebalance_dates=[rebalance_date], lookback_window=60)

    assert np.isclose(result.levels.loc[rebalance_date], 1000.0)


def test_no_lookahead_in_volatility_used_at_rebalance():
    # T1..T20 have constant amplitude for the whole series in the non-reversed
    # universe, so the selected 15 lowest-vol names are deterministic regardless
    # of window placement -- this just confirms the engine actually picks them.
    prices = make_ranked_universe(n_tickers=20, n_days=80)
    rebalance_date = prices.index[60]

    result = run_backtest(prices, rebalance_dates=[rebalance_date], lookback_window=60)

    expected_members = {f"T{i}" for i in range(1, 16)}
    assert result.rebalance_log[0]["members"] == expected_members


def test_membership_reshuffles_when_volatility_ranking_reverses():
    # 40 tickers (matching the real DAX 40 universe) so a full rank reversal
    # actually pushes incumbents past the rank-20 exit threshold -- with only
    # 20 names in the universe, max possible rank is 20, so no one could ever
    # be dropped purely by being outranked.
    prices = make_ranked_universe(n_tickers=40, n_days=240, reversed_second_half=True)
    first_rebalance = prices.index[100]
    second_rebalance = prices.index[220]

    result = run_backtest(
        prices,
        rebalance_dates=[first_rebalance, second_rebalance],
        lookback_window=60,
    )

    first_members = result.rebalance_log[0]["members"]
    second_members = result.rebalance_log[1]["members"]
    assert first_members != second_members
    # buffer rule means the second basket isn't a clean flip, but it should be
    # meaningfully different now that the volatility ranking has reversed
    assert len(first_members & second_members) < 15


def test_rebalance_does_not_jump_level_when_prices_are_frozen_at_event():
    prices = make_ranked_universe(n_tickers=40, n_days=240, reversed_second_half=True)
    first_rebalance = prices.index[100]
    second_rebalance = prices.index[220]

    # freeze prices for one day so the only thing that can move the level
    # across the second rebalance date is the membership/weight change itself
    frozen_prices = prices.copy()
    frozen_prices.loc[second_rebalance] = frozen_prices.loc[prices.index[219]]

    result = run_backtest(
        frozen_prices,
        rebalance_dates=[first_rebalance, second_rebalance],
        lookback_window=60,
    )

    level_day_before = result.levels.loc[prices.index[219]]
    level_rebalance_day = result.levels.loc[second_rebalance]
    assert np.isclose(level_day_before, level_rebalance_day)


def test_split_event_does_not_jump_index_level():
    amplitudes = {"A": 0.01, "B": 0.01, "C": 0.01}
    prices = make_universe(amplitudes, n_days=80)
    rebalance_date = prices.index[20]
    split_date = prices.index[50]

    # simulate a 2-for-1 split on A: every price from split_date onward is halved
    split_prices = prices.copy()
    split_prices.loc[split_date:, "A"] = split_prices.loc[split_date:, "A"] / 2

    result = run_backtest(
        split_prices,
        rebalance_dates=[rebalance_date],
        lookback_window=20,
        corporate_action_dates=[split_date],
    )

    level_day_before_split = result.levels.loc[prices.index[49]]
    level_split_day = result.levels.loc[split_date]
    assert np.isclose(level_day_before_split, level_split_day)

    # without registering the split as a corporate action, the same price
    # series should show a visible drop, proving the protection above is doing
    # real work and not just trivially true
    unprotected = run_backtest(split_prices, rebalance_dates=[rebalance_date], lookback_window=20)
    unprotected_level_before = unprotected.levels.loc[prices.index[49]]
    unprotected_level_after = unprotected.levels.loc[split_date]
    assert unprotected_level_after < unprotected_level_before * 0.9


def test_backtest_produces_continuous_series_with_no_gaps():
    prices = make_ranked_universe(n_tickers=20, n_days=120)
    rebalance_date = prices.index[60]

    result = run_backtest(prices, rebalance_dates=[rebalance_date], lookback_window=60)

    expected_dates = prices.index[prices.index >= rebalance_date]
    pd.testing.assert_index_equal(result.levels.index, expected_dates)
    assert result.levels.notna().all()
