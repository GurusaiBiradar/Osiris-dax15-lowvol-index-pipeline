import pandas as pd

from dax15lv.selection import rank_by_volatility, select_constituents


def vol_from_ranks(rank_map: dict[str, int]) -> pd.Series:
    return pd.Series({t: float(r) for t, r in rank_map.items()})


def test_rank_by_volatility_ascending():
    vol = pd.Series({"A": 0.30, "B": 0.10, "C": 0.20})
    ranks = rank_by_volatility(vol)
    assert ranks["B"] == 1
    assert ranks["C"] == 2
    assert ranks["A"] == 3


def test_first_rebalance_selects_top_n_by_rank():
    vol = vol_from_ranks({f"T{i}": i for i in range(1, 21)})
    result = select_constituents(vol, current_members=set())
    assert result == {f"T{i}" for i in range(1, 16)}


def test_incumbent_survives_within_buffer_band():
    ranks = {f"T{i}": i for i in range(1, 15)}  # T1..T14 -> 1..14
    ranks.update({"T16": 15, "T17": 16, "T18": 17, "T15": 18, "T19": 19, "T20": 20})
    vol = vol_from_ranks(ranks)
    current_members = {f"T{i}" for i in range(1, 16)}

    result = select_constituents(vol, current_members)

    assert result == current_members  # T15 survives at rank 18; T16-18 don't qualify (rank > 12)


def test_incumbent_dropped_and_backfilled():
    ranks = {f"T{i}": i for i in range(1, 15)}  # T1..T14 -> 1..14
    ranks.update({"T16": 15, "T17": 16, "T18": 17, "T19": 18, "T20": 19, "T21": 20, "T15": 21})
    vol = vol_from_ranks(ranks)
    current_members = {f"T{i}" for i in range(1, 16)}

    result = select_constituents(vol, current_members)

    assert "T15" not in result  # rank 21 > exit threshold of 20
    assert "T16" in result  # best-ranked available backfills the vacated slot
    assert len(result) == 15


def test_trim_prioritizes_incumbents_over_new_entrants():
    ranks = {f"T{i}": i for i in range(1, 11)}  # T1..T10 -> 1..10
    ranks.update({"T16": 11, "T17": 12, "T11": 13, "T12": 14, "T13": 15, "T14": 16, "T15": 17})
    vol = vol_from_ranks(ranks)
    current_members = {f"T{i}" for i in range(1, 16)}

    result = select_constituents(vol, current_members)

    assert result == current_members  # T16/T17 outrank T11-15 but incumbents keep priority
