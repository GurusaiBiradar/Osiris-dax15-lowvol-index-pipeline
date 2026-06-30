import pandas as pd

TARGET_SIZE = 15
ENTRY_RANK_THRESHOLD = 12
EXIT_RANK_THRESHOLD = 20


def rank_by_volatility(volatility: pd.Series) -> pd.Series:
    return volatility.rank(method="first", ascending=True).astype(int)


def select_constituents(volatility: pd.Series, current_members: set[str]) -> set[str]:
    ranks = rank_by_volatility(volatility)

    if not current_members:
        return set(ranks.sort_values().head(TARGET_SIZE).index)

    survivors = {t for t in current_members if ranks[t] <= EXIT_RANK_THRESHOLD}
    new_entrants = {t for t in ranks.index if t not in current_members and ranks[t] <= ENTRY_RANK_THRESHOLD}

    members = survivors | new_entrants

    if len(members) > TARGET_SIZE:
        # incumbents keep priority over entrants when trimming to target size
        ranked_survivors = sorted(survivors, key=lambda t: ranks[t])
        ranked_entrants = sorted(new_entrants, key=lambda t: ranks[t])
        ordered = ranked_survivors + [t for t in ranked_entrants if t not in survivors]
        members = set(ordered[:TARGET_SIZE])
    elif len(members) < TARGET_SIZE:
        backfill_pool = sorted(
            (t for t in ranks.index if t not in members),
            key=lambda t: ranks[t],
        )
        members |= set(backfill_pool[: TARGET_SIZE - len(members)])

    return members
