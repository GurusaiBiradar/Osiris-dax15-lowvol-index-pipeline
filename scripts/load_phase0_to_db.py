"""
Phase 1 load script — populate Postgres with Phase 0 synthetic data.

Generates the identical synthetic universe used in phase0_backtest.py,
runs the index engine, and bulk-inserts into all six tables.

Exit-criterion verification: after loading, reconstructs the index level
for the final date purely from DB data and compares it to the in-memory value.

Usage:
    python scripts/load_phase0_to_db.py

Requires DATABASE_URL in .env (or set in the environment).
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dax15lv.index_engine import run_backtest
from dax15lv.selection import rank_by_volatility
from dax15lv.volatility import trailing_volatility_asof

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    sys.exit("ERROR: DATABASE_URL is not set. Copy .env.example to .env and fill it in.")

# ─── Synthetic universe (identical to phase0_backtest.py) ─────────────────────

SEED = 42
N_TICKERS = 40
N_YEARS = 3
TRADING_DAYS_PER_YEAR = 252
N_DAYS = N_YEARS * TRADING_DAYS_PER_YEAR
SPLIT_TICKER = "T01"
SPLIT_DAY_OFFSET = N_DAYS // 2
BASE_LEVEL = 1000.0
LOOKBACK_DAYS = TRADING_DAYS_PER_YEAR  # 12-month window

rng = np.random.default_rng(SEED)
tickers = [f"T{i:02d}" for i in range(1, N_TICKERS + 1)]
target_vols = np.linspace(0.10, 0.45, N_TICKERS)
daily_vols = target_vols / np.sqrt(TRADING_DAYS_PER_YEAR)
dates = pd.bdate_range("2021-01-04", periods=N_DAYS)
daily_returns_arr = rng.normal(loc=0.0, scale=daily_vols, size=(N_DAYS - 1, N_TICKERS))
price_matrix = np.ones((N_DAYS, N_TICKERS)) * 100.0
for t in range(1, N_DAYS):
    price_matrix[t] = price_matrix[t - 1] * (1 + daily_returns_arr[t - 1])

prices_raw = pd.DataFrame(price_matrix, index=dates, columns=tickers)

split_date = dates[SPLIT_DAY_OFFSET]
prices_adj = prices_raw.copy()
prices_adj.loc[split_date:, SPLIT_TICKER] = prices_adj.loc[split_date:, SPLIT_TICKER] / 2

monthly_ends = pd.date_range(dates[0], dates[-1], freq="BME").intersection(dates)
first_valid = dates[LOOKBACK_DAYS]
rebalance_dates = monthly_ends[monthly_ends >= first_valid]

print("Running index engine...")
result = run_backtest(
    prices_adj,
    rebalance_dates=rebalance_dates,
    lookback_window=LOOKBACK_DAYS,
    corporate_action_dates=[split_date],
    base_level=BASE_LEVEL,
)
print(f"  {len(result.rebalance_log)} rebalances, {len(result.levels)} daily levels")

# ─── Load ─────────────────────────────────────────────────────────────────────

print(f"\nConnecting to {DATABASE_URL[:40]}...")
conn = psycopg2.connect(DATABASE_URL)
cur = conn.cursor()

# Wipe in reverse FK order so we can re-run this script idempotently.
cur.execute(
    "TRUNCATE rebalance_constituents, rebalances, index_levels, "
    "adjusted_prices, corporate_actions, raw_prices RESTART IDENTITY CASCADE"
)

# 1. raw_prices
print("Loading raw_prices...", end=" ", flush=True)
raw_rows = [
    (ticker, date.date(), float(prices_raw.at[date, ticker]))
    for date in dates
    for ticker in tickers
]
execute_values(cur, "INSERT INTO raw_prices (ticker, price_date, close) VALUES %s", raw_rows, page_size=5000)
print(f"{len(raw_rows):,} rows")

# 2. corporate_actions  (single 2-for-1 split on T01)
print("Loading corporate_actions...", end=" ", flush=True)
execute_values(
    cur,
    "INSERT INTO corporate_actions (ticker, action_date, action_type, adjustment_factor, raw_value) VALUES %s",
    [(SPLIT_TICKER, split_date.date(), "split", 0.5, 2.0)],
)
print("1 row")

# 3. adjusted_prices  (pre-computed daily returns included)
print("Loading adjusted_prices...", end=" ", flush=True)
adj_rows = []
for ticker in tickers:
    series = prices_adj[ticker]
    ret = series.pct_change()
    for date in dates:
        adj_rows.append((
            ticker,
            date.date(),
            float(series.at[date]),
            None if pd.isna(ret.at[date]) else float(ret.at[date]),
        ))
execute_values(
    cur,
    "INSERT INTO adjusted_prices (ticker, price_date, close_adj, return_1d) VALUES %s",
    adj_rows,
    page_size=5000,
)
print(f"{len(adj_rows):,} rows")

# 4. rebalances + 5. rebalance_constituents
print("Loading rebalances and constituents...", end=" ", flush=True)
for entry in result.rebalance_log:
    cur.execute(
        "INSERT INTO rebalances (rebalance_date, divisor, lookback_days) VALUES (%s, %s, %s) RETURNING id",
        (entry["date"].date(), float(entry["divisor"]), LOOKBACK_DAYS),
    )
    rebalance_id = cur.fetchone()[0]

    vol_asof = trailing_volatility_asof(prices_adj, entry["date"], LOOKBACK_DAYS)
    ranks = rank_by_volatility(vol_asof)

    # entry["weights"] is a Series: (shares × price) / market_value
    # Since market_value = Σ(weight/price × price) = 1.0, shares = weights / price.
    weights: pd.Series = entry["weights"]
    constituent_rows = [
        (
            rebalance_id,
            ticker,
            int(ranks[ticker]),
            float(vol_asof[ticker]),
            float(weights[ticker]),
            float(weights[ticker]) / float(prices_adj.at[entry["date"], ticker]),
        )
        for ticker in weights.index
    ]
    execute_values(
        cur,
        "INSERT INTO rebalance_constituents "
        "(rebalance_id, ticker, vol_rank, trailing_vol, weight, shares) VALUES %s",
        constituent_rows,
    )
print(f"{len(result.rebalance_log)} rebalances × 15 constituents")

# 6. index_levels
print("Loading index_levels...", end=" ", flush=True)
level_rows = [
    (date.date(), float(level), None)
    for date, level in result.levels.items()
]
execute_values(
    cur,
    "INSERT INTO index_levels (price_date, level_pr, level_tr) VALUES %s",
    level_rows,
    page_size=2000,
)
print(f"{len(level_rows):,} rows")

conn.commit()

# ─── Verification ─────────────────────────────────────────────────────────────

print("\n── Verification ─────────────────────────────────────────────────────────")

cur.execute("SELECT COUNT(*) FROM rebalances")
n_reb = cur.fetchone()[0]
cur.execute("SELECT COUNT(*) FROM rebalance_constituents")
n_con = cur.fetchone()[0]
cur.execute("SELECT COUNT(*) FROM index_levels")
n_lev = cur.fetchone()[0]
print(f"  rebalances          : {n_reb}")
print(f"  rebalance_constituents: {n_con}  (expect {n_reb * 15})")
print(f"  index_levels        : {n_lev}")

# Reconstruct index level for the final date purely from the database.
# level = SUM(shares × close_adj) / divisor
last_date = result.levels.index[-1].date()
cur.execute(
    """
    SELECT SUM(rc.shares * ap.close_adj) / r.divisor
    FROM rebalance_constituents rc
    JOIN rebalances r ON r.id = rc.rebalance_id
    JOIN adjusted_prices ap ON ap.ticker = rc.ticker AND ap.price_date = %s
    WHERE r.rebalance_date = (
        SELECT MAX(rebalance_date) FROM rebalances WHERE rebalance_date <= %s
    )
    """,
    (last_date, last_date),
)
db_level = float(cur.fetchone()[0])
mem_level = float(result.levels.iloc[-1])
diff = abs(db_level - mem_level)

print(f"\n  Spot-check level on {last_date}:")
print(f"    DB reconstructed : {db_level:.4f}")
print(f"    In-memory        : {mem_level:.4f}")
print(f"    Difference       : {diff:.6f}  {'PASS' if diff < 0.01 else 'FAIL'}")

cur.close()
conn.close()
