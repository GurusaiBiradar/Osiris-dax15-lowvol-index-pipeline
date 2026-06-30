"""
Phase 0 backtest — DAX 15 Low Volatility Index (DAX15LV)

Generates a 3-year synthetic 40-ticker universe, runs the full index engine
at monthly rebalance frequency, and compares 12-month vs 6-month trailing
volatility lookback windows.  Outputs:
  - Console summary (index stats + per-window turnover report)
  - data/sample/phase0_backtest.png  (index level chart + drawdown chart)
  - data/sample/rebalance_log_12m.csv / rebalance_log_6m.csv

Run from repo root:
    python scripts/phase0_backtest.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless rendering — no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from dax15lv.index_engine import run_backtest

# ─── Configuration ────────────────────────────────────────────────────────────

SEED = 42
N_TICKERS = 40
N_YEARS = 3
TRADING_DAYS_PER_YEAR = 252
N_DAYS = N_YEARS * TRADING_DAYS_PER_YEAR
SPLIT_TICKER = "T01"   # simulated 2-for-1 split near midpoint of the backtest
SPLIT_DAY_OFFSET = N_DAYS // 2
BASE_LEVEL = 1000.0
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "sample"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_12M = TRADING_DAYS_PER_YEAR      # 252 trading days ≈ 12 months
WINDOW_6M  = TRADING_DAYS_PER_YEAR // 2 # 126 trading days ≈  6 months

# ─── Synthetic price universe ─────────────────────────────────────────────────

rng = np.random.default_rng(SEED)

tickers = [f"T{i:02d}" for i in range(1, N_TICKERS + 1)]
# Spread annualised vol targets evenly from 0.10 to 0.45.
# T01 (lowest vol target) will stay most stably inside the index.
target_vols = np.linspace(0.10, 0.45, N_TICKERS)
daily_vols = target_vols / np.sqrt(TRADING_DAYS_PER_YEAR)

dates = pd.bdate_range("2021-01-04", periods=N_DAYS)
daily_returns = rng.normal(loc=0.0, scale=daily_vols, size=(N_DAYS - 1, N_TICKERS))
price_matrix = np.ones((N_DAYS, N_TICKERS)) * 100.0
for t in range(1, N_DAYS):
    price_matrix[t] = price_matrix[t - 1] * (1 + daily_returns[t - 1])

prices = pd.DataFrame(price_matrix, index=dates, columns=tickers)

# ─── Inject a 2-for-1 split on T01 at the midpoint ──────────────────────────

split_date = dates[SPLIT_DAY_OFFSET]
split_prices = prices.copy()
split_prices.loc[split_date:, SPLIT_TICKER] = (
    split_prices.loc[split_date:, SPLIT_TICKER] / 2
)

# ─── Monthly rebalance schedule (last business day of each month) ─────────────

monthly_ends = (
    pd.date_range(dates[0], dates[-1], freq="BME")
    .intersection(dates)
)
# Drop the very first month if there isn't enough history for the 12m window
first_valid = dates[WINDOW_12M]
rebalance_dates = monthly_ends[monthly_ends >= first_valid]

# ─── Run backtests ────────────────────────────────────────────────────────────

print(f"Running 12-month lookback window (window={WINDOW_12M} days)…")
result_12m = run_backtest(
    split_prices,
    rebalance_dates=rebalance_dates,
    lookback_window=WINDOW_12M,
    corporate_action_dates=[split_date],
    base_level=BASE_LEVEL,
)

print(f"Running  6-month lookback window (window={WINDOW_6M} days)…")
result_6m = run_backtest(
    split_prices,
    rebalance_dates=rebalance_dates,
    lookback_window=WINDOW_6M,
    corporate_action_dates=[split_date],
    base_level=BASE_LEVEL,
)

# ─── Index-level continuity check at the split date ──────────────────────────

def level_jump_at(levels: pd.Series, date, all_dates: pd.DatetimeIndex) -> float:
    idx = all_dates.get_loc(date)
    day_before = all_dates[idx - 1]
    return abs(levels.loc[date] - levels.loc[day_before]) / levels.loc[day_before]

split_jump_12m = level_jump_at(result_12m.levels, split_date, dates)
split_jump_6m  = level_jump_at(result_6m.levels, split_date, dates)
print(f"\n── Split continuity check (should be ≈ 0.00%) ──")
print(f"  12m window: {split_jump_12m:.4%} jump on split date")
print(f"   6m window: {split_jump_6m:.4%} jump on split date")

# ─── Performance summary ──────────────────────────────────────────────────────

def perf_summary(levels: pd.Series, label: str) -> dict:
    total_return = (levels.iloc[-1] / levels.iloc[0]) - 1
    n_years = len(levels) / TRADING_DAYS_PER_YEAR
    annual_return = (1 + total_return) ** (1 / n_years) - 1
    rolling_max = levels.cummax()
    drawdown = (levels - rolling_max) / rolling_max
    max_dd = drawdown.min()
    return {
        "label": label,
        "start_level": levels.iloc[0],
        "end_level": levels.iloc[-1],
        "total_return": total_return,
        "annual_return": annual_return,
        "max_drawdown": max_dd,
    }

p12 = perf_summary(result_12m.levels, "12m")
p6  = perf_summary(result_6m.levels,  " 6m")

print("\n── Index performance summary ────────────────────────────────────")
for p in (p12, p6):
    print(
        f"  {p['label']}: {p['start_level']:.1f} → {p['end_level']:.1f} | "
        f"Total return: {p['total_return']:+.1%} | "
        f"Annual: {p['annual_return']:+.1%} | "
        f"Max DD: {p['max_drawdown']:.1%}"
    )

# ─── Turnover analysis ────────────────────────────────────────────────────────

def turnover_report(log: list[dict], label: str) -> pd.DataFrame:
    rows = []
    for i, entry in enumerate(log):
        prev_members = log[i - 1]["members"] if i > 0 else entry["members"]
        additions = len(entry["members"] - prev_members)
        removals  = len(prev_members - entry["members"])
        rows.append({"date": entry["date"], "additions": additions, "removals": removals})
    df = pd.DataFrame(rows)
    # first row has 0 turnover by construction (no previous basket to compare)
    df.loc[0, ["additions", "removals"]] = 0
    print(f"\n── Turnover: {label} window ({len(log)} rebalances) ───────────────")
    print(f"  Average additions/month : {df['additions'].mean():.2f}")
    print(f"  Average removals/month  : {df['removals'].mean():.2f}")
    print(f"  Max single-rebalance churn: {df['additions'].max()} in, {df['removals'].max()} out")
    return df

df_12m = turnover_report(result_12m.rebalance_log, "12m")
df_6m  = turnover_report(result_6m.rebalance_log,   "6m")

# Save rebalance logs
def log_to_csv(log: list[dict], path: Path):
    rows = []
    for entry in log:
        weights_str = ", ".join(
            f"{t}={w:.3f}" for t, w in sorted(entry["weights"].items())
        )
        rows.append({
            "date": entry["date"],
            "members": ", ".join(sorted(entry["members"])),
            "divisor": round(entry["divisor"], 6),
        })
    pd.DataFrame(rows).to_csv(path, index=False)

log_to_csv(result_12m.rebalance_log, OUTPUT_DIR / "rebalance_log_12m.csv")
log_to_csv(result_6m.rebalance_log,  OUTPUT_DIR / "rebalance_log_6m.csv")
print(f"\nRebalance logs saved to {OUTPUT_DIR}")

# ─── Chart: index levels + drawdown ──────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
fig.suptitle("DAX 15 Low Volatility Index — Phase 0 Synthetic Backtest", fontsize=13)

ax1.plot(result_12m.levels, label="12-month lookback", linewidth=1.2, color="#1f77b4")
ax1.plot(result_6m.levels,  label=" 6-month lookback", linewidth=1.0, color="#ff7f0e", alpha=0.8)
ax1.axvline(split_date, color="gray", linestyle="--", linewidth=0.8, label=f"Split ({SPLIT_TICKER})")
for entry in result_12m.rebalance_log:
    ax1.axvline(entry["date"], color="#1f77b4", linewidth=0.3, alpha=0.3)
ax1.set_ylabel("Index Level (base 1000)")
ax1.legend()
ax1.set_title("Index Level")

dd_12m = (result_12m.levels / result_12m.levels.cummax() - 1) * 100
dd_6m  = (result_6m.levels  / result_6m.levels.cummax()  - 1) * 100
ax2.fill_between(dd_12m.index, dd_12m, 0, alpha=0.4, color="#1f77b4", label="12m DD")
ax2.fill_between(dd_6m.index,  dd_6m,  0, alpha=0.3, color="#ff7f0e", label=" 6m DD")
ax2.set_ylabel("Drawdown (%)")
ax2.set_xlabel("Date")
ax2.legend(fontsize=8)
ax2.set_title("Drawdown")

plt.tight_layout()
chart_path = OUTPUT_DIR / "phase0_backtest.png"
plt.savefig(chart_path, dpi=150)
print(f"Chart saved to {chart_path}")
