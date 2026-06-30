-- DAX 15 Low Volatility Index — database schema
-- All six tables in pipeline order: raw → adjusted → rebalance decisions → index levels

CREATE TABLE raw_prices (
    ticker      TEXT            NOT NULL,
    price_date  DATE            NOT NULL,
    close       NUMERIC(18, 6)  NOT NULL,
    PRIMARY KEY (ticker, price_date)
);

CREATE TABLE corporate_actions (
    id                SERIAL          PRIMARY KEY,
    ticker            TEXT            NOT NULL,
    action_date       DATE            NOT NULL,
    action_type       TEXT            NOT NULL,   -- 'split' | 'dividend'
    adjustment_factor NUMERIC(18, 8)  NOT NULL,   -- multiply pre-action prices by this
    raw_value         NUMERIC(18, 6),              -- split ratio or cash dividend amount
    UNIQUE (ticker, action_date, action_type)
);

CREATE TABLE adjusted_prices (
    ticker      TEXT            NOT NULL,
    price_date  DATE            NOT NULL,
    close_adj   NUMERIC(18, 6)  NOT NULL,
    return_1d   NUMERIC(12, 8),                    -- NULL for first observation per ticker
    PRIMARY KEY (ticker, price_date)
);

CREATE TABLE rebalances (
    id              SERIAL          PRIMARY KEY,
    rebalance_date  DATE            NOT NULL UNIQUE,
    divisor         NUMERIC(20, 8)  NOT NULL,
    lookback_days   SMALLINT        NOT NULL        -- 252 = 12m window, 126 = 6m window
);

-- One row per constituent per rebalance.
-- shares is stored so index level can be reconstructed purely from DB:
--   level = SUM(shares * price) / divisor
CREATE TABLE rebalance_constituents (
    rebalance_id  INT             NOT NULL REFERENCES rebalances(id),
    ticker        TEXT            NOT NULL,
    vol_rank      SMALLINT        NOT NULL,   -- 1 = lowest volatility in universe
    trailing_vol  NUMERIC(10, 6)  NOT NULL,   -- annualised stdev used at this rebalance
    weight        NUMERIC(10, 8)  NOT NULL,   -- inverse-vol weight, sums to 1.0 across basket
    shares        NUMERIC(18, 8)  NOT NULL,   -- weight / price at rebalance date
    PRIMARY KEY (rebalance_id, ticker)
);

-- Daily index level time series.
-- level_pr = price-return index.
-- level_tr = total-return index (NULL until Phase 2 dividend reinvestment is wired up).
CREATE TABLE index_levels (
    price_date  DATE            NOT NULL PRIMARY KEY,
    level_pr    NUMERIC(14, 4)  NOT NULL,
    level_tr    NUMERIC(14, 4)
);
