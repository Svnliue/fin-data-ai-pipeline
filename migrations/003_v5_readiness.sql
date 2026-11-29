ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS asset_type VARCHAR(20);
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS decision_code VARCHAR(32);
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS lock_reasons JSONB;
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS reasons JSONB;
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS risk_plan JSONB;

CREATE TABLE IF NOT EXISTS equity_snapshots (
    snapshot_date DATE PRIMARY KEY,
    effective_capital NUMERIC(14, 4) NOT NULL,
    mtm_equity NUMERIC(14, 4) NOT NULL,
    unrealized_pnl NUMERIC(14, 4) NOT NULL,
    realized_pnl NUMERIC(14, 4) NOT NULL,
    open_positions INTEGER NOT NULL DEFAULT 0,
    peak_equity NUMERIC(14, 4) NOT NULL,
    drawdown_pct NUMERIC(8, 4) NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS earnings_calendar (
    symbol VARCHAR(20) PRIMARY KEY,
    next_earnings_date DATE,
    fetched_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);
