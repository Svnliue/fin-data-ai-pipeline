ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS signal_context VARCHAR(16) NOT NULL DEFAULT 'RADAR';
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS outcome_5d_excess_pct NUMERIC(8, 2);
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS outcome_10d_excess_pct NUMERIC(8, 2);
ALTER TABLE signal_history ADD COLUMN IF NOT EXISTS outcome_hit VARCHAR(16);

ALTER TABLE signal_history DROP CONSTRAINT IF EXISTS signal_history_symbol_signal_date_key;
CREATE UNIQUE INDEX IF NOT EXISTS uq_signal_history_sym_date_ctx
    ON signal_history (symbol, signal_date, signal_context);

CREATE INDEX IF NOT EXISTS idx_market_news_symbol_pub
    ON market_news (symbol, COALESCE(published_at, created_at) DESC);
