CREATE TABLE IF NOT EXISTS broker_orders (
    id SERIAL PRIMARY KEY,
    broker VARCHAR(32) NOT NULL DEFAULT 'alpaca_paper',
    client_order_id VARCHAR(128) UNIQUE,
    external_order_id VARCHAR(128),
    symbol VARCHAR(20) NOT NULL,
    side VARCHAR(16) NOT NULL,
    order_type VARCHAR(32) NOT NULL DEFAULT 'market',
    qty NUMERIC(14, 4),
    notional NUMERIC(14, 2),
    stop_price NUMERIC(12, 4),
    filled_avg_price NUMERIC(14, 4),
    status VARCHAR(32) NOT NULL,
    reason VARCHAR(255),
    raw_response JSONB,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_broker_orders_symbol_created
    ON broker_orders (symbol, created_at DESC);
