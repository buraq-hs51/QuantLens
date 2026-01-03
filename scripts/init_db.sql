-- =============================================================================
-- InHouse-NL2SQL Database Initialization Script
-- =============================================================================
-- Creates sample trading database schema for testing
-- Run automatically on PostgreSQL container startup
-- =============================================================================

-- Create schema for trading data
CREATE SCHEMA IF NOT EXISTS trading;

-- Set search path
SET search_path TO trading, public;

-- =============================================================================
-- Core Trading Tables
-- =============================================================================

-- Trades table
CREATE TABLE IF NOT EXISTS trades (
    trade_id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    side VARCHAR(4) NOT NULL CHECK (side IN ('BUY', 'SELL')),
    quantity DECIMAL(18, 8) NOT NULL CHECK (quantity > 0),
    price DECIMAL(18, 8) NOT NULL CHECK (price > 0),
    notional DECIMAL(18, 2) GENERATED ALWAYS AS (quantity * price) STORED,
    trade_date DATE NOT NULL,
    trade_time TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT NOW(),
    strategy_id INTEGER,
    portfolio_id INTEGER,
    counterparty VARCHAR(100),
    venue VARCHAR(50),
    commission DECIMAL(12, 4) DEFAULT 0,
    status VARCHAR(20) DEFAULT 'FILLED' CHECK (status IN ('PENDING', 'FILLED', 'CANCELLED', 'REJECTED')),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for common queries
CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(symbol);
CREATE INDEX IF NOT EXISTS idx_trades_date ON trades(trade_date);
CREATE INDEX IF NOT EXISTS idx_trades_portfolio ON trades(portfolio_id);
CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy_id);

-- Positions table
CREATE TABLE IF NOT EXISTS positions (
    position_id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    quantity DECIMAL(18, 8) NOT NULL,
    average_price DECIMAL(18, 8) NOT NULL,
    market_value DECIMAL(18, 2),
    unrealized_pnl DECIMAL(18, 2),
    realized_pnl DECIMAL(18, 2) DEFAULT 0,
    portfolio_id INTEGER NOT NULL,
    position_date DATE NOT NULL,
    last_updated TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE(symbol, portfolio_id, position_date)
);

CREATE INDEX IF NOT EXISTS idx_positions_symbol ON positions(symbol);
CREATE INDEX IF NOT EXISTS idx_positions_portfolio ON positions(portfolio_id);
CREATE INDEX IF NOT EXISTS idx_positions_date ON positions(position_date);

-- Orders table
CREATE TABLE IF NOT EXISTS orders (
    order_id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    side VARCHAR(4) NOT NULL CHECK (side IN ('BUY', 'SELL')),
    order_type VARCHAR(20) NOT NULL CHECK (order_type IN ('MARKET', 'LIMIT', 'STOP', 'STOP_LIMIT')),
    quantity DECIMAL(18, 8) NOT NULL CHECK (quantity > 0),
    limit_price DECIMAL(18, 8),
    stop_price DECIMAL(18, 8),
    filled_quantity DECIMAL(18, 8) DEFAULT 0,
    average_fill_price DECIMAL(18, 8),
    status VARCHAR(20) DEFAULT 'NEW' CHECK (status IN ('NEW', 'PARTIAL', 'FILLED', 'CANCELLED', 'REJECTED', 'EXPIRED')),
    strategy_id INTEGER,
    portfolio_id INTEGER,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    expires_at TIMESTAMP WITH TIME ZONE
);

CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders(symbol);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);
CREATE INDEX IF NOT EXISTS idx_orders_created ON orders(created_at);

-- Daily prices table
CREATE TABLE IF NOT EXISTS daily_prices (
    price_id SERIAL PRIMARY KEY,
    symbol VARCHAR(20) NOT NULL,
    price_date DATE NOT NULL,
    open_price DECIMAL(18, 8) NOT NULL,
    high_price DECIMAL(18, 8) NOT NULL,
    low_price DECIMAL(18, 8) NOT NULL,
    close_price DECIMAL(18, 8) NOT NULL,
    adjusted_close DECIMAL(18, 8),
    volume BIGINT,
    vwap DECIMAL(18, 8),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    UNIQUE(symbol, price_date)
);

CREATE INDEX IF NOT EXISTS idx_prices_symbol ON daily_prices(symbol);
CREATE INDEX IF NOT EXISTS idx_prices_date ON daily_prices(price_date);
CREATE INDEX IF NOT EXISTS idx_prices_symbol_date ON daily_prices(symbol, price_date);

-- Portfolios table
CREATE TABLE IF NOT EXISTS portfolios (
    portfolio_id SERIAL PRIMARY KEY,
    portfolio_name VARCHAR(100) NOT NULL UNIQUE,
    description TEXT,
    inception_date DATE NOT NULL DEFAULT CURRENT_DATE,
    benchmark VARCHAR(20),
    currency VARCHAR(3) DEFAULT 'USD',
    status VARCHAR(20) DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'INACTIVE', 'CLOSED')),
    aum DECIMAL(18, 2) DEFAULT 0,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Strategies table
CREATE TABLE IF NOT EXISTS strategies (
    strategy_id SERIAL PRIMARY KEY,
    strategy_name VARCHAR(100) NOT NULL UNIQUE,
    strategy_type VARCHAR(50) NOT NULL CHECK (strategy_type IN ('MOMENTUM', 'MEAN_REVERSION', 'ARBITRAGE', 'MARKET_MAKING', 'TREND_FOLLOWING', 'STATISTICAL_ARB')),
    description TEXT,
    status VARCHAR(20) DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE', 'PAUSED', 'STOPPED')),
    max_position_size DECIMAL(18, 2),
    max_drawdown DECIMAL(5, 4),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Performance metrics table
CREATE TABLE IF NOT EXISTS performance_metrics (
    metric_id SERIAL PRIMARY KEY,
    portfolio_id INTEGER REFERENCES portfolios(portfolio_id),
    strategy_id INTEGER REFERENCES strategies(strategy_id),
    metric_date DATE NOT NULL,
    daily_return DECIMAL(10, 6),
    cumulative_return DECIMAL(10, 6),
    volatility DECIMAL(10, 6),
    sharpe_ratio DECIMAL(8, 4),
    sortino_ratio DECIMAL(8, 4),
    max_drawdown DECIMAL(10, 6),
    win_rate DECIMAL(5, 4),
    profit_factor DECIMAL(8, 4),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_perf_portfolio ON performance_metrics(portfolio_id);
CREATE INDEX IF NOT EXISTS idx_perf_strategy ON performance_metrics(strategy_id);
CREATE INDEX IF NOT EXISTS idx_perf_date ON performance_metrics(metric_date);

-- =============================================================================
-- Insert Sample Data
-- =============================================================================

-- Sample portfolios
INSERT INTO portfolios (portfolio_name, description, inception_date, benchmark, aum) VALUES
('Alpha Fund', 'Long/short equity strategy', '2023-01-01', 'SPY', 100000000.00),
('Quant Momentum', 'Systematic momentum strategy', '2023-03-15', 'QQQ', 50000000.00),
('Market Neutral', 'Statistical arbitrage fund', '2022-06-01', 'SPY', 75000000.00)
ON CONFLICT (portfolio_name) DO NOTHING;

-- Sample strategies
INSERT INTO strategies (strategy_name, strategy_type, description, max_position_size, max_drawdown) VALUES
('Momentum Alpha', 'MOMENTUM', 'Cross-sectional momentum on large caps', 5000000.00, 0.15),
('Mean Rev 30D', 'MEAN_REVERSION', '30-day mean reversion on tech stocks', 2000000.00, 0.10),
('Stat Arb Pairs', 'STATISTICAL_ARB', 'Cointegrated pairs trading', 3000000.00, 0.12)
ON CONFLICT (strategy_name) DO NOTHING;

-- Sample trades
INSERT INTO trades (symbol, side, quantity, price, trade_date, trade_time, strategy_id, portfolio_id, venue, status) VALUES
('AAPL', 'BUY', 1000, 175.50, '2024-01-15', '2024-01-15 10:30:00-05', 1, 1, 'NYSE', 'FILLED'),
('GOOGL', 'BUY', 500, 140.25, '2024-01-15', '2024-01-15 11:15:00-05', 1, 1, 'NASDAQ', 'FILLED'),
('MSFT', 'SELL', 750, 375.00, '2024-01-16', '2024-01-16 14:45:00-05', 2, 2, 'NASDAQ', 'FILLED'),
('NVDA', 'BUY', 200, 550.00, '2024-01-17', '2024-01-17 09:35:00-05', 1, 1, 'NASDAQ', 'FILLED'),
('TSLA', 'SELL', 300, 220.50, '2024-01-17', '2024-01-17 15:55:00-05', 2, 3, 'NASDAQ', 'FILLED'),
('META', 'BUY', 400, 380.00, '2024-01-18', '2024-01-18 10:00:00-05', 1, 1, 'NASDAQ', 'FILLED'),
('AMZN', 'BUY', 600, 155.75, '2024-01-18', '2024-01-18 13:30:00-05', 1, 2, 'NASDAQ', 'FILLED'),
('JPM', 'SELL', 800, 172.25, '2024-01-19', '2024-01-19 11:45:00-05', 3, 3, 'NYSE', 'FILLED')
ON CONFLICT DO NOTHING;

-- Sample positions
INSERT INTO positions (symbol, quantity, average_price, market_value, unrealized_pnl, portfolio_id, position_date) VALUES
('AAPL', 1000, 175.50, 180500.00, 5000.00, 1, '2024-01-19'),
('GOOGL', 500, 140.25, 72000.00, 1875.00, 1, '2024-01-19'),
('NVDA', 200, 550.00, 115000.00, 5000.00, 1, '2024-01-19'),
('META', 400, 380.00, 155200.00, 3200.00, 1, '2024-01-19'),
('AMZN', 600, 155.75, 96000.00, 2550.00, 2, '2024-01-19'),
('MSFT', -750, 375.00, -286875.00, -1875.00, 2, '2024-01-19')
ON CONFLICT (symbol, portfolio_id, position_date) DO NOTHING;

-- Sample daily prices (last 5 days for major stocks)
INSERT INTO daily_prices (symbol, price_date, open_price, high_price, low_price, close_price, volume) VALUES
('AAPL', '2024-01-15', 174.00, 176.50, 173.50, 175.50, 55000000),
('AAPL', '2024-01-16', 175.50, 178.00, 175.00, 177.25, 48000000),
('AAPL', '2024-01-17', 177.25, 179.50, 176.50, 178.75, 52000000),
('AAPL', '2024-01-18', 178.75, 181.00, 178.00, 180.00, 61000000),
('AAPL', '2024-01-19', 180.00, 181.50, 179.00, 180.50, 47000000),
('GOOGL', '2024-01-15', 139.50, 141.00, 139.00, 140.25, 25000000),
('GOOGL', '2024-01-16', 140.25, 142.50, 140.00, 141.75, 28000000),
('GOOGL', '2024-01-17', 141.75, 143.50, 141.00, 143.00, 31000000),
('GOOGL', '2024-01-18', 143.00, 144.50, 142.50, 144.00, 27000000),
('GOOGL', '2024-01-19', 144.00, 145.00, 143.00, 144.00, 24000000),
('NVDA', '2024-01-15', 545.00, 555.00, 543.00, 550.00, 42000000),
('NVDA', '2024-01-16', 550.00, 560.00, 548.00, 558.00, 45000000),
('NVDA', '2024-01-17', 558.00, 565.00, 555.00, 562.00, 48000000),
('NVDA', '2024-01-18', 562.00, 575.00, 560.00, 572.00, 55000000),
('NVDA', '2024-01-19', 572.00, 578.00, 570.00, 575.00, 51000000)
ON CONFLICT (symbol, price_date) DO NOTHING;

-- =============================================================================
-- Create Views for Common Queries
-- =============================================================================

-- Daily P&L view
CREATE OR REPLACE VIEW daily_pnl AS
SELECT 
    t.trade_date,
    t.portfolio_id,
    p.portfolio_name,
    SUM(CASE WHEN t.side = 'BUY' THEN -t.quantity * t.price ELSE t.quantity * t.price END) as daily_pnl
FROM trades t
JOIN portfolios p ON t.portfolio_id = p.portfolio_id
WHERE t.status = 'FILLED'
GROUP BY t.trade_date, t.portfolio_id, p.portfolio_name
ORDER BY t.trade_date DESC;

-- Position summary view
CREATE OR REPLACE VIEW position_summary AS
SELECT 
    p.portfolio_name,
    pos.symbol,
    pos.quantity,
    pos.average_price,
    pos.market_value,
    pos.unrealized_pnl,
    CASE WHEN pos.quantity > 0 THEN 'LONG' ELSE 'SHORT' END as position_type
FROM positions pos
JOIN portfolios p ON pos.portfolio_id = p.portfolio_id
WHERE pos.position_date = (SELECT MAX(position_date) FROM positions)
ORDER BY p.portfolio_name, ABS(pos.market_value) DESC;

-- Grant permissions
GRANT USAGE ON SCHEMA trading TO PUBLIC;
GRANT SELECT ON ALL TABLES IN SCHEMA trading TO PUBLIC;

-- Print confirmation
DO $$
BEGIN
    RAISE NOTICE 'Database initialization completed successfully!';
    RAISE NOTICE 'Schema: trading';
    RAISE NOTICE 'Tables created: trades, positions, orders, daily_prices, portfolios, strategies, performance_metrics';
END $$;
