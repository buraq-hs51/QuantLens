#!/usr/bin/env python3
"""Quick database initialization without full src imports."""

import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import duckdb


def main():
    """Initialize database with core tables."""
    print("=" * 60)
    print("NL2SQL - Quick Database Initialization")
    print("=" * 60)
    
    db_path = project_root / "data" / "warehouse.duckdb"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"\nDatabase path: {db_path}")
    
    conn = duckdb.connect(str(db_path))
    
    # Create core tables
    tables_sql = """
    -- Securities Master
    CREATE TABLE IF NOT EXISTS securities_master (
        symbol VARCHAR PRIMARY KEY,
        name VARCHAR,
        sector VARCHAR,
        industry VARCHAR,
        exchange VARCHAR,
        currency VARCHAR DEFAULT 'USD',
        is_active BOOLEAN DEFAULT TRUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Market Data Daily
    CREATE TABLE IF NOT EXISTS market_data_daily (
        symbol VARCHAR,
        date DATE,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        volume BIGINT,
        adjusted_close DOUBLE,
        PRIMARY KEY (symbol, date)
    );

    -- Index Data
    CREATE TABLE IF NOT EXISTS indices (
        symbol VARCHAR,
        date DATE,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        volume BIGINT,
        PRIMARY KEY (symbol, date)
    );

    -- Technical Indicators Cache
    CREATE TABLE IF NOT EXISTS technical_indicators (
        symbol VARCHAR,
        date DATE,
        rsi_14 DOUBLE,
        macd DOUBLE,
        macd_signal DOUBLE,
        macd_histogram DOUBLE,
        bb_upper DOUBLE,
        bb_middle DOUBLE,
        bb_lower DOUBLE,
        sma_20 DOUBLE,
        sma_50 DOUBLE,
        sma_200 DOUBLE,
        atr_14 DOUBLE,
        PRIMARY KEY (symbol, date)
    );

    -- Risk Metrics
    CREATE TABLE IF NOT EXISTS risk_metrics (
        symbol VARCHAR,
        date DATE,
        volatility_20d DOUBLE,
        volatility_60d DOUBLE,
        var_95 DOUBLE,
        var_99 DOUBLE,
        sharpe_ratio DOUBLE,
        sortino_ratio DOUBLE,
        max_drawdown DOUBLE,
        beta DOUBLE,
        alpha DOUBLE,
        PRIMARY KEY (symbol, date)
    );

    -- Alerts
    CREATE TABLE IF NOT EXISTS alerts (
        id VARCHAR PRIMARY KEY,
        symbol VARCHAR,
        alert_type VARCHAR,
        threshold DOUBLE,
        is_active BOOLEAN DEFAULT TRUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    
    for stmt in tables_sql.split(';'):
        stmt = stmt.strip()
        if stmt:
            try:
                conn.execute(stmt)
            except Exception as e:
                print(f"Warning: {e}")
    
    print("\n✓ Tables created successfully!")
    
    # Show tables
    result = conn.execute("SHOW TABLES").fetchall()
    print("\nCreated tables:")
    for table in result:
        print(f"  - {table[0]}")
    
    conn.close()
    print("\n✓ Database initialization complete!")


if __name__ == "__main__":
    main()
