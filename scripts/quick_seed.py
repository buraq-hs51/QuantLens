#!/usr/bin/env python3
"""Quick data seeding without full src imports."""

import random
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import numpy as np

project_root = Path(__file__).parent.parent


def generate_ohlcv(base_price: float, days: int, volatility: float = 0.02):
    """Generate synthetic OHLCV data."""
    dates = [datetime.now().date() - timedelta(days=i) for i in range(days)]
    dates.reverse()
    
    prices = [base_price]
    for _ in range(days - 1):
        change = random.gauss(0.0002, volatility)
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)
    
    data = []
    for i, (date, close) in enumerate(zip(dates, prices)):
        daily_vol = abs(random.gauss(0, volatility))
        high = close * (1 + daily_vol)
        low = close * (1 - daily_vol)
        open_price = close * (1 + random.gauss(0, daily_vol / 2))
        volume = int(random.uniform(1_000_000, 10_000_000))
        
        data.append({
            "date": date,
            "open": round(open_price, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "close": round(close, 2),
            "volume": volume,
        })
    
    return data


def main():
    print("=" * 60)
    print("NL2SQL - Quick Data Seeding")
    print("=" * 60)
    
    db_path = project_root / "data" / "warehouse.duckdb"
    conn = duckdb.connect(str(db_path))
    
    # Seed indices
    indices_config = [
        {"symbol": "STI", "name": "Straits Times Index", "base": 3250, "vol": 0.012},
        {"symbol": "SPX", "name": "S&P 500", "base": 5100, "vol": 0.015},
        {"symbol": "NDX", "name": "NASDAQ 100", "base": 18500, "vol": 0.02},
        {"symbol": "DJI", "name": "Dow Jones", "base": 42000, "vol": 0.012},
    ]
    
    print("\nSeeding index data (90 days)...")
    for idx_cfg in indices_config:
        data = generate_ohlcv(idx_cfg["base"], 90, idx_cfg["vol"])
        df = pd.DataFrame(data)
        df["symbol"] = idx_cfg["symbol"]
        
        conn.execute(f"DELETE FROM indices WHERE symbol = '{idx_cfg['symbol']}'")
        conn.execute("INSERT INTO indices SELECT symbol, date, open, high, low, close, volume FROM df")
        print(f"  ✓ {idx_cfg['symbol']}: {len(df)} rows")
    
    # Seed sample stocks
    stocks_config = [
        {"symbol": "AAPL", "name": "Apple Inc", "sector": "Technology", "base": 185, "vol": 0.018},
        {"symbol": "MSFT", "name": "Microsoft", "sector": "Technology", "base": 420, "vol": 0.016},
        {"symbol": "GOOGL", "name": "Alphabet", "sector": "Technology", "base": 175, "vol": 0.02},
        {"symbol": "D05.SI", "name": "DBS Group", "sector": "Financials", "base": 38, "vol": 0.015},
        {"symbol": "O39.SI", "name": "OCBC Bank", "sector": "Financials", "base": 14.5, "vol": 0.012},
    ]
    
    print("\nSeeding stock data (90 days)...")
    for stock_cfg in stocks_config:
        # Add to securities master
        conn.execute(f"""
            INSERT OR REPLACE INTO securities_master (symbol, name, sector, is_active)
            VALUES ('{stock_cfg['symbol']}', '{stock_cfg['name']}', '{stock_cfg['sector']}', TRUE)
        """)
        
        # Add market data
        data = generate_ohlcv(stock_cfg["base"], 90, stock_cfg["vol"])
        df = pd.DataFrame(data)
        df["symbol"] = stock_cfg["symbol"]
        df["adjusted_close"] = df["close"]
        
        conn.execute(f"DELETE FROM market_data_daily WHERE symbol = '{stock_cfg['symbol']}'")
        conn.execute("INSERT INTO market_data_daily SELECT symbol, date, open, high, low, close, volume, adjusted_close FROM df")
        print(f"  ✓ {stock_cfg['symbol']}: {len(df)} rows")
    
    # Seed technical indicators
    print("\nSeeding technical indicators...")
    for stock_cfg in stocks_config[:3]:  # Just first 3 stocks
        dates = [(datetime.now().date() - timedelta(days=i)) for i in range(30)]
        
        for date in dates:
            rsi = random.uniform(30, 70)
            macd = random.uniform(-2, 2)
            conn.execute(f"""
                INSERT OR REPLACE INTO technical_indicators 
                (symbol, date, rsi_14, macd, macd_signal, macd_histogram, sma_20, sma_50)
                VALUES ('{stock_cfg['symbol']}', '{date}', {rsi}, {macd}, {macd * 0.8}, {macd * 0.2}, 
                        {stock_cfg['base']}, {stock_cfg['base'] * 0.98})
            """)
        print(f"  ✓ {stock_cfg['symbol']}: 30 indicator rows")
    
    # Summary
    print("\n" + "=" * 60)
    print("Data seeding complete! Summary:")
    print("=" * 60)
    
    tables = ["indices", "market_data_daily", "securities_master", "technical_indicators"]
    for table in tables:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count} rows")
    
    conn.close()
    print("\n✓ All done!")


if __name__ == "__main__":
    main()
