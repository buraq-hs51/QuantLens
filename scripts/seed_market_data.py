"""Seed historical market data for indices, stocks, and crypto."""

import asyncio
from datetime import datetime, timedelta
from typing import Optional, List, Dict
import argparse
import logging
import random

try:
    import pandas as pd
    import numpy as np
except ImportError:
    pd = None
    np = None

try:
    import duckdb
except ImportError:
    duckdb = None

logger = logging.getLogger(__name__)


# Sample stock data for Singapore market (STI constituents)
SINGAPORE_STOCKS = [
    {"symbol": "D05.SI", "name": "DBS Group Holdings", "sector": "Financials", "weight": 15.5},
    {"symbol": "O39.SI", "name": "Oversea-Chinese Banking Corp", "sector": "Financials", "weight": 12.3},
    {"symbol": "U11.SI", "name": "United Overseas Bank", "sector": "Financials", "weight": 11.8},
    {"symbol": "Z74.SI", "name": "Singtel", "sector": "Communications", "weight": 8.2},
    {"symbol": "C38U.SI", "name": "CapitaLand Investment", "sector": "Real Estate", "weight": 5.1},
    {"symbol": "9CI.SI", "name": "CapitaLand Integrated Commercial Trust", "sector": "REITs", "weight": 4.2},
    {"symbol": "BN4.SI", "name": "Keppel Ltd", "sector": "Industrials", "weight": 3.8},
    {"symbol": "V03.SI", "name": "Venture Corporation", "sector": "Technology", "weight": 3.5},
    {"symbol": "Y92.SI", "name": "Thai Beverage", "sector": "Consumer Staples", "weight": 3.2},
    {"symbol": "U96.SI", "name": "Sembcorp Industries", "sector": "Utilities", "weight": 2.9},
]

# Major US stocks
US_STOCKS = [
    {"symbol": "AAPL", "name": "Apple Inc", "sector": "Technology", "weight": 7.1},
    {"symbol": "MSFT", "name": "Microsoft Corp", "sector": "Technology", "weight": 6.8},
    {"symbol": "GOOGL", "name": "Alphabet Inc", "sector": "Technology", "weight": 4.2},
    {"symbol": "AMZN", "name": "Amazon.com Inc", "sector": "Consumer Discretionary", "weight": 3.9},
    {"symbol": "NVDA", "name": "NVIDIA Corp", "sector": "Technology", "weight": 3.5},
    {"symbol": "META", "name": "Meta Platforms Inc", "sector": "Communications", "weight": 2.4},
    {"symbol": "TSLA", "name": "Tesla Inc", "sector": "Consumer Discretionary", "weight": 2.1},
    {"symbol": "JPM", "name": "JPMorgan Chase", "sector": "Financials", "weight": 1.8},
    {"symbol": "V", "name": "Visa Inc", "sector": "Financials", "weight": 1.5},
    {"symbol": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare", "weight": 1.4},
]

# Major indices
INDICES = [
    {"symbol": "STI", "name": "Straits Times Index", "base_price": 3200},
    {"symbol": "SPX", "name": "S&P 500", "base_price": 5800},
    {"symbol": "NDX", "name": "NASDAQ 100", "base_price": 20500},
    {"symbol": "DJI", "name": "Dow Jones Industrial Average", "base_price": 43000},
    {"symbol": "VIX", "name": "CBOE Volatility Index", "base_price": 15},
    {"symbol": "HSI", "name": "Hang Seng Index", "base_price": 19000},
    {"symbol": "NKY", "name": "Nikkei 225", "base_price": 38000},
]

# Crypto pairs
CRYPTO = [
    {"symbol": "BTC-USD", "name": "Bitcoin", "base_price": 95000},
    {"symbol": "ETH-USD", "name": "Ethereum", "base_price": 3500},
    {"symbol": "SOL-USD", "name": "Solana", "base_price": 200},
]


def generate_ohlcv(
    base_price: float,
    days: int,
    volatility: float = 0.02,
    trend: float = 0.0001,
    seed: Optional[int] = None
) -> pd.DataFrame:
    """
    Generate realistic OHLCV data using geometric Brownian motion.
    
    Args:
        base_price: Starting price
        days: Number of days
        volatility: Daily volatility (std dev of returns)
        trend: Daily drift (expected return)
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with date, open, high, low, close, volume
    """
    if np is None or pd is None:
        raise ImportError("numpy and pandas required")
    
    if seed:
        np.random.seed(seed)
    
    # Generate dates
    end_date = datetime.now().date()
    dates = pd.date_range(end=end_date, periods=days, freq="D")
    
    # Generate returns using GBM
    returns = np.random.normal(trend, volatility, days)
    
    # Add some autocorrelation for realism
    for i in range(1, len(returns)):
        returns[i] = 0.1 * returns[i-1] + 0.9 * returns[i]
    
    # Calculate prices
    prices = base_price * np.cumprod(1 + returns)
    
    # Generate OHLC from close prices
    intraday_vol = volatility * 0.5
    
    opens = prices * (1 + np.random.normal(0, intraday_vol * 0.3, days))
    highs = np.maximum(opens, prices) * (1 + np.abs(np.random.normal(0, intraday_vol, days)))
    lows = np.minimum(opens, prices) * (1 - np.abs(np.random.normal(0, intraday_vol, days)))
    
    # Ensure OHLC consistency
    highs = np.maximum(highs, np.maximum(opens, prices))
    lows = np.minimum(lows, np.minimum(opens, prices))
    
    # Generate volume (correlated with volatility)
    base_volume = 1e7
    volume_mult = np.abs(returns) / volatility + 0.5
    volumes = base_volume * volume_mult * (1 + np.random.uniform(-0.3, 0.3, days))
    
    return pd.DataFrame({
        "date": dates,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": prices,
        "volume": volumes.astype(int),
    })


class MarketDataSeeder:
    """Seed database with historical market data."""
    
    def __init__(self, db_path: str = "data/market_data.duckdb"):
        if duckdb is None:
            raise ImportError("duckdb required for database operations")
        
        self.db_path = db_path
        self.conn = None
    
    def connect(self) -> None:
        """Connect to database."""
        self.conn = duckdb.connect(self.db_path)
    
    def close(self) -> None:
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None
    
    def create_tables(self) -> None:
        """Create market data tables."""
        if not self.conn:
            self.connect()
        
        # Market data (OHLCV) table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS market_data (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                adj_close DOUBLE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (symbol, date)
            )
        """)
        
        # Securities master table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS securities (
                symbol VARCHAR PRIMARY KEY,
                name VARCHAR,
                asset_type VARCHAR,
                sector VARCHAR,
                exchange VARCHAR,
                currency VARCHAR,
                country VARCHAR,
                weight DOUBLE,
                is_active BOOLEAN DEFAULT TRUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Index constituents table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS index_constituents (
                index_symbol VARCHAR NOT NULL,
                stock_symbol VARCHAR NOT NULL,
                weight DOUBLE,
                effective_date DATE,
                PRIMARY KEY (index_symbol, stock_symbol)
            )
        """)
        
        # Indices table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS indices (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                PRIMARY KEY (symbol, date)
            )
        """)
        
        # Technical indicators cache table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS indicators_cache (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                indicator VARCHAR NOT NULL,
                value DOUBLE,
                params VARCHAR,
                PRIMARY KEY (symbol, date, indicator)
            )
        """)
        
        # Performance metrics table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                symbol VARCHAR NOT NULL,
                date DATE NOT NULL,
                return_1d DOUBLE,
                return_5d DOUBLE,
                return_20d DOUBLE,
                return_60d DOUBLE,
                return_ytd DOUBLE,
                volatility_20d DOUBLE,
                volatility_60d DOUBLE,
                sharpe_ratio DOUBLE,
                max_drawdown DOUBLE,
                PRIMARY KEY (symbol, date)
            )
        """)
        
        logger.info("Created market data tables")
    
    def seed_securities(self) -> None:
        """Seed securities master data."""
        if not self.conn:
            self.connect()
        
        # Insert Singapore stocks
        for stock in SINGAPORE_STOCKS:
            self.conn.execute("""
                INSERT OR REPLACE INTO securities 
                (symbol, name, asset_type, sector, exchange, currency, country, weight)
                VALUES (?, ?, 'stock', ?, 'SGX', 'SGD', 'SG', ?)
            """, [stock["symbol"], stock["name"], stock["sector"], stock["weight"]])
        
        # Insert US stocks
        for stock in US_STOCKS:
            self.conn.execute("""
                INSERT OR REPLACE INTO securities 
                (symbol, name, asset_type, sector, exchange, currency, country, weight)
                VALUES (?, ?, 'stock', ?, 'NYSE/NASDAQ', 'USD', 'US', ?)
            """, [stock["symbol"], stock["name"], stock["sector"], stock["weight"]])
        
        # Insert indices
        for index in INDICES:
            self.conn.execute("""
                INSERT OR REPLACE INTO securities 
                (symbol, name, asset_type, sector, exchange, currency, country, weight)
                VALUES (?, ?, 'index', 'Index', 'Multiple', 'USD', 'Global', 0)
            """, [index["symbol"], index["name"]])
        
        # Insert crypto
        for crypto in CRYPTO:
            self.conn.execute("""
                INSERT OR REPLACE INTO securities 
                (symbol, name, asset_type, sector, exchange, currency, country, weight)
                VALUES (?, ?, 'crypto', 'Cryptocurrency', 'Multiple', 'USD', 'Global', 0)
            """, [crypto["symbol"], crypto["name"]])
        
        logger.info("Seeded securities master data")
    
    def seed_index_constituents(self) -> None:
        """Seed index constituent mappings."""
        if not self.conn:
            self.connect()
        
        # STI constituents
        for stock in SINGAPORE_STOCKS:
            self.conn.execute("""
                INSERT OR REPLACE INTO index_constituents 
                (index_symbol, stock_symbol, weight, effective_date)
                VALUES ('STI', ?, ?, ?)
            """, [stock["symbol"], stock["weight"], datetime.now().date()])
        
        logger.info("Seeded index constituents")
    
    def seed_market_data(
        self,
        days: int = 365,
        stocks: bool = True,
        indices: bool = True,
        crypto: bool = True
    ) -> None:
        """
        Seed historical market data.
        
        Args:
            days: Number of days of history
            stocks: Include stocks
            indices: Include indices
            crypto: Include crypto
        """
        if not self.conn:
            self.connect()
        
        seed_counter = 42  # For reproducibility
        
        # Seed index data
        if indices:
            logger.info("Seeding index data...")
            for index in INDICES:
                volatility = 0.015 if index["symbol"] != "VIX" else 0.08
                data = generate_ohlcv(
                    base_price=index["base_price"],
                    days=days,
                    volatility=volatility,
                    trend=0.0002,
                    seed=seed_counter
                )
                seed_counter += 1
                
                for _, row in data.iterrows():
                    self.conn.execute("""
                        INSERT OR REPLACE INTO indices 
                        (symbol, date, open, high, low, close, volume)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, [
                        index["symbol"],
                        row["date"].date(),
                        row["open"],
                        row["high"],
                        row["low"],
                        row["close"],
                        int(row["volume"])
                    ])
                
                logger.info(f"  Seeded {index['symbol']}: {len(data)} days")
        
        # Seed stock data
        if stocks:
            logger.info("Seeding stock data...")
            
            all_stocks = SINGAPORE_STOCKS + US_STOCKS
            
            for stock in all_stocks:
                # Use weight as proxy for market cap / base price
                base_price = stock["weight"] * 10 + random.uniform(5, 50)
                
                data = generate_ohlcv(
                    base_price=base_price,
                    days=days,
                    volatility=0.025,
                    trend=0.0003,
                    seed=seed_counter
                )
                seed_counter += 1
                
                for _, row in data.iterrows():
                    self.conn.execute("""
                        INSERT OR REPLACE INTO market_data 
                        (symbol, date, open, high, low, close, volume, adj_close)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        stock["symbol"],
                        row["date"].date(),
                        row["open"],
                        row["high"],
                        row["low"],
                        row["close"],
                        int(row["volume"]),
                        row["close"]  # adj_close = close for simplicity
                    ])
                
                logger.info(f"  Seeded {stock['symbol']}: {len(data)} days")
        
        # Seed crypto data
        if crypto:
            logger.info("Seeding crypto data...")
            for coin in CRYPTO:
                data = generate_ohlcv(
                    base_price=coin["base_price"],
                    days=days,
                    volatility=0.04,  # Crypto is more volatile
                    trend=0.0005,
                    seed=seed_counter
                )
                seed_counter += 1
                
                for _, row in data.iterrows():
                    self.conn.execute("""
                        INSERT OR REPLACE INTO market_data 
                        (symbol, date, open, high, low, close, volume, adj_close)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, [
                        coin["symbol"],
                        row["date"].date(),
                        row["open"],
                        row["high"],
                        row["low"],
                        row["close"],
                        int(row["volume"]),
                        row["close"]
                    ])
                
                logger.info(f"  Seeded {coin['symbol']}: {len(data)} days")
        
        logger.info("Market data seeding complete!")
    
    def calculate_and_cache_indicators(self) -> None:
        """Calculate and cache common technical indicators."""
        if not self.conn:
            self.connect()
        
        try:
            from src.quant import IndicatorCalculator
        except ImportError:
            logger.warning("Cannot import IndicatorCalculator, skipping indicator caching")
            return
        
        calc = IndicatorCalculator()
        
        # Get all symbols
        symbols = self.conn.execute("""
            SELECT DISTINCT symbol FROM market_data 
            UNION 
            SELECT DISTINCT symbol FROM indices
        """).fetchall()
        
        for (symbol,) in symbols:
            try:
                # Get data for this symbol
                if symbol in [i["symbol"] for i in INDICES]:
                    data = self.conn.execute("""
                        SELECT date, open, high, low, close, volume 
                        FROM indices WHERE symbol = ? ORDER BY date
                    """, [symbol]).fetchdf()
                else:
                    data = self.conn.execute("""
                        SELECT date, open, high, low, close, volume 
                        FROM market_data WHERE symbol = ? ORDER BY date
                    """, [symbol]).fetchdf()
                
                if len(data) < 30:
                    continue
                
                # Calculate indicators
                result = calc.calculate_all(data, symbol=symbol, include_risk=True)
                
                # Cache key indicators
                indicators_to_cache = ["rsi", "macd", "volatility", "zscore", "sharpe"]
                date = data["date"].iloc[-1]
                
                for ind in indicators_to_cache:
                    if ind in result.indicators:
                        self.conn.execute("""
                            INSERT OR REPLACE INTO indicators_cache 
                            (symbol, date, indicator, value, params)
                            VALUES (?, ?, ?, ?, ?)
                        """, [symbol, date, ind, result.indicators[ind], "default"])
                
                logger.info(f"  Cached indicators for {symbol}")
                
            except Exception as e:
                logger.warning(f"Error caching indicators for {symbol}: {e}")
        
        logger.info("Indicator caching complete!")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of seeded data."""
        if not self.conn:
            self.connect()
        
        return {
            "securities_count": self.conn.execute(
                "SELECT COUNT(*) FROM securities"
            ).fetchone()[0],
            "market_data_rows": self.conn.execute(
                "SELECT COUNT(*) FROM market_data"
            ).fetchone()[0],
            "indices_rows": self.conn.execute(
                "SELECT COUNT(*) FROM indices"
            ).fetchone()[0],
            "date_range": {
                "market_data": self.conn.execute(
                    "SELECT MIN(date), MAX(date) FROM market_data"
                ).fetchone(),
                "indices": self.conn.execute(
                    "SELECT MIN(date), MAX(date) FROM indices"
                ).fetchone(),
            },
            "symbols": {
                "stocks": self.conn.execute(
                    "SELECT COUNT(DISTINCT symbol) FROM market_data"
                ).fetchone()[0],
                "indices": self.conn.execute(
                    "SELECT COUNT(DISTINCT symbol) FROM indices"
                ).fetchone()[0],
            }
        }


async def main():
    """Main entry point for seeding."""
    parser = argparse.ArgumentParser(description="Seed market data database")
    parser.add_argument("--days", type=int, default=365, help="Days of history")
    parser.add_argument("--db-path", default="data/market_data.duckdb", help="Database path")
    parser.add_argument("--indices-only", action="store_true", help="Only seed indices")
    parser.add_argument("--no-indicators", action="store_true", help="Skip indicator caching")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    seeder = MarketDataSeeder(args.db_path)
    
    try:
        seeder.connect()
        seeder.create_tables()
        seeder.seed_securities()
        seeder.seed_index_constituents()
        
        seeder.seed_market_data(
            days=args.days,
            stocks=not args.indices_only,
            indices=True,
            crypto=not args.indices_only
        )
        
        if not args.no_indicators:
            seeder.calculate_and_cache_indicators()
        
        summary = seeder.get_summary()
        logger.info(f"Seeding complete! Summary: {summary}")
        
    finally:
        seeder.close()


if __name__ == "__main__":
    asyncio.run(main())
