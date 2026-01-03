#!/usr/bin/env python3
"""Production API server for NL2SQL Quant Finance Platform."""

import os
import sys
import time
import signal
import logging
import asyncio
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from contextlib import asynccontextmanager
from functools import lru_cache
import re

import duckdb
from fastapi import FastAPI, HTTPException, Query, Request, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

# Load environment
load_dotenv()

# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Application configuration."""
    
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    DB_PATH = DATA_DIR / "warehouse.duckdb"
    
    # Server
    HOST = os.getenv("API_HOST", "0.0.0.0")
    PORT = int(os.getenv("API_PORT", 8000))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # CORS
    CORS_ORIGINS = os.getenv(
        "CORS_ORIGINS", 
        "http://localhost:3000,http://localhost:8000"
    ).split(",")
    
    # Rate limiting
    RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", 100))
    RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", 60))


# =============================================================================
# Logging Setup
# =============================================================================

def setup_logging():
    """Configure production logging."""
    log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    
    logging.basicConfig(
        level=getattr(logging, Config.LOG_LEVEL),
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )
    
    # Reduce noise from third-party libs
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


setup_logging()
logger = logging.getLogger("nl2sql")


# =============================================================================
# Database Connection Pool
# =============================================================================

class DatabasePool:
    """Thread-safe database connection manager."""
    
    def __init__(self, db_path: Path, pool_size: int = 5):
        self.db_path = str(db_path)
        self.pool_size = pool_size
        self._connections: List[duckdb.DuckDBPyConnection] = []
        self._lock = asyncio.Lock()
        self._initialized = False
    
    async def initialize(self):
        """Initialize the connection pool."""
        if self._initialized:
            return
        
        # Ensure database exists
        if not Path(self.db_path).exists():
            raise RuntimeError(f"Database not found: {self.db_path}")
        
        # Create initial connections
        for _ in range(self.pool_size):
            conn = duckdb.connect(self.db_path, read_only=True)
            self._connections.append(conn)
        
        self._initialized = True
        logger.info(f"Database pool initialized with {self.pool_size} connections")
    
    def get_connection(self) -> duckdb.DuckDBPyConnection:
        """Get a connection from pool (creates new if needed)."""
        return duckdb.connect(self.db_path, read_only=True)
    
    async def close(self):
        """Close all connections."""
        async with self._lock:
            for conn in self._connections:
                try:
                    conn.close()
                except Exception:
                    pass
            self._connections.clear()
            self._initialized = False
        logger.info("Database pool closed")


# Global database pool
db_pool = DatabasePool(Config.DB_PATH)


# =============================================================================
# Request/Response Models
# =============================================================================

class HealthResponse(BaseModel):
    status: str
    database: str
    uptime_seconds: float
    version: str = "1.0.0"


class IndexQuote(BaseModel):
    symbol: str
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    change: Optional[float] = None
    change_pct: Optional[float] = None


class StockInfo(BaseModel):
    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None
    exchange: Optional[str] = None
    is_active: bool = True


class StockQuote(StockInfo):
    latest_date: Optional[str] = None
    latest_price: Optional[float] = None
    volume: Optional[int] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None


class TechnicalIndicators(BaseModel):
    symbol: str
    date: str
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_middle: Optional[float] = None
    bb_lower: Optional[float] = None


class MarketOverview(BaseModel):
    region: str
    timestamp: str
    indices: List[Dict[str, Any]]
    top_gainers: List[Dict[str, Any]] = []
    top_losers: List[Dict[str, Any]] = []


class NLQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    
    @field_validator('question')
    @classmethod
    def validate_question(cls, v):
        # Basic sanitization
        v = v.strip()
        if not v:
            raise ValueError("Question cannot be empty")
        return v


class NLQueryResponse(BaseModel):
    question: str
    intent: str
    sql: str
    results: List[Dict[str, Any]]
    row_count: int
    execution_time_ms: float


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: str


# =============================================================================
# NL2SQL Engine
# =============================================================================

class NL2SQLEngine:
    """Natural language to SQL translation engine."""
    
    # SQL patterns for common queries
    PATTERNS = {
        "sti_latest": {
            "keywords": ["sti", "singapore", "straits times"],
            "sql": "SELECT * FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT {limit}"
        },
        "spx_latest": {
            "keywords": ["s&p", "spx", "sp500", "s&p 500"],
            "sql": "SELECT * FROM indices WHERE symbol = 'SPX' ORDER BY date DESC LIMIT {limit}"
        },
        "ndx_latest": {
            "keywords": ["nasdaq", "ndx", "nasdaq 100"],
            "sql": "SELECT * FROM indices WHERE symbol = 'NDX' ORDER BY date DESC LIMIT {limit}"
        },
        "dji_latest": {
            "keywords": ["dow", "dji", "dow jones"],
            "sql": "SELECT * FROM indices WHERE symbol = 'DJI' ORDER BY date DESC LIMIT {limit}"
        },
        "all_indices": {
            "keywords": ["all indices", "index overview", "market indices"],
            "sql": """
                WITH latest AS (
                    SELECT symbol, MAX(date) as max_date FROM indices GROUP BY symbol
                )
                SELECT i.* FROM indices i
                JOIN latest l ON i.symbol = l.symbol AND i.date = l.max_date
                ORDER BY i.symbol
            """
        },
        "stock_price": {
            "keywords": ["stock", "price", "share"],
            "sql": "SELECT * FROM market_data_daily ORDER BY date DESC LIMIT {limit}"
        },
        "dbs_stock": {
            "keywords": ["dbs", "d05"],
            "sql": "SELECT * FROM market_data_daily WHERE symbol = 'D05.SI' ORDER BY date DESC LIMIT {limit}"
        },
        "ocbc_stock": {
            "keywords": ["ocbc", "o39"],
            "sql": "SELECT * FROM market_data_daily WHERE symbol = 'O39.SI' ORDER BY date DESC LIMIT {limit}"
        },
        "technical": {
            "keywords": ["indicator", "rsi", "macd", "sma", "technical"],
            "sql": "SELECT * FROM technical_indicators ORDER BY date DESC LIMIT {limit}"
        },
        "volatility": {
            "keywords": ["volatility", "volatile", "risk"],
            "sql": """
                SELECT symbol, date, 
                       (high - low) / close * 100 as intraday_range_pct
                FROM market_data_daily 
                ORDER BY (high - low) / close DESC 
                LIMIT {limit}
            """
        },
        "volume": {
            "keywords": ["volume", "traded", "liquidity"],
            "sql": """
                SELECT symbol, date, volume, close, volume * close as turnover
                FROM market_data_daily 
                ORDER BY volume DESC 
                LIMIT {limit}
            """
        },
        "performance": {
            "keywords": ["performance", "return", "gain", "loss"],
            "sql": """
                SELECT symbol, date, open, close,
                       (close - open) / open * 100 as day_return_pct
                FROM market_data_daily 
                ORDER BY date DESC 
                LIMIT {limit}
            """
        },
    }
    
    @classmethod
    def parse_query(cls, question: str) -> tuple[str, str, int]:
        """Parse question and return intent, SQL, and limit."""
        q_lower = question.lower()
        
        # Extract limit from question
        limit = 10
        limit_match = re.search(r'(?:top|last|recent)\s+(\d+)', q_lower)
        if limit_match:
            limit = min(int(limit_match.group(1)), 100)
        
        # Match against patterns
        for intent, config in cls.PATTERNS.items():
            for keyword in config["keywords"]:
                if keyword in q_lower:
                    sql = config["sql"].format(limit=limit)
                    return intent, sql, limit
        
        # Default fallback
        return "general", f"SELECT * FROM indices ORDER BY date DESC LIMIT {limit}", limit
    
    @classmethod
    def classify_intent(cls, question: str) -> str:
        """Classify the query intent."""
        q_lower = question.lower()
        
        if any(w in q_lower for w in ["sti", "singapore", "sgx"]):
            return "singapore_market"
        elif any(w in q_lower for w in ["s&p", "spx", "nasdaq", "dow"]):
            return "us_market"
        elif any(w in q_lower for w in ["rsi", "macd", "indicator", "technical"]):
            return "technical_analysis"
        elif any(w in q_lower for w in ["volume", "liquidity"]):
            return "volume_analysis"
        elif any(w in q_lower for w in ["volatility", "risk"]):
            return "risk_analysis"
        else:
            return "general_query"


# =============================================================================
# Application Lifespan
# =============================================================================

START_TIME = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management."""
    global START_TIME
    START_TIME = time.time()
    
    logger.info("=" * 60)
    logger.info("Starting NL2SQL Quant Finance Platform")
    logger.info("=" * 60)
    
    # Initialize database pool
    try:
        await db_pool.initialize()
        logger.info(f"Database: {Config.DB_PATH}")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise
    
    logger.info(f"Server: http://{Config.HOST}:{Config.PORT}")
    logger.info("=" * 60)
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    await db_pool.close()
    logger.info("Shutdown complete")


# =============================================================================
# FastAPI Application
# =============================================================================

app = FastAPI(
    title="NL2SQL Quant Finance API",
    description="Natural Language to SQL for quantitative finance data",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=Config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "code": f"HTTP_{exc.status_code}"}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "code": "INTERNAL_ERROR"}
    )


# =============================================================================
# Helper Functions
# =============================================================================

def serialize_row(row: tuple, columns: List[str]) -> Dict[str, Any]:
    """Convert database row to dictionary with proper serialization."""
    result = {}
    for i, col in enumerate(columns):
        val = row[i]
        if isinstance(val, (datetime, date)):
            result[col] = val.isoformat()
        elif val is None:
            result[col] = None
        else:
            result[col] = val
    return result


def execute_query(sql: str) -> tuple[List[Dict[str, Any]], List[str]]:
    """Execute SQL and return results with column names."""
    conn = db_pool.get_connection()
    try:
        result = conn.execute(sql)
        columns = [desc[0] for desc in result.description]
        rows = result.fetchall()
        return [serialize_row(row, columns) for row in rows], columns
    finally:
        conn.close()


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/", tags=["General"])
async def root():
    """API root endpoint."""
    return {
        "name": "NL2SQL Quant Finance API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    try:
        conn = db_pool.get_connection()
        conn.execute("SELECT 1").fetchone()
        conn.close()
        db_status = "connected"
    except Exception as e:
        db_status = f"error: {str(e)}"
    
    uptime = time.time() - START_TIME if START_TIME else 0
    
    return HealthResponse(
        status="healthy" if db_status == "connected" else "degraded",
        database=db_status,
        uptime_seconds=round(uptime, 2),
    )


# -----------------------------------------------------------------------------
# Indices Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/v1/indices", response_model=List[IndexQuote], tags=["Indices"])
async def get_all_indices():
    """Get latest quotes for all indices."""
    sql = """
        WITH latest AS (
            SELECT symbol, MAX(date) as max_date FROM indices GROUP BY symbol
        )
        SELECT i.symbol, i.date, i.open, i.high, i.low, i.close, i.volume
        FROM indices i
        JOIN latest l ON i.symbol = l.symbol AND i.date = l.max_date
        ORDER BY i.symbol
    """
    rows, _ = execute_query(sql)
    return [IndexQuote(**row) for row in rows]


@app.get("/api/v1/indices/{symbol}", response_model=IndexQuote, tags=["Indices"])
async def get_index(symbol: str):
    """Get latest quote for specific index."""
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM indices WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT 1
    """
    rows, _ = execute_query(sql)
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"Index '{symbol}' not found")
    
    return IndexQuote(**rows[0])


@app.get("/api/v1/indices/{symbol}/history", tags=["Indices"])
async def get_index_history(
    symbol: str,
    days: int = Query(default=30, ge=1, le=365)
):
    """Get historical data for an index."""
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM indices WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT {days}
    """
    rows, _ = execute_query(sql)
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"Index '{symbol}' not found")
    
    return {
        "symbol": symbol.upper(),
        "period_days": days,
        "data_points": len(rows),
        "data": rows,
    }


# -----------------------------------------------------------------------------
# Stocks Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/v1/stocks", response_model=List[StockQuote], tags=["Stocks"])
async def get_all_stocks():
    """Get all stocks with latest prices."""
    sql = """
        SELECT 
            s.symbol, s.name, s.sector,
            m.date as latest_date, m.close as latest_price, 
            m.volume, m.high as day_high, m.low as day_low
        FROM securities_master s
        LEFT JOIN (
            SELECT symbol, date, close, volume, high, low,
                   ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) as rn
            FROM market_data_daily
        ) m ON s.symbol = m.symbol AND m.rn = 1
        WHERE s.is_active = TRUE
        ORDER BY s.symbol
    """
    rows, _ = execute_query(sql)
    return [StockQuote(**row) for row in rows]


@app.get("/api/v1/stocks/{symbol}", response_model=StockQuote, tags=["Stocks"])
async def get_stock(symbol: str):
    """Get stock details with latest price."""
    # Get stock info
    stock_sql = f"""
        SELECT symbol, name, sector 
        FROM securities_master 
        WHERE UPPER(symbol) = '{symbol.upper()}'
    """
    stock_rows, _ = execute_query(stock_sql)
    
    if not stock_rows:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found")
    
    # Get latest price
    price_sql = f"""
        SELECT date, close, volume, high, low
        FROM market_data_daily
        WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT 1
    """
    price_rows, _ = execute_query(price_sql)
    
    result = stock_rows[0].copy()
    if price_rows:
        result["latest_date"] = price_rows[0]["date"]
        result["latest_price"] = price_rows[0]["close"]
        result["volume"] = price_rows[0]["volume"]
        result["day_high"] = price_rows[0]["high"]
        result["day_low"] = price_rows[0]["low"]
    
    return StockQuote(**result)


@app.get("/api/v1/stocks/{symbol}/history", tags=["Stocks"])
async def get_stock_history(
    symbol: str,
    days: int = Query(default=30, ge=1, le=365)
):
    """Get historical price data for a stock."""
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM market_data_daily
        WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT {days}
    """
    rows, _ = execute_query(sql)
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found")
    
    return {
        "symbol": symbol.upper(),
        "period_days": days,
        "data_points": len(rows),
        "data": rows,
    }


# -----------------------------------------------------------------------------
# Technical Indicators Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/v1/indicators/{symbol}", response_model=TechnicalIndicators, tags=["Technical"])
async def get_indicators(symbol: str):
    """Get latest technical indicators for a symbol."""
    sql = f"""
        SELECT symbol, date, rsi_14, macd, macd_signal, sma_20
        FROM technical_indicators
        WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT 1
    """
    rows, _ = execute_query(sql)
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"No indicators for '{symbol}'")
    
    return TechnicalIndicators(**rows[0])


@app.get("/api/v1/indicators/{symbol}/history", tags=["Technical"])
async def get_indicators_history(
    symbol: str,
    days: int = Query(default=30, ge=1, le=90)
):
    """Get historical technical indicators."""
    sql = f"""
        SELECT symbol, date, rsi_14, macd, macd_signal, sma_20
        FROM technical_indicators
        WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT {days}
    """
    rows, _ = execute_query(sql)
    
    if not rows:
        raise HTTPException(status_code=404, detail=f"No indicators for '{symbol}'")
    
    return {
        "symbol": symbol.upper(),
        "period_days": days,
        "data_points": len(rows),
        "data": rows,
    }


# -----------------------------------------------------------------------------
# Market Overview Endpoints
# -----------------------------------------------------------------------------

@app.get("/api/v1/market/singapore", tags=["Markets"])
async def get_singapore_market():
    """Get Singapore market overview."""
    # STI index
    sti_sql = """
        SELECT symbol, date, open, high, low, close, volume
        FROM indices WHERE symbol = 'STI'
        ORDER BY date DESC LIMIT 1
    """
    sti_rows, _ = execute_query(sti_sql)
    
    # Singapore stocks
    stocks_sql = """
        SELECT s.symbol, s.name, m.close as price, m.volume, m.date
        FROM securities_master s
        JOIN (
            SELECT symbol, close, volume, date,
                   ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY date DESC) as rn
            FROM market_data_daily
        ) m ON s.symbol = m.symbol AND m.rn = 1
        WHERE s.symbol LIKE '%.SI'
        ORDER BY s.symbol
    """
    stock_rows, _ = execute_query(stocks_sql)
    
    return {
        "region": "Singapore",
        "timestamp": datetime.now().isoformat(),
        "sti": sti_rows[0] if sti_rows else None,
        "stocks": stock_rows,
    }


@app.get("/api/v1/market/us", tags=["Markets"])
async def get_us_market():
    """Get US market overview."""
    sql = """
        WITH latest AS (
            SELECT symbol, MAX(date) as max_date FROM indices 
            WHERE symbol IN ('SPX', 'NDX', 'DJI')
            GROUP BY symbol
        )
        SELECT i.symbol, i.date, i.open, i.high, i.low, i.close, i.volume
        FROM indices i
        JOIN latest l ON i.symbol = l.symbol AND i.date = l.max_date
        ORDER BY i.symbol
    """
    rows, _ = execute_query(sql)
    
    return {
        "region": "United States",
        "timestamp": datetime.now().isoformat(),
        "indices": rows,
    }


# -----------------------------------------------------------------------------
# NL2SQL Query Endpoint
# -----------------------------------------------------------------------------

@app.post("/api/v1/query", response_model=NLQueryResponse, tags=["NL2SQL"])
async def execute_nl_query(request: NLQueryRequest):
    """Execute a natural language query against the database."""
    start_time = time.time()
    
    # Parse and translate query
    intent, sql, _ = NL2SQLEngine.parse_query(request.question)
    
    try:
        rows, columns = execute_query(sql)
    except Exception as e:
        logger.error(f"Query execution failed: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Query execution failed: {str(e)}"
        )
    
    exec_time = (time.time() - start_time) * 1000
    
    return NLQueryResponse(
        question=request.question,
        intent=intent,
        sql=sql,
        results=rows,
        row_count=len(rows),
        execution_time_ms=round(exec_time, 2),
    )


@app.get("/api/v1/query/examples", tags=["NL2SQL"])
async def get_query_examples():
    """Get example queries that can be asked."""
    return {
        "examples": [
            {"question": "What is the current STI price?", "intent": "singapore_market"},
            {"question": "Show me the last 10 days of S&P 500", "intent": "us_market"},
            {"question": "Get RSI for DBS stock", "intent": "technical_analysis"},
            {"question": "Show top 5 stocks by volume", "intent": "volume_analysis"},
            {"question": "Which stocks are most volatile?", "intent": "risk_analysis"},
            {"question": "Show NASDAQ 100 performance", "intent": "us_market"},
            {"question": "Get MACD for OCBC", "intent": "technical_analysis"},
            {"question": "Show all market indices", "intent": "general_query"},
        ]
    }


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "server:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.DEBUG,
        log_level=Config.LOG_LEVEL.lower(),
        access_log=True,
    )
