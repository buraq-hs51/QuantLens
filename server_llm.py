#!/usr/bin/env python3
"""
Production NL2SQL API Server with In-house LLM.

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│  User Question                                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  RAG Context Retrieval                                          │
│  - Schema definitions                                           │
│  - Similar SQL examples                                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  In-house LLM (Ollama/vLLM/HuggingFace)                        │
│  - Llama 3.1, Mistral, CodeLlama                               │
│  - Generate SQL from context + question                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Execution Engine                                               │
│  - DuckDB (default)                                             │
│  - Spark on Kubernetes (for heavy queries)                      │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Insights Agent (Optional)                                      │
│  - Analyze results                                              │
│  - Generate business insights                                   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Response: SQL + Results + Insights                             │
└─────────────────────────────────────────────────────────────────┘
"""

import os
import sys
import time
import logging
import asyncio
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, BackgroundTasks, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment
load_dotenv()

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Application configuration."""
    
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    DB_PATH = DATA_DIR / "warehouse.duckdb"
    
    # Server
    HOST = os.getenv("API_HOST", "0.0.0.0")
    PORT = int(os.getenv("API_PORT", 8000))
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    # LLM
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
    LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1:8b")
    LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
    
    # Execution
    USE_SPARK = os.getenv("USE_SPARK", "false").lower() == "true"
    GENERATE_INSIGHTS = os.getenv("GENERATE_INSIGHTS", "true").lower() == "true"


# =============================================================================
# Logging
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("nl2sql.api")


# =============================================================================
# Request/Response Models
# =============================================================================

class HealthResponse(BaseModel):
    status: str
    database: str
    llm: str
    llm_model: str
    uptime_seconds: float


class NLQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    execute: bool = Field(default=True, description="Execute the generated SQL")
    generate_insights: bool = Field(default=False, description="Generate analytical insights")
    use_spark: bool = Field(default=False, description="Use Spark for execution")


class NLQueryResponse(BaseModel):
    question: str
    sql: str
    results: List[Dict[str, Any]]
    row_count: int
    
    # Timing
    generation_time_ms: float
    execution_time_ms: float
    total_time_ms: float
    
    # LLM info
    model: str
    tokens_used: int
    
    # Optional insights
    insights: Optional[Dict[str, Any]] = None
    
    # Error
    error: Optional[str] = None


class StreamQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


# =============================================================================
# Application State
# =============================================================================

class AppState:
    """Application state container."""
    
    def __init__(self):
        self.start_time = time.time()
        self.nl2sql_agent = None
        self.insights_agent = None
        self.spark_manager = None
        self.llm_available = False
        self.db_available = False
    
    async def initialize(self):
        """Initialize all components."""
        logger.info("Initializing application...")
        
        # Check database
        try:
            import duckdb
            conn = duckdb.connect(str(Config.DB_PATH), read_only=True)
            conn.execute("SELECT 1").fetchone()
            conn.close()
            self.db_available = True
            logger.info(f"Database connected: {Config.DB_PATH}")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
        
        # Initialize LLM client
        try:
            from src.agents.llm_client import get_llm_client, LLMConfig, LLMProvider
            
            config = LLMConfig(
                provider=LLMProvider(Config.LLM_PROVIDER),
                model_name=Config.LLM_MODEL,
                base_url=Config.LLM_BASE_URL,
            )
            
            llm_client = get_llm_client(config)
            self.llm_available = await llm_client.health_check()
            
            if self.llm_available:
                logger.info(f"LLM connected: {Config.LLM_PROVIDER}/{Config.LLM_MODEL}")
                
                # Initialize agents
                from src.agents.nl2sql_agent import NL2SQLAgent, DatabaseExecutor
                from src.agents.insights_agent import InsightsAgent
                
                db_executor = DatabaseExecutor(str(Config.DB_PATH))
                self.nl2sql_agent = NL2SQLAgent(llm_client=llm_client, db_executor=db_executor)
                self.insights_agent = InsightsAgent(llm_client=llm_client)
            else:
                logger.warning("LLM not available - using fallback mode")
                
        except Exception as e:
            logger.warning(f"LLM initialization failed: {e}")
            logger.warning("Running in fallback mode (pattern-based SQL)")
        
        # Initialize Spark (optional)
        if Config.USE_SPARK:
            try:
                from src.agents.spark_manager import SparkJobManager
                self.spark_manager = SparkJobManager()
                logger.info("Spark manager initialized")
            except Exception as e:
                logger.warning(f"Spark initialization failed: {e}")
        
        logger.info("Application initialized")
    
    async def shutdown(self):
        """Cleanup on shutdown."""
        logger.info("Shutting down...")
        if self.spark_manager:
            self.spark_manager.stop()


state = AppState()


# =============================================================================
# Lifespan
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle."""
    await state.initialize()
    yield
    await state.shutdown()


# =============================================================================
# FastAPI App
# =============================================================================

app = FastAPI(
    title="QuantLens API",
    description="See through your data — AI-powered NL2SQL for Quantitative Finance",
    version="2.0.0",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Fallback SQL Generator (when LLM unavailable)
# =============================================================================

class FallbackSQLGenerator:
    """Pattern-based SQL generator when LLM is unavailable."""
    
    # Index patterns
    INDEX_PATTERNS = {
        "sti": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT {limit}",
        "spx": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'SPX' ORDER BY date DESC LIMIT {limit}",
        "s&p": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'SPX' ORDER BY date DESC LIMIT {limit}",
        "ndx": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'NDX' ORDER BY date DESC LIMIT {limit}",
        "nasdaq": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'NDX' ORDER BY date DESC LIMIT {limit}",
        "dji": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'DJI' ORDER BY date DESC LIMIT {limit}",
        "dow": "SELECT symbol, date, open, high, low, close, volume FROM indices WHERE symbol = 'DJI' ORDER BY date DESC LIMIT {limit}",
    }
    
    # Stock patterns - individual tickers
    STOCK_PATTERNS = {
        "aapl": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT {limit}",
        "apple": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT {limit}",
        "msft": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'MSFT' ORDER BY date DESC LIMIT {limit}",
        "microsoft": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'MSFT' ORDER BY date DESC LIMIT {limit}",
        "googl": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'GOOGL' ORDER BY date DESC LIMIT {limit}",
        "google": "SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'GOOGL' ORDER BY date DESC LIMIT {limit}",
        "d05": "SELECT symbol, date, close, volume FROM market_data_daily WHERE symbol = 'D05.SI' ORDER BY date DESC LIMIT {limit}",
        "dbs": "SELECT symbol, date, close, volume FROM market_data_daily WHERE symbol = 'D05.SI' ORDER BY date DESC LIMIT {limit}",
        "o39": "SELECT symbol, date, close, volume FROM market_data_daily WHERE symbol = 'O39.SI' ORDER BY date DESC LIMIT {limit}",
        "ocbc": "SELECT symbol, date, close, volume FROM market_data_daily WHERE symbol = 'O39.SI' ORDER BY date DESC LIMIT {limit}",
    }
    
    # Generic patterns
    GENERIC_PATTERNS = {
        "indicators": "SELECT * FROM technical_indicators ORDER BY date DESC LIMIT {limit}",
        "rsi": "SELECT symbol, date, rsi_14 FROM technical_indicators ORDER BY date DESC LIMIT {limit}",
        "macd": "SELECT symbol, date, macd, macd_signal FROM technical_indicators ORDER BY date DESC LIMIT {limit}",
        "stocks": "SELECT * FROM market_data_daily ORDER BY date DESC LIMIT {limit}",
        "all stocks": "SELECT * FROM market_data_daily ORDER BY date DESC LIMIT {limit}",
    }
    
    @classmethod
    def generate(cls, question: str) -> str:
        q = question.lower()
        limit = 10
        
        # Extract limit
        import re
        match = re.search(r'(?:last|top|recent)\s+(\d+)', q)
        if match:
            limit = min(int(match.group(1)), 100)
        
        # Check stock patterns first (more specific)
        for key, template in cls.STOCK_PATTERNS.items():
            if key in q:
                return template.format(limit=limit)
        
        # Check index patterns
        for key, template in cls.INDEX_PATTERNS.items():
            if key in q:
                return template.format(limit=limit)
        
        # Check generic patterns
        for key, template in cls.GENERIC_PATTERNS.items():
            if key in q:
                return template.format(limit=limit)
        
        # Default to market_data_daily (stocks)
        return f"SELECT symbol, date, close, volume FROM market_data_daily ORDER BY date DESC LIMIT {limit}"


def execute_sql_direct(sql: str) -> tuple[List[Dict[str, Any]], int]:
    """Execute SQL directly on DuckDB."""
    import duckdb
    
    conn = duckdb.connect(str(Config.DB_PATH), read_only=True)
    try:
        result = conn.execute(sql)
        columns = [desc[0] for desc in result.description]
        rows = result.fetchall()
        
        data = []
        for row in rows:
            record = {}
            for i, col in enumerate(columns):
                val = row[i]
                if isinstance(val, (date, datetime)):
                    record[col] = val.isoformat()
                else:
                    record[col] = val
            data.append(record)
        
        return data, len(data)
    finally:
        conn.close()


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/api", tags=["General"])
async def api_root():
    """API root."""
    return {
        "name": "NL2SQL Quant Finance API",
        "version": "3.0.0",
        "llm": {
            "available": state.llm_available,
            "provider": Config.LLM_PROVIDER,
            "model": Config.LLM_MODEL,
        },
        "docs": "/docs",
        "terminal": "/terminal",
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    """Health check."""
    db_status = "connected" if state.db_available else "disconnected"
    llm_status = "connected" if state.llm_available else "fallback"
    
    return HealthResponse(
        status="healthy" if state.db_available else "degraded",
        database=db_status,
        llm=llm_status,
        llm_model=Config.LLM_MODEL if state.llm_available else "pattern-matching",
        uptime_seconds=round(time.time() - state.start_time, 2),
    )


@app.post("/api/v1/query", response_model=NLQueryResponse, tags=["NL2SQL"])
async def nl_query(request: NLQueryRequest):
    """
    Execute natural language query.
    
    Flow:
    1. LLM generates SQL from question (or fallback to patterns)
    2. Execute SQL on DuckDB (or Spark if requested)
    3. Optionally generate AI insights on results
    """
    start_time = time.perf_counter()
    
    # Use LLM agent if available
    if state.llm_available and state.nl2sql_agent:
        try:
            response = await state.nl2sql_agent.query(
                question=request.question,
                execute=request.execute,
                generate_insights=request.generate_insights,
            )
            
            # Generate additional insights if requested
            insights_dict = None
            if request.generate_insights and response.results and state.insights_agent:
                insight_response = await state.insights_agent.analyze(
                    question=request.question,
                    sql=response.sql,
                    results=response.results,
                )
                insights_dict = insight_response.to_dict()
            
            return NLQueryResponse(
                question=request.question,
                sql=response.sql,
                results=response.results,
                row_count=response.row_count,
                generation_time_ms=response.generation_time_ms,
                execution_time_ms=response.execution_time_ms,
                total_time_ms=response.total_time_ms,
                model=response.model,
                tokens_used=response.tokens_used,
                insights=insights_dict,
                error=response.error,
            )
            
        except Exception as e:
            logger.error(f"LLM query failed: {e}")
            # Fall through to fallback
    
    # Fallback: pattern-based SQL generation
    logger.info("Using fallback SQL generator")
    
    sql = FallbackSQLGenerator.generate(request.question)
    generation_time = 0.0
    
    # Execute
    results = []
    row_count = 0
    execution_time = 0.0
    error = None
    
    if request.execute:
        exec_start = time.perf_counter()
        try:
            results, row_count = execute_sql_direct(sql)
            execution_time = (time.perf_counter() - exec_start) * 1000
        except Exception as e:
            error = str(e)
            execution_time = (time.perf_counter() - exec_start) * 1000
    
    total_time = (time.perf_counter() - start_time) * 1000
    
    return NLQueryResponse(
        question=request.question,
        sql=sql,
        results=results,
        row_count=row_count,
        generation_time_ms=generation_time,
        execution_time_ms=execution_time,
        total_time_ms=total_time,
        model="fallback-patterns",
        tokens_used=0,
        error=error,
    )


@app.post("/api/v1/query/stream", tags=["NL2SQL"])
async def nl_query_stream(request: StreamQueryRequest):
    """
    Stream SQL generation tokens.
    
    Returns Server-Sent Events (SSE) with:
    - SQL tokens as they're generated
    - Final results after execution
    """
    if not state.llm_available:
        raise HTTPException(
            status_code=503,
            detail="LLM not available for streaming"
        )
    
    async def generate():
        from src.agents.llm_client import get_default_client
        from src.agents.nl2sql_agent import NL2SQLAgent
        
        # Build prompt
        agent = state.nl2sql_agent
        system_prompt, user_prompt = agent._build_prompt(request.question)
        
        # Stream SQL generation
        yield f"data: {json.dumps({'type': 'start', 'question': request.question})}\n\n"
        
        sql_tokens = []
        async for token in state.nl2sql_agent.llm.generate_stream(
            prompt=user_prompt,
            system_prompt=system_prompt,
        ):
            sql_tokens.append(token)
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        
        sql = agent._extract_sql("".join(sql_tokens))
        yield f"data: {json.dumps({'type': 'sql', 'sql': sql})}\n\n"
        
        # Execute
        try:
            results, row_count = execute_sql_direct(sql)
            yield f"data: {json.dumps({'type': 'results', 'data': results[:20], 'row_count': row_count})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
        
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    
    import json
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
    )


class ChatRequest(BaseModel):
    """Request for chat-style streaming query with insights."""
    question: str = Field(..., min_length=3, max_length=1000)
    include_sql: bool = Field(default=True, description="Include SQL in response")
    include_data: bool = Field(default=True, description="Include raw data preview")
    max_results: int = Field(default=20, ge=1, le=100, description="Max results to show")


@app.post("/api/v1/chat", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Production-grade chat endpoint with complete insights response.
    
    Flow:
    1. Receives natural language question
    2. Generates SQL
    3. Executes query
    4. Generates complete analytical insights
    5. Sends response via SSE with complete paragraphs
    
    SSE Event Types:
    - `start`: Query processing started
    - `sql`: Generated SQL query
    - `data`: Query results (preview)
    - `insight`: Complete analysis in one response
    - `done`: Processing complete with metadata
    - `error`: Error occurred
    
    Example usage with curl:
        curl -N -X POST http://localhost:8000/api/v1/chat \\
          -H 'Content-Type: application/json' \\
          -d '{"question": "What are the top performing stocks?"}'
    """
    if not state.llm_available:
        raise HTTPException(
            status_code=503,
            detail="LLM service not available. Ensure Ollama is running."
        )
    
    async def stream_response():
        import json
        start_time = time.perf_counter()
        
        # Event: Start
        yield f"data: {json.dumps({'type': 'start', 'question': request.question, 'timestamp': datetime.now().isoformat()})}\n\n"
        
        try:
            # Step 1: Generate SQL
            sql_start = time.perf_counter()
            response = await state.nl2sql_agent.query(
                question=request.question,
                execute=True,
                generate_insights=False,
            )
            sql_time_ms = (time.perf_counter() - sql_start) * 1000
            
            # Event: SQL Generated
            if request.include_sql:
                yield f"data: {json.dumps({'type': 'sql', 'sql': response.sql, 'generation_time_ms': round(sql_time_ms, 2)})}\n\n"
            
            # Check for SQL errors
            if response.error:
                yield f"data: {json.dumps({'type': 'error', 'message': response.error, 'phase': 'sql_execution'})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'success': False})}\n\n"
                return
            
            # Event: Data Preview
            if request.include_data and response.results:
                preview = response.results[:request.max_results]
                yield f"data: {json.dumps({'type': 'data', 'preview': preview, 'total_rows': response.row_count, 'execution_time_ms': round(response.execution_time_ms, 2)})}\n\n"
            
            # Step 2: Generate complete insights (buffered)
            if response.results and state.insights_agent:
                insight_start = time.perf_counter()
                
                # Collect all tokens into complete response
                full_response = []
                async for token in state.insights_agent.analyze_stream(
                    question=request.question,
                    sql=response.sql,
                    results=response.results,
                ):
                    full_response.append(token)
                
                complete_insight = "".join(full_response)
                insight_time_ms = (time.perf_counter() - insight_start) * 1000
                
                # Send complete insight as single event
                yield f"data: {json.dumps({'type': 'insight', 'content': complete_insight, 'generation_time_ms': round(insight_time_ms, 2)})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'insight', 'content': 'No data returned from the query to analyze.'})}\n\n"
            
            # Event: Done
            total_time_ms = (time.perf_counter() - start_time) * 1000
            yield f"data: {json.dumps({'type': 'done', 'success': True, 'total_time_ms': round(total_time_ms, 2), 'model': response.model})}\n\n"
            
        except Exception as e:
            logger.error(f"Chat stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'success': False})}\n\n"
    
    return StreamingResponse(
        stream_response(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/api/v1/insights/stream", tags=["Insights"])
async def stream_insights_only(
    question: str = Query(..., min_length=3),
    sql: str = Query(..., min_length=10),
):
    """
    Stream insights for pre-executed query results.
    
    Use this when you already have SQL and results, and just want
    to stream the analysis. Useful for:
    - Re-analyzing previous results
    - Custom SQL queries
    - Integrating with external query engines
    """
    if not state.llm_available or not state.insights_agent:
        raise HTTPException(503, "Insights service not available")
    
    # Execute provided SQL
    try:
        results, row_count = execute_sql_direct(sql)
    except Exception as e:
        raise HTTPException(400, f"SQL execution failed: {e}")
    
    async def stream():
        import json
        yield f"data: {json.dumps({'type': 'start', 'row_count': row_count})}\n\n"
        
        async for token in state.insights_agent.analyze_stream(
            question=question,
            sql=sql,
            results=results,
        ):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
    
    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
    )


@app.get("/api/v1/query/examples", tags=["NL2SQL"])
async def query_examples():
    """Get example queries."""
    return {
        "examples": [
            {
                "question": "What is the current STI price?",
                "description": "Get latest Straits Times Index",
            },
            {
                "question": "Show me the last 10 days of S&P 500",
                "description": "Historical S&P 500 data",
            },
            {
                "question": "Which stocks have highest volume today?",
                "description": "Volume analysis",
            },
            {
                "question": "Get RSI and MACD for DBS",
                "description": "Technical indicators",
            },
            {
                "question": "Compare STI and SPX performance this week",
                "description": "Cross-market comparison",
            },
            {
                "question": "Show all Singapore stocks with prices above 50",
                "description": "Filtered stock query",
            },
            {
                "question": "What is the average daily return for NASDAQ 100?",
                "description": "Aggregate calculation",
            },
        ]
    }


@app.get("/api/v1/llm/status", tags=["LLM"])
async def llm_status():
    """Get LLM status and available models."""
    if not state.llm_available:
        return {
            "status": "unavailable",
            "provider": Config.LLM_PROVIDER,
            "message": "LLM not connected. Using fallback pattern matching.",
        }
    
    # Get available models (Ollama)
    models = []
    try:
        from src.agents.llm_client import OllamaClient, LLMConfig
        client = OllamaClient(LLMConfig.from_env())
        models = await client.list_models()
        await client.close()
    except Exception:
        pass
    
    return {
        "status": "available",
        "provider": Config.LLM_PROVIDER,
        "current_model": Config.LLM_MODEL,
        "available_models": models,
        "base_url": Config.LLM_BASE_URL,
    }


# =============================================================================
# Include existing market data endpoints
# =============================================================================

@app.get("/api/v1/indices", tags=["Market Data"])
async def get_indices():
    """Get all indices."""
    sql = """
        WITH latest AS (
            SELECT symbol, MAX(date) as max_date FROM indices GROUP BY symbol
        )
        SELECT i.symbol, i.date, i.open, i.high, i.low, i.close, i.volume
        FROM indices i
        JOIN latest l ON i.symbol = l.symbol AND i.date = l.max_date
        ORDER BY i.symbol
    """
    results, _ = execute_sql_direct(sql)
    return results


@app.get("/api/v1/indices/{symbol}", tags=["Market Data"])
async def get_index(symbol: str):
    """Get specific index."""
    sql = f"""
        SELECT symbol, date, open, high, low, close, volume
        FROM indices WHERE UPPER(symbol) = '{symbol.upper()}'
        ORDER BY date DESC LIMIT 1
    """
    results, _ = execute_sql_direct(sql)
    if not results:
        raise HTTPException(404, f"Index {symbol} not found")
    return results[0]


@app.get("/api/v1/market/singapore", tags=["Market Data"])
async def singapore_market():
    """Singapore market overview."""
    sti_sql = "SELECT * FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT 1"
    stocks_sql = """
        SELECT s.symbol, s.name, m.close, m.volume
        FROM securities_master s
        JOIN market_data_daily m ON s.symbol = m.symbol
        WHERE s.symbol LIKE '%.SI'
        AND m.date = (SELECT MAX(date) FROM market_data_daily WHERE symbol = s.symbol)
    """
    
    sti, _ = execute_sql_direct(sti_sql)
    stocks, _ = execute_sql_direct(stocks_sql)
    
    return {
        "region": "Singapore",
        "timestamp": datetime.now().isoformat(),
        "sti": sti[0] if sti else None,
        "stocks": stocks,
    }


# =============================================================================
# WebSocket Endpoint for Real-time Dashboard
# =============================================================================

from starlette.websockets import WebSocketDisconnect

# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass

ws_manager = ConnectionManager()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time updates.
    
    Supports:
    - Live query execution with streaming results
    - Real-time market data (when connected to feeds)
    - Alert notifications
    
    Message format:
        Client: {"type": "query", "question": "Show top 5 stocks..."}
        Server: {"type": "sql", "content": "SELECT..."}
        Server: {"type": "data", "content": [...]}
        Server: {"type": "insight", "content": "..."}
    """
    await ws_manager.connect(websocket)
    
    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "")
            
            if msg_type == "query":
                question = data.get("question", "")
                if question and state.nl2sql_agent:
                    # Send acknowledgment
                    await websocket.send_json({
                        "type": "status",
                        "content": "Processing query...",
                        "timestamp": datetime.now().isoformat(),
                    })
                    
                    # Generate and execute query
                    response = await state.nl2sql_agent.query(
                        question=question,
                        execute=True,
                        generate_insights=False,
                    )
                    
                    # Send SQL
                    await websocket.send_json({
                        "type": "sql",
                        "content": response.sql,
                    })
                    
                    # Send data
                    await websocket.send_json({
                        "type": "data",
                        "content": response.results[:50],  # Limit for WS
                        "total_rows": response.row_count,
                    })
                    
                    # Generate and stream insights
                    if response.results and state.insights_agent:
                        full_insight = []
                        async for token in state.insights_agent.analyze_stream(
                            question=question,
                            sql=response.sql,
                            results=response.results,
                        ):
                            full_insight.append(token)
                        
                        await websocket.send_json({
                            "type": "insight",
                            "content": "".join(full_insight),
                        })
                    
                    await websocket.send_json({
                        "type": "done",
                        "execution_time_ms": response.total_time_ms,
                    })
            
            elif msg_type == "ping":
                await websocket.send_json({"type": "pong", "timestamp": datetime.now().isoformat()})
            
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        ws_manager.disconnect(websocket)


# =============================================================================
# Static Files & Dashboard
# =============================================================================

# Serve static files
static_dir = Config.BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/terminal", tags=["Dashboard"])
@app.get("/", include_in_schema=False)
@app.get("/dashboard", include_in_schema=False)
@app.get("/desk", include_in_schema=False)
async def quant_terminal():
    """
    Serve QuantTerminal - the PM-focused intelligence dashboard.
    All routes (/, /terminal, /dashboard, /desk) now serve this unified terminal.
    """
    terminal_path = static_dir / "quant_terminal.html"
    if terminal_path.exists():
        return FileResponse(str(terminal_path))
    raise HTTPException(404, "QuantTerminal not found")


# =============================================================================
# Trading Desk API - Production-Grade Position & Risk Management
# =============================================================================

@app.get("/api/v1/desk/summary", tags=["Trading Desk"])
async def get_desk_summary():
    """
    Get comprehensive trading desk summary.
    
    Returns:
    - P&L summary (daily, unrealized, realized)
    - Risk metrics (VaR, Sharpe, Beta, exposure)
    - All positions with current prices
    - Open orders
    - Active risk alerts
    """
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        return desk.get_desk_summary()
    except ImportError:
        return {"error": "Trading desk module not available"}


@app.get("/api/v1/desk/positions", tags=["Trading Desk"])
async def get_positions():
    """Get all current positions with P&L."""
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        return {
            "positions": desk.get_all_positions(),
            "count": len(desk.positions),
            "timestamp": datetime.now().isoformat()
        }
    except ImportError:
        return {"positions": [], "error": "Trading desk module not available"}


@app.get("/api/v1/desk/positions/{symbol}", tags=["Trading Desk"])
async def get_position(symbol: str):
    """Get position for a specific symbol."""
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        position = desk.get_position(symbol)
        if position:
            return position.to_dict()
        raise HTTPException(404, f"No position found for {symbol}")
    except ImportError:
        raise HTTPException(500, "Trading desk module not available")


@app.get("/api/v1/desk/pnl", tags=["Trading Desk"])
async def get_pnl():
    """Get P&L summary."""
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        return desk.get_pnl_summary()
    except ImportError:
        return {"error": "Trading desk module not available"}


@app.get("/api/v1/desk/risk", tags=["Trading Desk"])
async def get_risk_metrics():
    """
    Get comprehensive risk metrics.
    
    Returns:
    - VaR (95%, 99%)
    - Expected Shortfall
    - Sharpe/Sortino ratios
    - Beta
    - Gross/Net exposure
    - Sector concentration
    """
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        metrics = desk.calculate_risk_metrics()
        return {
            "metrics": metrics.to_dict(),
            "timestamp": datetime.now().isoformat()
        }
    except ImportError:
        return {"error": "Trading desk module not available"}


@app.get("/api/v1/desk/alerts", tags=["Trading Desk"])
async def get_risk_alerts():
    """Get current risk limit alerts."""
    try:
        from src.trading.desk import get_trading_desk
        desk = get_trading_desk()
        alerts = desk.check_risk_limits()
        return {
            "alerts": alerts,
            "count": len(alerts),
            "timestamp": datetime.now().isoformat()
        }
    except ImportError:
        return {"alerts": [], "error": "Trading desk module not available"}


@app.get("/api/v1/market/snapshot", tags=["Market Data"])
async def get_market_snapshot():
    """
    Get real-time market data snapshot.
    
    Returns current prices, changes, and volume for all tracked securities.
    """
    try:
        from src.realtime.market_simulator import get_simulator
        simulator = get_simulator()
        return {
            "snapshot": simulator.get_snapshot(),
            "timestamp": datetime.now().isoformat()
        }
    except ImportError:
        return {"error": "Market simulator not available"}


@app.get("/api/v1/market/quote/{symbol}", tags=["Market Data"])
async def get_quote(symbol: str):
    """Get real-time quote for a symbol."""
    try:
        from src.realtime.market_simulator import get_simulator
        simulator = get_simulator()
        quote = simulator.get_quote(symbol)
        if quote:
            return quote
        raise HTTPException(404, f"No quote available for {symbol}")
    except ImportError:
        raise HTTPException(500, "Market simulator not available")


# =============================================================================
# Advanced Pipeline Endpoint (Uses full orchestration)
# =============================================================================

@app.post("/api/v2/query", tags=["NL2SQL v2"])
async def advanced_query(request: NLQueryRequest):
    """
    Advanced query endpoint using full orchestration pipeline.
    
    Features:
    - NLP intent classification
    - Entity extraction (tickers, metrics, time periods)
    - Financial concept mapping
    - Query optimization
    - Compliance checking
    - Audit logging
    - Result caching
    
    This is the production-grade endpoint for enterprise use.
    """
    # TODO: Integrate with QueryOrchestrator when fully connected
    # For now, use existing pipeline
    return await nl_query(request)


# =============================================================================
# V3 Intelligent Query Endpoint (Production-Grade)
# =============================================================================

@app.post("/api/v3/query", tags=["NL2SQL v3 - Intelligent"])
async def intelligent_query(request: NLQueryRequest):
    """
    Production-grade intelligent query endpoint.
    
    Uses IntelligentNL2SQLAgent with:
    - Schema-aware routing (auto-selects correct tables)
    - Entity extraction (tickers, indices, metrics)
    - Fast template matching for common patterns
    - LLM with table constraints for complex queries
    - Query caching for performance
    
    This fixes the "wrong table" problem by pre-determining
    correct tables before SQL generation.
    """
    start_time = time.perf_counter()
    
    try:
        from src.agents.intelligent_agent import get_intelligent_agent
        
        agent = get_intelligent_agent(db_path=str(Config.DB_PATH))
        response = await agent.query(
            question=request.question,
            execute=request.execute,
        )
        
        return JSONResponse(content=response.to_dict())
        
    except Exception as e:
        logger.error(f"Intelligent query failed: {e}")
        # Fall back to v1
        return await nl_query(request)


@app.get("/api/v3/explain", tags=["NL2SQL v3 - Intelligent"])
async def explain_routing(question: str = Query(..., description="Question to analyze")):
    """
    Explain how a question would be routed.
    
    Returns:
    - Detected intent
    - Target tables
    - Extracted entities
    - Whether a fast template would be used
    
    Useful for debugging and understanding the routing logic.
    """
    try:
        from src.agents.intelligent_agent import get_intelligent_agent
        
        agent = get_intelligent_agent(db_path=str(Config.DB_PATH))
        explanation = await agent.explain_routing(question)
        
        return JSONResponse(content=explanation)
        
    except Exception as e:
        logger.error(f"Explain routing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# V4 TurboEngine - Ultra-Fast Query API (Sub-10ms)
# =============================================================================

@app.post("/api/v4/query", tags=["NL2SQL v4 - Turbo"])
async def turbo_query(request: NLQueryRequest):
    """
    Ultra-fast query endpoint using TurboEngine.
    
    Performance targets:
    - Cached/Analytics: <5ms
    - Template queries: <20ms
    - Smart queries: <50ms
    
    Features:
    - Pre-computed analytics loaded at startup
    - Fuzzy search with typo tolerance
    - Synonym expansion (apple → AAPL)
    - Smart entity extraction
    - Query intent classification
    - Built-in insights generation
    """
    try:
        from src.intelligence.turbo_engine import get_turbo_engine
        
        engine = get_turbo_engine(db_path=str(Config.DB_PATH))
        response = await engine.query(request.question)
        
        return JSONResponse(content=response.to_dict())
        
    except Exception as e:
        logger.error(f"Turbo query failed: {e}")
        # Fall back to v3
        return await intelligent_query(request)


@app.get("/api/v4/securities", tags=["NL2SQL v4 - Turbo"])
async def get_all_securities():
    """
    Get all securities from pre-computed analytics.
    
    Returns instant snapshot of all tracked securities with:
    - Current price and change
    - Volume
    - RSI indicator
    - Sector classification
    """
    try:
        from src.intelligence.turbo_engine import get_turbo_engine
        
        engine = get_turbo_engine(db_path=str(Config.DB_PATH))
        securities = engine.get_all_securities()
        
        return JSONResponse(content={
            'securities': securities,
            'count': len(securities),
            'source': 'pre-computed analytics',
            'last_refresh': engine.analytics.last_refresh.isoformat() if engine.analytics.last_refresh else None,
        })
        
    except Exception as e:
        logger.error(f"Get securities failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v4/search", tags=["NL2SQL v4 - Turbo"])
async def search_symbols(q: str = Query(..., description="Search query")):
    """
    Fast symbol search with fuzzy matching.
    
    Supports:
    - Exact symbol match (AAPL)
    - Company name (Apple, Microsoft)
    - Aliases (Dow → DJI, S&P → SPX)
    - Partial matches
    """
    try:
        from src.intelligence.turbo_engine import get_turbo_engine, AdvancedSearch
        
        engine = get_turbo_engine(db_path=str(Config.DB_PATH))
        
        # Parse query
        parsed = AdvancedSearch.parse_query(q)
        
        # Get matching securities
        matches = engine.analytics.search(q)
        
        return JSONResponse(content={
            'query': q,
            'parsed': {
                'symbols': parsed['symbols'],
                'intent': parsed['intent'][0],
                'confidence': parsed['intent'][1],
            },
            'matches': [{
                'symbol': m.symbol,
                'name': m.name,
                'sector': m.sector,
                'price': m.current_price,
            } for m in matches[:20]],
            'count': len(matches),
        })
        
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v4/refresh", tags=["NL2SQL v4 - Turbo"])
async def refresh_analytics():
    """
    Refresh pre-computed analytics from database.
    
    Call this after data updates to refresh the analytics cache.
    """
    try:
        from src.intelligence.turbo_engine import get_turbo_engine
        
        engine = get_turbo_engine(db_path=str(Config.DB_PATH))
        engine.refresh_analytics()
        
        return JSONResponse(content={
            'status': 'refreshed',
            'securities_count': len(engine.analytics.securities),
            'timestamp': datetime.now().isoformat(),
        })
        
    except Exception as e:
        logger.error(f"Refresh failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 70)
    print("  🔍 QuantLens - See Through Your Data                    ")
    print("     AI-Powered NL2SQL for Quantitative Finance           ")
    print("=" * 70)
    print(f"\n  LLM Backend:")
    print(f"    Provider: {Config.LLM_PROVIDER}")
    print(f"    Model:    {Config.LLM_MODEL}")
    print(f"    URL:      {Config.LLM_BASE_URL}")
    print(f"\n  Database: {Config.DB_PATH}")
    print(f"\n  🚀 QuantLens Terminal:  http://127.0.0.1:8000/terminal")
    print(f"     (Also accessible at /, /dashboard, /desk)")
    print(f"\n  📚 API Docs:            http://127.0.0.1:8000/docs")
    print(f"\n  Query APIs:")
    print(f"    POST /api/v4/query   - TurboEngine (fastest, <10ms)")
    print(f"    POST /api/v3/query   - Intelligent query engine")
    print(f"    POST /api/v1/query   - LLM-powered NL2SQL")
    print("=" * 70 + "\n")
    
    uvicorn.run(
        "server_llm:app",
        host=Config.HOST,
        port=Config.PORT,
        reload=Config.DEBUG,
    )