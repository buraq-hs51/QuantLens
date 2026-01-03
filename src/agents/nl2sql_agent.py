"""
NL2SQL Agent - Converts natural language to SQL using in-house LLM.

Architecture:
1. RAG retrieval of relevant schema and examples
2. LLM generates SQL from context + question
3. SQL validation and execution
4. Results returned with metadata
"""

import logging
import time
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

from .llm_client import BaseLLMClient, LLMResponse, get_default_client, LLMConfig

logger = logging.getLogger(__name__)


# SQL Generation System Prompt
SQL_SYSTEM_PROMPT = """You are an expert SQL query generator for a quantitative finance database.

Your task: Convert natural language questions into valid SQL queries.

Database Schema:
{schema}

CRITICAL TABLE SELECTION:
- Use `indices` table ONLY for MARKET INDICES: STI, SPX, NDX, DJI (Straits Times Index, S&P 500, NASDAQ 100, Dow Jones)
- Use `market_data_daily` table for ALL INDIVIDUAL STOCKS: AAPL, MSFT, GOOGL, TSLA, META, NVDA, AMZN, JPM, etc.
- NEVER query `indices` table for individual stock tickers like AAPL, MSFT, GOOGL!

Rules:
1. Output ONLY the SQL query - no explanations, no markdown
2. Use proper SQL syntax (DuckDB/PostgreSQL compatible)
3. Always include appropriate WHERE clauses
4. Use table aliases for joins (e.g., i for indices, m for market_data_daily)
5. Include ORDER BY for time-series data (usually DESC by date)
6. Use aggregate functions (SUM, AVG, COUNT, MAX, MIN) when asked about totals/averages
7. For "latest" or "current" data, use ORDER BY date DESC LIMIT 1
8. Handle date ranges with BETWEEN or >= operators
9. For percentage calculations, multiply by 100
10. Never use SELECT * - specify columns explicitly

Available Tables:
- indices: MARKET INDICES ONLY (STI, SPX, NDX, DJI) - symbol, date, open, high, low, close, volume
- market_data_daily: ALL STOCKS (AAPL, MSFT, GOOGL, etc.) - symbol, date, open, high, low, close, volume, adjusted_close
- securities_master: symbol, name, sector, exchange, is_active - lookup for stock metadata
- technical_indicators: symbol, date, rsi_14, macd, macd_signal, sma_20
- risk_metrics: symbol, date, var_95, volatility_20d, volatility_60d, beta, sharpe_ratio, alpha

Common Patterns:
- Stock price: SELECT symbol, date, close FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 1
- Index price: SELECT symbol, date, close FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT 1
- Compare stocks: SELECT symbol, date, close FROM market_data_daily WHERE symbol IN ('AAPL', 'MSFT') ORDER BY symbol, date DESC
- Performance: SELECT symbol, (close - open) / open * 100 as return_pct FROM market_data_daily WHERE ...
"""

# Few-shot examples for better SQL generation
SQL_EXAMPLES = """
Examples:

Q: What is the current STI price?
SQL: SELECT symbol, date, close as price FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT 1

Q: Show me the last 5 days of S&P 500
SQL: SELECT date, open, high, low, close, volume FROM indices WHERE symbol = 'SPX' ORDER BY date DESC LIMIT 5

Q: Compare AAPL vs MSFT performance last 6 months
SQL: SELECT m.symbol, m.date, m.close, (m.close - m.open) / m.open * 100 as day_return_pct FROM market_data_daily m WHERE m.symbol IN ('AAPL', 'MSFT') AND m.date >= CURRENT_DATE - INTERVAL '6 months' ORDER BY m.symbol, m.date DESC

Q: What is AAPL stock price?
SQL: SELECT symbol, date, close as price FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 1

Q: Show me GOOGL and TSLA performance
SQL: SELECT m.symbol, m.date, m.close, (m.close - m.open) / m.open * 100 as return_pct FROM market_data_daily m WHERE m.symbol IN ('GOOGL', 'TSLA') ORDER BY m.date DESC LIMIT 20

Q: Top 10 stocks by volume today
SQL: SELECT symbol, date, volume, close FROM market_data_daily WHERE date = (SELECT MAX(date) FROM market_data_daily) ORDER BY volume DESC LIMIT 10

Q: Get RSI for AAPL
SQL: SELECT t.symbol, t.date, t.rsi_14, t.macd, t.sma_20 FROM technical_indicators t WHERE t.symbol = 'AAPL' ORDER BY t.date DESC LIMIT 1

Q: Compare STI and SPX performance (indices)
SQL: SELECT i.symbol, i.date, i.close, (i.close - i.open) / i.open * 100 as day_return_pct FROM indices i WHERE i.symbol IN ('STI', 'SPX') AND i.date = (SELECT MAX(date) FROM indices) ORDER BY i.symbol

Q: Show tech sector stocks
SQL: SELECT s.symbol, s.name, s.sector, m.close as price FROM securities_master s JOIN market_data_daily m ON s.symbol = m.symbol WHERE s.sector = 'Technology' AND m.date = (SELECT MAX(date) FROM market_data_daily) ORDER BY m.close DESC

Q: Most volatile tech stocks
SQL: SELECT m.symbol, STDDEV(m.close) as volatility, AVG(m.volume) as avg_volume FROM market_data_daily m JOIN securities_master s ON m.symbol = s.symbol WHERE s.sector = 'Technology' GROUP BY m.symbol ORDER BY volatility DESC LIMIT 10
"""


@dataclass
class AgentResponse:
    """Response from NL2SQL agent."""
    
    question: str
    sql: str
    results: List[Dict[str, Any]]
    row_count: int
    
    # Timing
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    # LLM metadata
    model: str = ""
    tokens_used: int = 0
    
    # Optional insights
    insights: Optional[str] = None
    
    # Error info
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "sql": self.sql,
            "results": self.results,
            "row_count": self.row_count,
            "retrieval_time_ms": self.retrieval_time_ms,
            "generation_time_ms": self.generation_time_ms,
            "execution_time_ms": self.execution_time_ms,
            "total_time_ms": self.total_time_ms,
            "model": self.model,
            "tokens_used": self.tokens_used,
            "insights": self.insights,
            "error": self.error,
        }


class SchemaContext:
    """Manages database schema for RAG context."""
    
    SCHEMA_DDL = """
-- Market Indices (STI, SPX, NDX, DJI)
CREATE TABLE indices (
    symbol VARCHAR PRIMARY KEY,  -- e.g., 'STI', 'SPX'
    date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT
);

-- Daily Stock Prices
CREATE TABLE market_data_daily (
    symbol VARCHAR NOT NULL,  -- e.g., 'D05.SI', 'AAPL'
    date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT,
    PRIMARY KEY (symbol, date)
);

-- Securities Master
CREATE TABLE securities_master (
    symbol VARCHAR PRIMARY KEY,
    name VARCHAR,
    sector VARCHAR,
    exchange VARCHAR,
    is_active BOOLEAN DEFAULT TRUE
);

-- Technical Indicators
CREATE TABLE technical_indicators (
    symbol VARCHAR NOT NULL,
    date DATE NOT NULL,
    rsi_14 DOUBLE,      -- Relative Strength Index (14-day)
    macd DOUBLE,        -- MACD line
    macd_signal DOUBLE, -- Signal line
    sma_20 DOUBLE,      -- 20-day Simple Moving Average
    PRIMARY KEY (symbol, date)
);

-- Alerts
CREATE TABLE alerts (
    id INTEGER PRIMARY KEY,
    symbol VARCHAR,
    alert_type VARCHAR,
    threshold DOUBLE,
    triggered_at TIMESTAMP
);

-- Risk Metrics
CREATE TABLE risk_metrics (
    symbol VARCHAR NOT NULL,
    date DATE NOT NULL,
    var_95 DOUBLE,       -- Value at Risk (95%)
    volatility_30d DOUBLE,
    beta DOUBLE,
    sharpe_ratio DOUBLE,
    PRIMARY KEY (symbol, date)
);
"""
    
    @classmethod
    def get_full_context(cls) -> str:
        return cls.SCHEMA_DDL


class NL2SQLAgent:
    """
    Natural Language to SQL Agent using in-house LLM.
    
    Flow:
    1. Build context (schema + examples)
    2. Send to LLM for SQL generation
    3. Parse and validate SQL
    4. Execute on database
    5. Return results
    """
    
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        db_executor: Optional[Any] = None,
    ):
        self.llm = llm_client or get_default_client()
        self.db_executor = db_executor
        self.schema_context = SchemaContext()
    
    def _build_prompt(self, question: str) -> tuple[str, str]:
        """Build system prompt and user prompt."""
        schema = self.schema_context.get_full_context()
        
        system_prompt = SQL_SYSTEM_PROMPT.format(schema=schema)
        
        user_prompt = f"""{SQL_EXAMPLES}

Now generate SQL for this question:
Q: {question}
SQL:"""
        
        return system_prompt, user_prompt
    
    def _extract_sql(self, response: str) -> str:
        """Extract SQL from LLM response."""
        text = response.strip()
        
        # Remove markdown code blocks if present
        if "```sql" in text:
            match = re.search(r"```sql\s*(.*?)\s*```", text, re.DOTALL)
            if match:
                text = match.group(1)
        elif "```" in text:
            match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
            if match:
                text = match.group(1)
        
        # Clean up
        text = text.strip()
        
        # Remove any trailing explanation
        if "\n\n" in text:
            text = text.split("\n\n")[0]
        
        # Ensure it starts with SELECT, WITH, etc.
        lines = text.split("\n")
        sql_lines = []
        started = False
        for line in lines:
            line_upper = line.strip().upper()
            if line_upper.startswith(("SELECT", "WITH", "INSERT", "UPDATE", "DELETE")):
                started = True
            if started:
                sql_lines.append(line)
        
        return "\n".join(sql_lines).strip() if sql_lines else text
    
    def _validate_sql(self, sql: str) -> tuple[bool, str]:
        """Basic SQL validation."""
        if not sql:
            return False, "Empty SQL"
        
        sql_upper = sql.upper()
        
        # Must start with valid SQL keyword
        if not any(sql_upper.startswith(kw) for kw in ["SELECT", "WITH"]):
            return False, "SQL must start with SELECT or WITH"
        
        # Check for dangerous operations
        dangerous = ["DROP", "DELETE", "TRUNCATE", "ALTER", "CREATE", "INSERT", "UPDATE"]
        for kw in dangerous:
            if kw in sql_upper and "SELECT" not in sql_upper:
                return False, f"Dangerous operation detected: {kw}"
        
        return True, ""
    
    async def generate_sql(self, question: str) -> tuple[str, LLMResponse]:
        """Generate SQL from natural language question."""
        system_prompt, user_prompt = self._build_prompt(question)
        
        response = await self.llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
        )
        
        sql = self._extract_sql(response.text)
        
        return sql, response
    
    async def query(
        self,
        question: str,
        execute: bool = True,
        generate_insights: bool = False,
    ) -> AgentResponse:
        """
        Full query pipeline: question -> SQL -> execution -> results.
        
        Args:
            question: Natural language question
            execute: Whether to execute the generated SQL
            generate_insights: Whether to generate AI insights on results
        """
        start_time = time.perf_counter()
        
        # Step 1: Generate SQL
        try:
            sql, llm_response = await self.generate_sql(question)
            generation_time = llm_response.generation_time_ms
        except Exception as e:
            logger.error(f"SQL generation failed: {e}")
            return AgentResponse(
                question=question,
                sql="",
                results=[],
                row_count=0,
                error=f"SQL generation failed: {str(e)}",
                total_time_ms=(time.perf_counter() - start_time) * 1000,
            )
        
        # Step 2: Validate SQL
        is_valid, validation_error = self._validate_sql(sql)
        if not is_valid:
            return AgentResponse(
                question=question,
                sql=sql,
                results=[],
                row_count=0,
                error=f"SQL validation failed: {validation_error}",
                generation_time_ms=generation_time,
                model=llm_response.model,
                tokens_used=llm_response.total_tokens,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
            )
        
        # Step 3: Execute SQL (if executor available)
        results = []
        row_count = 0
        execution_time = 0.0
        
        if execute and self.db_executor:
            exec_start = time.perf_counter()
            try:
                results, row_count = await self.db_executor.execute(sql)
                execution_time = (time.perf_counter() - exec_start) * 1000
            except Exception as e:
                logger.error(f"SQL execution failed: {e}")
                return AgentResponse(
                    question=question,
                    sql=sql,
                    results=[],
                    row_count=0,
                    error=f"SQL execution failed: {str(e)}",
                    generation_time_ms=generation_time,
                    model=llm_response.model,
                    tokens_used=llm_response.total_tokens,
                    total_time_ms=(time.perf_counter() - start_time) * 1000,
                )
        
        # Step 4: Generate insights (optional)
        insights = None
        if generate_insights and results:
            insights = await self._generate_insights(question, sql, results)
        
        total_time = (time.perf_counter() - start_time) * 1000
        
        return AgentResponse(
            question=question,
            sql=sql,
            results=results,
            row_count=row_count,
            generation_time_ms=generation_time,
            execution_time_ms=execution_time,
            total_time_ms=total_time,
            model=llm_response.model,
            tokens_used=llm_response.total_tokens,
            insights=insights,
        )
    
    async def _generate_insights(
        self,
        question: str,
        sql: str,
        results: List[Dict[str, Any]],
    ) -> str:
        """Generate business insights from query results."""
        # Limit results for context
        sample_results = results[:10] if len(results) > 10 else results
        
        insight_prompt = f"""Analyze these query results and provide business insights.

Original Question: {question}

SQL Query:
{sql}

Results:
{sample_results}

Provide 2-3 concise, actionable insights for a quant finance analyst. Focus on:
- Key findings
- Trends or patterns
- Potential trading signals or risk factors
"""
        
        system = "You are a senior quant analyst. Provide brief, actionable insights."
        
        try:
            response = await self.llm.generate(
                prompt=insight_prompt,
                system_prompt=system,
            )
            return response.text.strip()
        except Exception as e:
            logger.warning(f"Insights generation failed: {e}")
            return None


class DatabaseExecutor:
    """Executes SQL on DuckDB."""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
    
    async def execute(self, sql: str) -> tuple[List[Dict[str, Any]], int]:
        """Execute SQL and return results."""
        import duckdb
        from datetime import date, datetime
        
        conn = duckdb.connect(self.db_path, read_only=True)
        try:
            result = conn.execute(sql)
            columns = [desc[0] for desc in result.description]
            rows = result.fetchall()
            
            # Convert to list of dicts with JSON-serializable values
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
