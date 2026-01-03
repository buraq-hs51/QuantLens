"""
Intelligent NL2SQL Agent with Schema-Aware Routing
===================================================

Production-grade agent that:
1. Uses intelligent routing to determine correct tables BEFORE LLM
2. Injects table constraints into prompt
3. Uses fast query templates for common patterns
4. Falls back to LLM only for complex queries

This fixes the core issue: LLM picking wrong tables.
"""

import re
import time
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from enum import Enum

from src.agents.llm_client import BaseLLMClient, LLMResponse, get_default_client
from src.intelligence.schema_router import SchemaRouter, QueryContext
from src.intelligence.fast_query_engine import FastQueryEngine, QueryCache

logger = logging.getLogger(__name__)


class QueryMode(Enum):
    """Query execution mode."""
    TEMPLATE = "template"      # Use pre-compiled template (fastest)
    GUIDED_LLM = "guided_llm"  # LLM with table constraints
    FULL_LLM = "full_llm"      # Full LLM generation


@dataclass
class IntelligentResponse:
    """Enhanced response with routing metadata."""
    
    question: str
    sql: str
    results: List[Dict[str, Any]]
    row_count: int
    
    # Routing info
    mode: str = ""
    routed_tables: List[str] = None
    entities_detected: Dict[str, List[str]] = None
    
    # Timing
    routing_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    # Cache info
    cache_hit: bool = False
    
    # LLM metadata
    model: str = ""
    tokens_used: int = 0
    
    # Optional insights
    insights: Optional[str] = None
    
    # Error info
    error: Optional[str] = None
    
    def __post_init__(self):
        if self.routed_tables is None:
            self.routed_tables = []
        if self.entities_detected is None:
            self.entities_detected = {}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "sql": self.sql,
            "results": self.results,
            "row_count": self.row_count,
            "mode": self.mode,
            "routed_tables": self.routed_tables,
            "entities_detected": self.entities_detected,
            "routing_time_ms": round(self.routing_time_ms, 2),
            "generation_time_ms": round(self.generation_time_ms, 2),
            "execution_time_ms": round(self.execution_time_ms, 2),
            "total_time_ms": round(self.total_time_ms, 2),
            "cache_hit": self.cache_hit,
            "model": self.model,
            "tokens_used": self.tokens_used,
            "insights": self.insights,
            "error": self.error,
        }


# Optimized system prompt with table injection
GUIDED_SQL_PROMPT = """You are an expert SQL query generator for a quantitative finance database.

=== SCHEMA ===
{schema}

=== CRITICAL: USE THESE TABLES ===
Based on analysis of the question, you MUST use these tables:
{required_tables}

Detected entities: {entities}

=== RULES ===
1. Output ONLY the SQL query - no explanations, no markdown
2. You MUST query the tables specified above
3. Use proper aliases: m for market_data_daily, i for indices, t for technical_indicators
4. For latest data: ORDER BY date DESC LIMIT 1
5. For comparisons: Use WHERE symbol IN (...)
6. Include all date and symbol columns in output

=== EXAMPLES FOR YOUR TABLES ===
{relevant_examples}
"""

# Table-specific examples
TABLE_EXAMPLES = {
    "market_data_daily": """
-- Get stock price
SELECT symbol, date, close as price FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 1

-- Get multiple stock prices
SELECT symbol, date, close as price FROM market_data_daily WHERE symbol IN ('AAPL', 'MSFT') ORDER BY date DESC LIMIT 10

-- Stock OHLCV data
SELECT symbol, date, open, high, low, close, volume FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 5

-- Daily returns
SELECT symbol, date, close, (close - open) / open * 100 as return_pct FROM market_data_daily WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 5
""",
    
    "indices": """
-- Get index value
SELECT symbol, date, close as value FROM indices WHERE symbol = 'STI' ORDER BY date DESC LIMIT 1

-- Get S&P 500 data
SELECT symbol, date, open, high, low, close FROM indices WHERE symbol = 'SPX' ORDER BY date DESC LIMIT 5

-- Compare indices
SELECT symbol, date, close FROM indices WHERE symbol IN ('SPX', 'NDX', 'DJI') ORDER BY date DESC LIMIT 10
""",
    
    "technical_indicators": """
-- Get RSI for a stock
SELECT symbol, date, rsi_14 FROM technical_indicators WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 1

-- Get all indicators
SELECT symbol, date, rsi_14, macd, macd_signal, sma_20 FROM technical_indicators WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 5

-- Overbought stocks (RSI > 70)
SELECT symbol, date, rsi_14 FROM technical_indicators WHERE rsi_14 > 70 ORDER BY rsi_14 DESC LIMIT 10
""",
    
    "securities_master": """
-- Get stock info
SELECT symbol, name, sector, exchange FROM securities_master WHERE symbol = 'AAPL'

-- Get sector stocks
SELECT symbol, name, sector FROM securities_master WHERE sector = 'Technology'

-- All active securities
SELECT symbol, name, sector, exchange FROM securities_master WHERE is_active = true
""",
    
    "risk_metrics": """
-- Get risk metrics
SELECT symbol, date, var_95, volatility_20d, beta, sharpe_ratio FROM risk_metrics WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 1

-- High volatility stocks
SELECT symbol, volatility_20d, beta FROM risk_metrics WHERE date = (SELECT MAX(date) FROM risk_metrics) ORDER BY volatility_20d DESC LIMIT 10
""",
}


class IntelligentNL2SQLAgent:
    """
    Production-grade NL2SQL agent with intelligent routing.
    
    Architecture:
    1. SchemaRouter: Determines correct tables from question
    2. FastQueryEngine: Handles common patterns without LLM
    3. Guided LLM: Injects table constraints for complex queries
    
    This eliminates the "wrong table" problem by pre-determining
    tables before SQL generation.
    """
    
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        db_path: str = "data/warehouse.duckdb",
        enable_cache: bool = True,
    ):
        self.llm = llm_client or get_default_client()
        self.db_path = db_path
        
        # Intelligence layer
        self.router = SchemaRouter()
        self.fast_engine = FastQueryEngine(db_path)
        self.cache = QueryCache(max_size=1000, ttl_seconds=300) if enable_cache else None
        
        # Schema for prompts
        self.schema_ddl = self._get_schema_ddl()
        
        logger.info("IntelligentNL2SQLAgent initialized")
    
    def _get_schema_ddl(self) -> str:
        """Get schema DDL for prompts."""
        return """
-- Market Indices (STI, SPX, NDX, DJI only)
CREATE TABLE indices (
    symbol VARCHAR,  -- STI, SPX, NDX, DJI
    date DATE,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    volume BIGINT
);

-- Individual Stocks (AAPL, MSFT, GOOGL, etc.)
CREATE TABLE market_data_daily (
    symbol VARCHAR,  -- AAPL, MSFT, GOOGL, D05.SI, O39.SI
    date DATE,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE,
    volume BIGINT, adjusted_close DOUBLE
);

-- Securities Metadata
CREATE TABLE securities_master (
    symbol VARCHAR, name VARCHAR, sector VARCHAR,
    exchange VARCHAR, is_active BOOLEAN
);

-- Technical Indicators
CREATE TABLE technical_indicators (
    symbol VARCHAR, date DATE,
    rsi_14 DOUBLE, macd DOUBLE, macd_signal DOUBLE, sma_20 DOUBLE
);

-- Risk Metrics
CREATE TABLE risk_metrics (
    symbol VARCHAR, date DATE,
    var_95 DOUBLE, volatility_20d DOUBLE, volatility_60d DOUBLE,
    beta DOUBLE, sharpe_ratio DOUBLE, alpha DOUBLE
);
"""
    
    async def query(
        self,
        question: str,
        execute: bool = True,
    ) -> IntelligentResponse:
        """
        Full intelligent query pipeline.
        
        Flow:
        1. Check cache
        2. Route to correct tables
        3. Try fast template
        4. Fall back to guided LLM
        5. Execute and return
        """
        start_time = time.perf_counter()
        
        # Step 1: Check cache
        if self.cache:
            cached = self.cache.get(question)
            if cached:
                logger.debug(f"Cache hit for: {question[:50]}")
                return IntelligentResponse(
                    question=question,
                    sql=cached["sql"],
                    results=cached["results"],
                    row_count=cached["row_count"],
                    mode="cached",
                    cache_hit=True,
                    total_time_ms=(time.perf_counter() - start_time) * 1000,
                )
        
        # Step 2: Route to correct tables
        routing_start = time.perf_counter()
        context = self.router.route(question)
        routing_time = (time.perf_counter() - routing_start) * 1000
        
        logger.info(f"Routed '{question[:50]}...' -> Tables: {context.tables}, Entities: {context.entities}")
        
        # Step 3: Try fast template (for simple queries)
        template_sql = self._try_fast_template(context)
        if template_sql:
            return await self._execute_template(
                question, template_sql, context, routing_time, start_time
            )
        
        # Step 4: Use guided LLM
        return await self._execute_guided_llm(
            question, context, routing_time, start_time
        )
    
    def _try_fast_template(self, context: QueryContext) -> Optional[str]:
        """
        Try to match a fast template for common patterns.
        Returns SQL if matched, None otherwise.
        """
        entities = context.entities
        tables = context.tables
        
        # Single stock/index price query
        if context.intent.name in ["PRICE", "CURRENT_VALUE"]:
            symbols = entities.get("tickers", []) or entities.get("indices", [])
            if symbols and len(symbols) == 1:
                symbol = symbols[0]
                if "indices" in tables:
                    return f"SELECT symbol, date, close as price FROM indices WHERE symbol = '{symbol}' ORDER BY date DESC LIMIT 1"
                else:
                    return f"SELECT symbol, date, close as price FROM market_data_daily WHERE symbol = '{symbol}' ORDER BY date DESC LIMIT 1"
        
        # Multiple symbols comparison
        if len(entities.get("tickers", [])) > 1:
            symbols = entities["tickers"]
            symbols_str = ", ".join(f"'{s}'" for s in symbols)
            return f"SELECT symbol, date, close as price FROM market_data_daily WHERE symbol IN ({symbols_str}) ORDER BY date DESC, symbol LIMIT 20"
        
        # Technical indicators query
        if "technical_indicators" in tables:
            symbols = entities.get("tickers", [])
            if symbols:
                symbol = symbols[0]
                return f"SELECT symbol, date, rsi_14, macd, macd_signal, sma_20 FROM technical_indicators WHERE symbol = '{symbol}' ORDER BY date DESC LIMIT 1"
        
        return None
    
    async def _execute_template(
        self,
        question: str,
        sql: str,
        context: QueryContext,
        routing_time: float,
        start_time: float,
    ) -> IntelligentResponse:
        """Execute template SQL."""
        exec_start = time.perf_counter()
        
        try:
            results, row_count = await self._execute_sql(sql)
            execution_time = (time.perf_counter() - exec_start) * 1000
            
            response = IntelligentResponse(
                question=question,
                sql=sql,
                results=results,
                row_count=row_count,
                mode=QueryMode.TEMPLATE.value,
                routed_tables=context.tables,
                entities_detected=context.entities,
                routing_time_ms=routing_time,
                execution_time_ms=execution_time,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
            )
            
            # Cache successful result
            if self.cache and results:
                self.cache.set(question, {
                    "sql": sql,
                    "results": results,
                    "row_count": row_count,
                })
            
            return response
            
        except Exception as e:
            logger.error(f"Template execution failed: {e}")
            # Fall back to guided LLM
            return await self._execute_guided_llm(
                question, context, routing_time, start_time
            )
    
    async def _execute_guided_llm(
        self,
        question: str,
        context: QueryContext,
        routing_time: float,
        start_time: float,
    ) -> IntelligentResponse:
        """Execute with guided LLM (table constraints injected)."""
        
        # Build table-constrained prompt
        tables_desc = self._format_tables_for_prompt(context.tables)
        entities_desc = self._format_entities_for_prompt(context.entities)
        examples = self._get_relevant_examples(context.tables)
        
        system_prompt = GUIDED_SQL_PROMPT.format(
            schema=self.schema_ddl,
            required_tables=tables_desc,
            entities=entities_desc,
            relevant_examples=examples,
        )
        
        user_prompt = f"Generate SQL for: {question}\nSQL:"
        
        # Generate SQL
        gen_start = time.perf_counter()
        try:
            llm_response = await self.llm.generate(
                prompt=user_prompt,
                system_prompt=system_prompt,
            )
            generation_time = (time.perf_counter() - gen_start) * 1000
            
            sql = self._extract_sql(llm_response.text)
            
            # Validate SQL uses correct tables
            sql = self._enforce_table_constraints(sql, context)
            
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            return IntelligentResponse(
                question=question,
                sql="",
                results=[],
                row_count=0,
                mode=QueryMode.GUIDED_LLM.value,
                error=f"SQL generation failed: {str(e)}",
                total_time_ms=(time.perf_counter() - start_time) * 1000,
            )
        
        # Execute SQL
        exec_start = time.perf_counter()
        try:
            results, row_count = await self._execute_sql(sql)
            execution_time = (time.perf_counter() - exec_start) * 1000
            
            response = IntelligentResponse(
                question=question,
                sql=sql,
                results=results,
                row_count=row_count,
                mode=QueryMode.GUIDED_LLM.value,
                routed_tables=context.tables,
                entities_detected=context.entities,
                routing_time_ms=routing_time,
                generation_time_ms=generation_time,
                execution_time_ms=execution_time,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
                model=llm_response.model,
                tokens_used=llm_response.total_tokens,
            )
            
            # Cache successful result
            if self.cache and results:
                self.cache.set(question, {
                    "sql": sql,
                    "results": results,
                    "row_count": row_count,
                })
            
            return response
            
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return IntelligentResponse(
                question=question,
                sql=sql,
                results=[],
                row_count=0,
                mode=QueryMode.GUIDED_LLM.value,
                routed_tables=context.tables,
                error=f"SQL execution failed: {str(e)}",
                generation_time_ms=generation_time,
                total_time_ms=(time.perf_counter() - start_time) * 1000,
            )
    
    def _format_tables_for_prompt(self, tables: List[str]) -> str:
        """Format tables for prompt injection."""
        table_info = {
            "market_data_daily": "market_data_daily - Use for INDIVIDUAL STOCKS (AAPL, MSFT, GOOGL, etc.)",
            "indices": "indices - Use ONLY for MARKET INDICES (STI, SPX, NDX, DJI)",
            "technical_indicators": "technical_indicators - Use for RSI, MACD, SMA indicators",
            "securities_master": "securities_master - Use for stock metadata, sectors",
            "risk_metrics": "risk_metrics - Use for VaR, volatility, beta, Sharpe",
        }
        
        lines = []
        for table in tables:
            if table in table_info:
                lines.append(f"  ✓ {table_info[table]}")
        
        return "\n".join(lines) if lines else "  ✓ market_data_daily (default)"
    
    def _format_entities_for_prompt(self, entities: Dict) -> str:
        """Format detected entities for prompt."""
        parts = []
        
        if entities.get("tickers"):
            parts.append(f"Stocks: {', '.join(entities['tickers'])}")
        if entities.get("indices"):
            parts.append(f"Indices: {', '.join(entities['indices'])}")
        if entities.get("sectors"):
            parts.append(f"Sectors: {', '.join(entities['sectors'])}")
        if entities.get("metrics"):
            parts.append(f"Metrics: {', '.join(entities['metrics'])}")
        
        return "; ".join(parts) if parts else "None detected"
    
    def _get_relevant_examples(self, tables: List[str]) -> str:
        """Get examples relevant to detected tables."""
        examples = []
        for table in tables:
            if table in TABLE_EXAMPLES:
                examples.append(TABLE_EXAMPLES[table])
        return "\n".join(examples) if examples else TABLE_EXAMPLES["market_data_daily"]
    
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
    
    def _enforce_table_constraints(self, sql: str, context: QueryContext) -> str:
        """
        Post-process SQL to enforce correct tables.
        This is a safety net if LLM still uses wrong tables.
        """
        # Check if LLM used wrong table for stocks
        tickers = context.entities.get("tickers", [])
        indices_symbols = context.entities.get("indices", [])
        
        # If we detected stock tickers but SQL uses indices table
        if tickers and "indices" in context.tables:
            # This shouldn't happen with proper routing, but check anyway
            pass
        
        # If SQL queries indices for stock tickers, fix it
        if tickers and "FROM indices" in sql.upper() and "market_data_daily" in context.tables:
            logger.warning("LLM used indices for stock query - correcting")
            sql = re.sub(r'\bFROM\s+indices\b', 'FROM market_data_daily', sql, flags=re.IGNORECASE)
        
        return sql
    
    async def _execute_sql(self, sql: str) -> Tuple[List[Dict[str, Any]], int]:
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
    
    async def explain_routing(self, question: str) -> Dict[str, Any]:
        """
        Explain how a question would be routed.
        Useful for debugging and transparency.
        """
        context = self.router.route(question)
        
        return {
            "question": question,
            "intent": context.intent.name,
            "tables": context.tables,
            "entities": context.entities,
            "confidence": context.confidence,
            "template_available": self._try_fast_template(context) is not None,
        }


# Singleton instance
_agent_instance: Optional[IntelligentNL2SQLAgent] = None


def get_intelligent_agent(
    db_path: str = "data/warehouse.duckdb",
    force_new: bool = False,
) -> IntelligentNL2SQLAgent:
    """Get or create the intelligent agent singleton."""
    global _agent_instance
    
    if _agent_instance is None or force_new:
        _agent_instance = IntelligentNL2SQLAgent(db_path=db_path)
    
    return _agent_instance
