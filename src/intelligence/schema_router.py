"""
Intelligent Schema Router - Maps business questions to correct tables.

This module acts as the "data analyst brain" that understands:
1. What data exists in which tables
2. What business questions map to which tables
3. How to join tables for complex queries
4. Symbol mappings (AAPL vs indices like SPX)

For a quant PM asking any question, this routes to the right data.
"""

import re
import logging
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """What the user wants to know."""
    PRICE_CURRENT = "price_current"          # Current/latest price
    PRICE_HISTORY = "price_history"          # Historical prices
    PRICE_COMPARE = "price_compare"          # Compare multiple assets
    PERFORMANCE = "performance"              # Returns, performance
    TECHNICAL = "technical"                  # RSI, MACD, SMA, etc.
    RISK = "risk"                            # VaR, volatility, beta
    VOLUME = "volume"                        # Volume analysis
    SCREENING = "screening"                  # Find stocks matching criteria
    RANKING = "ranking"                      # Top/bottom N by metric
    SECTOR = "sector"                        # Sector analysis
    METADATA = "metadata"                    # Stock info, name, sector


class AssetType(Enum):
    """Type of financial asset."""
    STOCK = "stock"              # Individual stocks (AAPL, MSFT, etc.)
    INDEX = "index"              # Market indices (SPX, NDX, STI, DJI)
    BOTH = "both"                # Could be either
    UNKNOWN = "unknown"


@dataclass
class TableInfo:
    """Metadata about a database table."""
    name: str
    description: str
    columns: List[str]
    key_columns: List[str]  # Most important columns for queries
    has_date: bool = True
    has_symbol: bool = True
    asset_types: List[AssetType] = field(default_factory=list)
    use_cases: List[str] = field(default_factory=list)


@dataclass 
class QueryContext:
    """Extracted context from user's question."""
    intent: QueryIntent
    asset_type: AssetType
    symbols: List[str]
    metrics: List[str]
    time_period: Optional[str]
    limit: Optional[int]
    order_direction: str  # ASC or DESC
    tables_needed: List[str]
    confidence: float


class SchemaRouter:
    """
    Intelligent router that understands your database and maps questions to queries.
    
    Your Database Schema:
    - indices: Market indices (SPX, NDX, STI, DJI) - OHLCV data
    - market_data_daily: Individual stocks (AAPL, MSFT, GOOGL, D05.SI, O39.SI) - OHLCV data  
    - securities_master: Stock metadata (name, sector, industry)
    - technical_indicators: RSI, MACD, SMA, Bollinger Bands
    - risk_metrics: VaR, volatility, beta, Sharpe ratio
    - alerts: Price alerts (currently empty)
    """
    
    # Known symbols by type
    INDEX_SYMBOLS = {'SPX', 'NDX', 'STI', 'DJI', 'SPY', 'QQQ', 'DIA'}
    STOCK_SYMBOLS = {'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 
                     'D05.SI', 'O39.SI', 'JPM', 'GS', 'MS'}
    
    # Table definitions with full context
    TABLES = {
        'indices': TableInfo(
            name='indices',
            description='Market indices OHLCV data - SPX (S&P 500), NDX (NASDAQ 100), STI (Straits Times), DJI (Dow Jones)',
            columns=['symbol', 'date', 'open', 'high', 'low', 'close', 'volume'],
            key_columns=['symbol', 'date', 'close', 'volume'],
            asset_types=[AssetType.INDEX],
            use_cases=['index prices', 'market performance', 'SPX', 'NDX', 'STI', 'DJI', 
                      'S&P 500', 'NASDAQ', 'Dow Jones', 'Straits Times']
        ),
        'market_data_daily': TableInfo(
            name='market_data_daily',
            description='Individual stock OHLCV data - AAPL, MSFT, GOOGL, Singapore stocks (D05.SI, O39.SI)',
            columns=['symbol', 'date', 'open', 'high', 'low', 'close', 'volume', 'adjusted_close'],
            key_columns=['symbol', 'date', 'close', 'volume', 'adjusted_close'],
            asset_types=[AssetType.STOCK],
            use_cases=['stock prices', 'AAPL', 'MSFT', 'GOOGL', 'Apple', 'Microsoft', 
                      'Google', 'DBS', 'OCBC', 'stock performance', 'stock volume']
        ),
        'securities_master': TableInfo(
            name='securities_master',
            description='Stock metadata - company name, sector, industry, exchange',
            columns=['symbol', 'name', 'sector', 'industry', 'exchange', 'currency', 'is_active', 'created_at'],
            key_columns=['symbol', 'name', 'sector'],
            has_date=False,
            asset_types=[AssetType.STOCK],
            use_cases=['stock info', 'company name', 'sector', 'industry', 'which stocks', 
                      'list stocks', 'tech stocks', 'technology sector']
        ),
        'technical_indicators': TableInfo(
            name='technical_indicators',
            description='Technical analysis indicators - RSI, MACD, SMA, Bollinger Bands',
            columns=['symbol', 'date', 'rsi_14', 'macd', 'macd_signal', 'macd_histogram', 
                    'bb_upper', 'bb_middle', 'bb_lower', 'sma_20', 'sma_50', 'sma_200', 'atr_14'],
            key_columns=['symbol', 'date', 'rsi_14', 'macd', 'sma_20', 'sma_50'],
            asset_types=[AssetType.STOCK, AssetType.INDEX],
            use_cases=['RSI', 'MACD', 'SMA', 'moving average', 'technical analysis',
                      'overbought', 'oversold', 'momentum', 'trend', 'bollinger']
        ),
        'risk_metrics': TableInfo(
            name='risk_metrics',
            description='Risk analytics - VaR, volatility, beta, Sharpe ratio, alpha',
            columns=['symbol', 'date', 'volatility_20d', 'volatility_60d', 'var_95', 'var_99',
                    'sharpe_ratio', 'sortino_ratio', 'max_drawdown', 'beta', 'alpha'],
            key_columns=['symbol', 'date', 'volatility_20d', 'var_95', 'sharpe_ratio', 'beta'],
            asset_types=[AssetType.STOCK, AssetType.INDEX],
            use_cases=['risk', 'VaR', 'volatility', 'beta', 'alpha', 'Sharpe', 'Sortino',
                      'drawdown', 'risk metrics', 'risk analysis']
        )
    }
    
    # Intent detection patterns
    INTENT_PATTERNS = {
        QueryIntent.PRICE_CURRENT: [
            r'current\s+price', r'latest\s+price', r'price\s+now', r'what\s+is\s+\w+\s+trading',
            r'price\s+of', r'how\s+much\s+is', r'what\'s\s+\w+\s+at'
        ],
        QueryIntent.PRICE_HISTORY: [
            r'price\s+history', r'historical\s+price', r'past\s+\d+\s+(days?|weeks?|months?)',
            r'last\s+\d+\s+(days?|weeks?|months?)', r'since\s+', r'from\s+\w+\s+to'
        ],
        QueryIntent.PRICE_COMPARE: [
            r'compare', r'vs\.?', r'versus', r'against', r'difference\s+between',
            r'\w+\s+and\s+\w+', r'both\s+\w+\s+and'
        ],
        QueryIntent.PERFORMANCE: [
            r'performance', r'return', r'gain', r'loss', r'change', r'growth',
            r'up\s+or\s+down', r'how\s+did\s+\w+\s+do', r'YTD', r'MTD', r'QTD'
        ],
        QueryIntent.TECHNICAL: [
            r'RSI', r'MACD', r'SMA', r'EMA', r'moving\s+average', r'bollinger',
            r'technical', r'indicator', r'overbought', r'oversold', r'momentum',
            r'trend', r'signal', r'crossover'
        ],
        QueryIntent.RISK: [
            r'risk', r'VaR', r'value\s+at\s+risk', r'volatility', r'beta', r'alpha',
            r'sharpe', r'sortino', r'drawdown', r'risky', r'safe'
        ],
        QueryIntent.VOLUME: [
            r'volume', r'trading\s+volume', r'most\s+traded', r'liquidity',
            r'high\s+volume', r'low\s+volume'
        ],
        QueryIntent.SCREENING: [
            r'stocks?\s+with', r'stocks?\s+where', r'filter', r'screen',
            r'find\s+stocks?', r'which\s+stocks?', r'stocks?\s+that'
        ],
        QueryIntent.RANKING: [
            r'top\s+\d+', r'bottom\s+\d+', r'best', r'worst', r'highest', r'lowest',
            r'most', r'least', r'rank', r'leader', r'laggard'
        ],
        QueryIntent.SECTOR: [
            r'sector', r'industry', r'tech\s+stocks?', r'technology', r'finance',
            r'healthcare', r'energy', r'by\s+sector'
        ],
        QueryIntent.METADATA: [
            r'what\s+is\s+\w+', r'tell\s+me\s+about', r'info\s+on', r'information',
            r'company\s+name', r'which\s+exchange', r'list\s+all'
        ]
    }
    
    # Metric to column mapping
    METRIC_MAPPINGS = {
        # Price metrics
        'price': 'close',
        'open': 'open',
        'high': 'high', 
        'low': 'low',
        'close': 'close',
        'volume': 'volume',
        
        # Technical indicators
        'rsi': 'rsi_14',
        'macd': 'macd',
        'sma': 'sma_20',
        'sma20': 'sma_20',
        'sma50': 'sma_50',
        'sma200': 'sma_200',
        
        # Risk metrics
        'volatility': 'volatility_20d',
        'var': 'var_95',
        'beta': 'beta',
        'alpha': 'alpha',
        'sharpe': 'sharpe_ratio',
        'drawdown': 'max_drawdown'
    }
    
    def __init__(self):
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns for speed."""
        self._intent_patterns = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self._intent_patterns[intent] = [re.compile(p, re.IGNORECASE) for p in patterns]
        
        # Symbol extraction pattern
        self._symbol_pattern = re.compile(
            r'\b([A-Z]{1,5}(?:\.[A-Z]{2})?)\b'  # AAPL, MSFT, D05.SI
        )
        
        # Number extraction for limits
        self._limit_pattern = re.compile(r'\b(?:top|bottom|first|last)\s+(\d+)\b', re.IGNORECASE)
        self._days_pattern = re.compile(r'\b(?:last|past)\s+(\d+)\s+(days?|weeks?|months?)\b', re.IGNORECASE)
    
    def extract_symbols(self, question: str) -> Tuple[List[str], AssetType]:
        """Extract stock/index symbols and determine asset type."""
        # Find all potential symbols
        matches = self._symbol_pattern.findall(question.upper())
        
        symbols = []
        asset_types = set()
        
        for match in matches:
            if match in self.INDEX_SYMBOLS:
                symbols.append(match)
                asset_types.add(AssetType.INDEX)
            elif match in self.STOCK_SYMBOLS or '.' in match:  # Singapore stocks have .SI
                symbols.append(match)
                asset_types.add(AssetType.STOCK)
        
        # Check for stock names
        stock_name_map = {
            'apple': 'AAPL', 'microsoft': 'MSFT', 'google': 'GOOGL', 'alphabet': 'GOOGL',
            'amazon': 'AMZN', 'nvidia': 'NVDA', 'meta': 'META', 'facebook': 'META',
            'tesla': 'TSLA', 'dbs': 'D05.SI', 'ocbc': 'O39.SI'
        }
        
        question_lower = question.lower()
        for name, symbol in stock_name_map.items():
            if name in question_lower and symbol not in symbols:
                symbols.append(symbol)
                asset_types.add(AssetType.STOCK)
        
        # Check for index names
        index_name_map = {
            's&p': 'SPX', 's&p 500': 'SPX', 'sp500': 'SPX',
            'nasdaq': 'NDX', 'nasdaq 100': 'NDX', 'nasdaq100': 'NDX',
            'dow': 'DJI', 'dow jones': 'DJI',
            'straits times': 'STI', 'sti': 'STI'
        }
        
        for name, symbol in index_name_map.items():
            if name in question_lower and symbol not in symbols:
                symbols.append(symbol)
                asset_types.add(AssetType.INDEX)
        
        # Determine overall asset type
        if len(asset_types) == 0:
            return symbols, AssetType.UNKNOWN
        elif len(asset_types) == 1:
            return symbols, list(asset_types)[0]
        else:
            return symbols, AssetType.BOTH
    
    def detect_intent(self, question: str) -> QueryIntent:
        """Detect what the user wants to know."""
        question_lower = question.lower()
        
        # Score each intent
        intent_scores = {}
        for intent, patterns in self._intent_patterns.items():
            score = sum(1 for p in patterns if p.search(question_lower))
            if score > 0:
                intent_scores[intent] = score
        
        if not intent_scores:
            # Default based on question structure
            if any(word in question_lower for word in ['how much', 'what is', 'price']):
                return QueryIntent.PRICE_CURRENT
            return QueryIntent.PRICE_HISTORY
        
        return max(intent_scores, key=intent_scores.get)
    
    def determine_tables(self, intent: QueryIntent, asset_type: AssetType, 
                         question: str) -> List[str]:
        """Determine which tables to query based on intent and asset type."""
        tables = []
        question_lower = question.lower()
        
        # Primary table selection based on intent
        if intent in [QueryIntent.TECHNICAL]:
            tables.append('technical_indicators')
        elif intent == QueryIntent.RISK:
            tables.append('risk_metrics')
            # Fallback to price data if risk_metrics is empty
            tables.append('market_data_daily')
        elif intent in [QueryIntent.METADATA, QueryIntent.SECTOR]:
            tables.append('securities_master')
        else:
            # Price-based queries
            if asset_type == AssetType.INDEX:
                tables.append('indices')
            elif asset_type == AssetType.STOCK:
                tables.append('market_data_daily')
            elif asset_type == AssetType.BOTH:
                tables.extend(['indices', 'market_data_daily'])
            else:
                # Unknown - check for keywords
                if any(word in question_lower for word in ['index', 'spx', 'ndx', 'sti', 'dji', 's&p', 'nasdaq', 'dow']):
                    tables.append('indices')
                else:
                    tables.append('market_data_daily')
        
        # Add securities_master for name/sector info if needed
        if any(word in question_lower for word in ['name', 'company', 'sector', 'industry']):
            if 'securities_master' not in tables:
                tables.append('securities_master')
        
        return tables
    
    def extract_time_period(self, question: str) -> Optional[str]:
        """Extract time period from question."""
        match = self._days_pattern.search(question)
        if match:
            num = match.group(1)
            unit = match.group(2).lower()
            if 'day' in unit:
                return f"{num} days"
            elif 'week' in unit:
                return f"{int(num) * 7} days"
            elif 'month' in unit:
                return f"{int(num) * 30} days"
        
        # Check for specific periods
        question_lower = question.lower()
        if 'ytd' in question_lower or 'year to date' in question_lower:
            return 'YTD'
        if 'mtd' in question_lower or 'month to date' in question_lower:
            return 'MTD'
        if 'today' in question_lower:
            return '1 day'
        if 'this week' in question_lower:
            return '7 days'
        if 'this month' in question_lower:
            return '30 days'
        
        return None
    
    def extract_limit(self, question: str) -> Optional[int]:
        """Extract limit (top N, etc.) from question."""
        match = self._limit_pattern.search(question)
        if match:
            return int(match.group(1))
        return None
    
    def route(self, question: str) -> QueryContext:
        """
        Main routing function - analyzes question and returns full context.
        
        This is what a data analyst does:
        1. Understand what info the business wants
        2. Figure out which tables have that data
        3. Determine how to query it
        """
        # Extract all components
        symbols, asset_type = self.extract_symbols(question)
        intent = self.detect_intent(question)
        tables = self.determine_tables(intent, asset_type, question)
        time_period = self.extract_time_period(question)
        limit = self.extract_limit(question)
        
        # Determine sort direction
        question_lower = question.lower()
        if any(word in question_lower for word in ['top', 'best', 'highest', 'most', 'leader']):
            order_direction = 'DESC'
        elif any(word in question_lower for word in ['bottom', 'worst', 'lowest', 'least', 'laggard']):
            order_direction = 'ASC'
        else:
            order_direction = 'DESC'  # Default to descending for most queries
        
        # Extract metrics mentioned
        metrics = []
        for metric_name, column in self.METRIC_MAPPINGS.items():
            if metric_name in question_lower:
                metrics.append(column)
        
        # Calculate confidence
        confidence = 0.5
        if symbols:
            confidence += 0.2
        if intent != QueryIntent.PRICE_HISTORY:  # Non-default intent
            confidence += 0.1
        if tables:
            confidence += 0.1
        if time_period:
            confidence += 0.1
        
        return QueryContext(
            intent=intent,
            asset_type=asset_type,
            symbols=symbols,
            metrics=metrics,
            time_period=time_period,
            limit=limit,
            order_direction=order_direction,
            tables_needed=tables,
            confidence=min(confidence, 1.0)
        )
    
    def get_schema_context(self, tables: List[str]) -> str:
        """Get schema context string for LLM prompt."""
        context_parts = []
        
        for table_name in tables:
            if table_name in self.TABLES:
                table = self.TABLES[table_name]
                context_parts.append(
                    f"Table: {table.name}\n"
                    f"Description: {table.description}\n"
                    f"Columns: {', '.join(table.columns)}\n"
                    f"Key columns: {', '.join(table.key_columns)}"
                )
        
        return "\n\n".join(context_parts)
    
    def get_routing_hint(self, context: QueryContext) -> str:
        """Generate a hint for the LLM about which tables to use."""
        hints = []
        
        if context.symbols:
            symbols_str = ', '.join(context.symbols)
            if context.asset_type == AssetType.INDEX:
                hints.append(f"Query the 'indices' table for symbols: {symbols_str}")
            elif context.asset_type == AssetType.STOCK:
                hints.append(f"Query the 'market_data_daily' table for symbols: {symbols_str}")
        
        if context.intent == QueryIntent.TECHNICAL:
            hints.append("Use the 'technical_indicators' table for RSI, MACD, SMA data")
        
        if context.intent == QueryIntent.RISK:
            hints.append("Use the 'risk_metrics' table for volatility, VaR, beta, Sharpe ratio")
        
        if context.time_period:
            hints.append(f"Filter for time period: {context.time_period}")
        
        if context.limit:
            hints.append(f"Limit results to {context.limit} rows")
        
        return " | ".join(hints) if hints else ""


# Global instance
_router: Optional[SchemaRouter] = None

def get_schema_router() -> SchemaRouter:
    """Get global schema router instance."""
    global _router
    if _router is None:
        _router = SchemaRouter()
    return _router
