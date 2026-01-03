"""Training prompts for fine-tuning NL2SQL on financial and quant queries."""

from typing import List, Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class TrainingExample:
    """Single training example for NL2SQL."""
    nl_query: str
    sql_query: str
    context: str = ""
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"
    tables_used: List[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "input": f"Context: {self.context}\n\nQuestion: {self.nl_query}",
            "output": self.sql_query,
            "metadata": {
                "difficulty": self.difficulty,
                "category": self.category,
                "tables": self.tables_used or [],
            }
        }


# Training examples organized by category
TRAINING_EXAMPLES: List[TrainingExample] = [
    
    # ==========================================
    # SINGAPORE MARKET (STI) QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="What is the current price of the Singapore index?",
        sql_query="""
SELECT symbol, date, close as price, 
       (close - LAG(close) OVER (ORDER BY date)) as change,
       ROUND((close - LAG(close) OVER (ORDER BY date)) / LAG(close) OVER (ORDER BY date) * 100, 2) as change_percent
FROM index_data 
WHERE symbol = 'STI' 
ORDER BY date DESC 
LIMIT 1;
""",
        context="Tables: index_data(symbol, date, open, high, low, close, volume)",
        difficulty="easy",
        category="singapore",
        tables_used=["index_data"],
    ),
    
    TrainingExample(
        nl_query="Show me the STI price with RSI and MACD indicators",
        sql_query="""
SELECT i.symbol, i.date, i.close as price, 
       t.rsi_14 as rsi, t.macd, t.macd_signal, t.macd_histogram
FROM index_data i
JOIN technical_indicators t ON i.symbol = t.symbol AND i.date = t.date
WHERE i.symbol = 'STI'
ORDER BY i.date DESC
LIMIT 1;
""",
        context="Tables: index_data(symbol, date, open, high, low, close), technical_indicators(symbol, date, rsi_14, macd, macd_signal, macd_histogram)",
        difficulty="medium",
        category="singapore",
        tables_used=["index_data", "technical_indicators"],
    ),
    
    TrainingExample(
        nl_query="What is the 30-day volatility of the Straits Times Index?",
        sql_query="""
SELECT symbol, date, volatility_20d, volatility_60d, garch_vol
FROM risk_metrics
WHERE symbol = 'STI'
ORDER BY date DESC
LIMIT 1;
""",
        context="Tables: risk_metrics(symbol, date, volatility_20d, volatility_60d, garch_vol)",
        difficulty="easy",
        category="singapore",
        tables_used=["risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="Show the top Singapore bank stocks by market performance",
        sql_query="""
SELECT s.symbol, s.name, r.return_20d, r.sharpe_ratio, t.rsi_14
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
JOIN technical_indicators t ON s.symbol = t.symbol AND r.date = t.date
WHERE s.sector = 'Financials' 
  AND s.country = 'SG'
  AND r.date = (SELECT MAX(date) FROM risk_metrics)
ORDER BY r.return_20d DESC;
""",
        context="Tables: securities(symbol, name, sector, country), risk_metrics(symbol, date, return_20d, sharpe_ratio), technical_indicators(symbol, date, rsi_14)",
        difficulty="hard",
        category="singapore",
        tables_used=["securities", "risk_metrics", "technical_indicators"],
    ),
    
    TrainingExample(
        nl_query="How has STI performed year to date?",
        sql_query="""
SELECT symbol, 
       return_ytd,
       return_1d,
       return_20d,
       volatility_20d,
       sharpe_ratio
FROM risk_metrics
WHERE symbol = 'STI'
ORDER BY date DESC
LIMIT 1;
""",
        context="Tables: risk_metrics(symbol, date, return_ytd, return_1d, return_20d, volatility_20d, sharpe_ratio)",
        difficulty="easy",
        category="singapore",
        tables_used=["risk_metrics"],
    ),
    
    # ==========================================
    # TECHNICAL ANALYSIS QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="Find stocks with RSI below 30 (oversold)",
        sql_query="""
SELECT s.symbol, s.name, t.rsi_14, t.stoch_k, i.close as price
FROM securities s
JOIN technical_indicators t ON s.symbol = t.symbol
JOIN ohlcv_daily i ON s.symbol = i.symbol AND t.date = i.date
WHERE t.date = (SELECT MAX(date) FROM technical_indicators)
  AND t.rsi_14 < 30
  AND s.is_active = TRUE
ORDER BY t.rsi_14 ASC;
""",
        context="Tables: securities(symbol, name, is_active), technical_indicators(symbol, date, rsi_14, stoch_k), ohlcv_daily(symbol, date, close)",
        difficulty="medium",
        category="technical",
        tables_used=["securities", "technical_indicators", "ohlcv_daily"],
    ),
    
    TrainingExample(
        nl_query="Which stocks have a bullish MACD crossover today?",
        sql_query="""
SELECT s.symbol, s.name, 
       t.macd, t.macd_signal, t.macd_histogram,
       prev.macd_histogram as prev_histogram
FROM technical_indicators t
JOIN technical_indicators prev ON t.symbol = prev.symbol 
     AND prev.date = t.date - INTERVAL 1 DAY
JOIN securities s ON t.symbol = s.symbol
WHERE t.date = (SELECT MAX(date) FROM technical_indicators)
  AND t.macd_histogram > 0 
  AND prev.macd_histogram < 0
ORDER BY t.macd_histogram DESC;
""",
        context="Tables: technical_indicators(symbol, date, macd, macd_signal, macd_histogram), securities(symbol, name)",
        difficulty="hard",
        category="technical",
        tables_used=["technical_indicators", "securities"],
    ),
    
    TrainingExample(
        nl_query="Show stocks trading above their 200-day moving average",
        sql_query="""
SELECT s.symbol, s.name, 
       i.close as price, 
       t.sma_200,
       ROUND((i.close - t.sma_200) / t.sma_200 * 100, 2) as pct_above_sma
FROM ohlcv_daily i
JOIN technical_indicators t ON i.symbol = t.symbol AND i.date = t.date
JOIN securities s ON i.symbol = s.symbol
WHERE i.date = (SELECT MAX(date) FROM ohlcv_daily)
  AND i.close > t.sma_200
  AND t.sma_200 IS NOT NULL
ORDER BY pct_above_sma DESC
LIMIT 20;
""",
        context="Tables: ohlcv_daily(symbol, date, close), technical_indicators(symbol, date, sma_200), securities(symbol, name)",
        difficulty="medium",
        category="technical",
        tables_used=["ohlcv_daily", "technical_indicators", "securities"],
    ),
    
    TrainingExample(
        nl_query="Find stocks with Bollinger Band squeeze (low bandwidth)",
        sql_query="""
SELECT s.symbol, s.name, 
       t.bb_bandwidth,
       t.bb_upper, t.bb_lower,
       i.close as price
FROM technical_indicators t
JOIN ohlcv_daily i ON t.symbol = i.symbol AND t.date = i.date
JOIN securities s ON t.symbol = s.symbol
WHERE t.date = (SELECT MAX(date) FROM technical_indicators)
  AND t.bb_bandwidth < (
      SELECT percentile_cont(0.1) WITHIN GROUP (ORDER BY bb_bandwidth)
      FROM technical_indicators
      WHERE date >= CURRENT_DATE - INTERVAL '60 days'
  )
ORDER BY t.bb_bandwidth ASC
LIMIT 10;
""",
        context="Tables: technical_indicators(symbol, date, bb_bandwidth, bb_upper, bb_lower), ohlcv_daily(symbol, date, close), securities(symbol, name)",
        difficulty="hard",
        category="technical",
        tables_used=["technical_indicators", "ohlcv_daily", "securities"],
    ),
    
    # ==========================================
    # MOMENTUM QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="What are the top momentum stocks this month?",
        sql_query="""
SELECT s.symbol, s.name, s.sector,
       r.return_20d, r.return_5d, r.return_1d,
       t.rsi_14
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
JOIN technical_indicators t ON s.symbol = t.symbol AND r.date = t.date
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND s.asset_type = 'stock'
  AND r.return_20d IS NOT NULL
ORDER BY r.return_20d DESC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, sector, asset_type), risk_metrics(symbol, date, return_20d, return_5d, return_1d), technical_indicators(symbol, date, rsi_14)",
        difficulty="medium",
        category="momentum",
        tables_used=["securities", "risk_metrics", "technical_indicators"],
    ),
    
    TrainingExample(
        nl_query="Show me stocks with strong upward trend",
        sql_query="""
SELECT s.symbol, s.name,
       i.close as price,
       t.sma_20, t.sma_50, t.sma_200,
       t.adx_14 as trend_strength,
       r.return_20d
FROM ohlcv_daily i
JOIN technical_indicators t ON i.symbol = t.symbol AND i.date = t.date
JOIN risk_metrics r ON i.symbol = r.symbol AND i.date = r.date
JOIN securities s ON i.symbol = s.symbol
WHERE i.date = (SELECT MAX(date) FROM ohlcv_daily)
  AND i.close > t.sma_20
  AND t.sma_20 > t.sma_50
  AND t.sma_50 > t.sma_200
  AND t.adx_14 > 25
ORDER BY t.adx_14 DESC
LIMIT 10;
""",
        context="Tables: ohlcv_daily(symbol, date, close), technical_indicators(symbol, date, sma_20, sma_50, sma_200, adx_14), risk_metrics(symbol, date, return_20d), securities(symbol, name)",
        difficulty="hard",
        category="momentum",
        tables_used=["ohlcv_daily", "technical_indicators", "risk_metrics", "securities"],
    ),
    
    # ==========================================
    # VOLATILITY QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="Which stocks have the highest volatility?",
        sql_query="""
SELECT s.symbol, s.name, s.sector,
       r.volatility_20d,
       r.volatility_60d,
       r.var_95,
       r.max_drawdown
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND s.asset_type = 'stock'
  AND r.volatility_20d IS NOT NULL
ORDER BY r.volatility_20d DESC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, sector, asset_type), risk_metrics(symbol, date, volatility_20d, volatility_60d, var_95, max_drawdown)",
        difficulty="easy",
        category="volatility",
        tables_used=["securities", "risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="Show stocks in a high volatility regime",
        sql_query="""
WITH vol_stats AS (
    SELECT 
        percentile_cont(0.8) WITHIN GROUP (ORDER BY volatility_20d) as vol_80pct
    FROM risk_metrics
    WHERE date >= CURRENT_DATE - INTERVAL '252 days'
)
SELECT s.symbol, s.name,
       r.volatility_20d,
       r.garch_vol,
       r.var_95,
       CASE 
           WHEN r.volatility_20d > v.vol_80pct THEN 'high'
           ELSE 'normal'
       END as vol_regime
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
CROSS JOIN vol_stats v
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND r.volatility_20d > v.vol_80pct
ORDER BY r.volatility_20d DESC;
""",
        context="Tables: securities(symbol, name), risk_metrics(symbol, date, volatility_20d, garch_vol, var_95)",
        difficulty="hard",
        category="volatility",
        tables_used=["securities", "risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="What is the VIX level and how does it compare historically?",
        sql_query="""
WITH vix_stats AS (
    SELECT 
        AVG(close) as avg_vix,
        percentile_cont(0.25) WITHIN GROUP (ORDER BY close) as p25,
        percentile_cont(0.75) WITHIN GROUP (ORDER BY close) as p75
    FROM index_data
    WHERE symbol = 'VIX' AND date >= CURRENT_DATE - INTERVAL '252 days'
)
SELECT 
    i.date,
    i.close as vix_level,
    v.avg_vix,
    v.p25, v.p75,
    CASE 
        WHEN i.close > v.p75 THEN 'elevated'
        WHEN i.close < v.p25 THEN 'low'
        ELSE 'normal'
    END as regime
FROM index_data i
CROSS JOIN vix_stats v
WHERE i.symbol = 'VIX'
ORDER BY i.date DESC
LIMIT 1;
""",
        context="Tables: index_data(symbol, date, close)",
        difficulty="hard",
        category="volatility",
        tables_used=["index_data"],
    ),
    
    # ==========================================
    # MEAN REVERSION QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="Find mean reverting stocks with extreme z-scores",
        sql_query="""
SELECT s.symbol, s.name,
       r.zscore_20,
       r.hurst_exponent,
       r.half_life,
       i.close as price
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
JOIN ohlcv_daily i ON s.symbol = i.symbol AND r.date = i.date
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND r.hurst_exponent < 0.4
  AND ABS(r.zscore_20) > 2
ORDER BY ABS(r.zscore_20) DESC
LIMIT 10;
""",
        context="Tables: securities(symbol, name), risk_metrics(symbol, date, zscore_20, hurst_exponent, half_life), ohlcv_daily(symbol, date, close)",
        difficulty="hard",
        category="mean_reversion",
        tables_used=["securities", "risk_metrics", "ohlcv_daily"],
    ),
    
    TrainingExample(
        nl_query="Which stocks show strong mean reversion characteristics?",
        sql_query="""
SELECT s.symbol, s.name, s.sector,
       r.hurst_exponent,
       r.half_life,
       r.zscore_20,
       CASE 
           WHEN r.hurst_exponent < 0.4 THEN 'mean_reverting'
           WHEN r.hurst_exponent > 0.6 THEN 'trending'
           ELSE 'random_walk'
       END as behavior
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND r.hurst_exponent IS NOT NULL
  AND r.hurst_exponent < 0.4
  AND r.half_life < 30
ORDER BY r.hurst_exponent ASC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, sector), risk_metrics(symbol, date, hurst_exponent, half_life, zscore_20)",
        difficulty="medium",
        category="mean_reversion",
        tables_used=["securities", "risk_metrics"],
    ),
    
    # ==========================================
    # RISK METRICS QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="What is the Value at Risk for the top tech stocks?",
        sql_query="""
SELECT s.symbol, s.name,
       r.var_95 as var_95_pct,
       r.var_99 as var_99_pct,
       r.cvar_95 as cvar_95_pct,
       r.volatility_20d,
       r.max_drawdown
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND s.sector = 'Technology'
  AND r.var_95 IS NOT NULL
ORDER BY r.var_95 DESC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, sector), risk_metrics(symbol, date, var_95, var_99, cvar_95, volatility_20d, max_drawdown)",
        difficulty="medium",
        category="risk",
        tables_used=["securities", "risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="Show me the best risk-adjusted returns (Sharpe ratio)",
        sql_query="""
SELECT s.symbol, s.name, s.sector,
       r.sharpe_ratio,
       r.sortino_ratio,
       r.calmar_ratio,
       r.return_20d,
       r.volatility_20d
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND s.asset_type = 'stock'
  AND r.sharpe_ratio IS NOT NULL
ORDER BY r.sharpe_ratio DESC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, sector, asset_type), risk_metrics(symbol, date, sharpe_ratio, sortino_ratio, calmar_ratio, return_20d, volatility_20d)",
        difficulty="easy",
        category="risk",
        tables_used=["securities", "risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="Which stocks have the smallest drawdown?",
        sql_query="""
SELECT s.symbol, s.name,
       r.max_drawdown,
       r.current_drawdown,
       r.return_ytd,
       r.volatility_20d
FROM securities s
JOIN risk_metrics r ON s.symbol = r.symbol
WHERE r.date = (SELECT MAX(date) FROM risk_metrics)
  AND s.asset_type = 'stock'
  AND r.max_drawdown IS NOT NULL
ORDER BY r.max_drawdown ASC
LIMIT 10;
""",
        context="Tables: securities(symbol, name, asset_type), risk_metrics(symbol, date, max_drawdown, current_drawdown, return_ytd, volatility_20d)",
        difficulty="easy",
        category="risk",
        tables_used=["securities", "risk_metrics"],
    ),
    
    # ==========================================
    # INDEX COMPARISON QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="Compare performance of major global indices",
        sql_query="""
SELECT 
    i.symbol,
    s.name,
    i.close as price,
    r.return_1d,
    r.return_20d,
    r.return_ytd,
    r.volatility_20d
FROM index_data i
JOIN securities s ON i.symbol = s.symbol
JOIN risk_metrics r ON i.symbol = r.symbol AND i.date = r.date
WHERE i.symbol IN ('STI', 'SPX', 'NDX', 'DJI', 'HSI', 'NKY')
  AND i.date = (SELECT MAX(date) FROM index_data WHERE symbol = 'SPX')
ORDER BY r.return_ytd DESC;
""",
        context="Tables: index_data(symbol, date, close), securities(symbol, name), risk_metrics(symbol, date, return_1d, return_20d, return_ytd, volatility_20d)",
        difficulty="medium",
        category="indices",
        tables_used=["index_data", "securities", "risk_metrics"],
    ),
    
    TrainingExample(
        nl_query="How does STI correlate with S&P 500?",
        sql_query="""
WITH returns AS (
    SELECT 
        date,
        symbol,
        (close - LAG(close) OVER (PARTITION BY symbol ORDER BY date)) / 
         LAG(close) OVER (PARTITION BY symbol ORDER BY date) as daily_return
    FROM index_data
    WHERE symbol IN ('STI', 'SPX')
      AND date >= CURRENT_DATE - INTERVAL '252 days'
)
SELECT 
    CORR(sti.daily_return, spx.daily_return) as correlation
FROM returns sti
JOIN returns spx ON sti.date = spx.date
WHERE sti.symbol = 'STI' AND spx.symbol = 'SPX';
""",
        context="Tables: index_data(symbol, date, close)",
        difficulty="hard",
        category="indices",
        tables_used=["index_data"],
    ),
    
    # ==========================================
    # VOLUME ANALYSIS
    # ==========================================
    
    TrainingExample(
        nl_query="Which stocks have unusually high volume today?",
        sql_query="""
WITH avg_volumes AS (
    SELECT symbol, AVG(volume) as avg_vol
    FROM ohlcv_daily
    WHERE date >= CURRENT_DATE - INTERVAL '20 days'
    GROUP BY symbol
)
SELECT s.symbol, s.name,
       i.volume as today_volume,
       a.avg_vol as avg_20d_volume,
       ROUND(i.volume::FLOAT / a.avg_vol, 2) as volume_ratio
FROM ohlcv_daily i
JOIN avg_volumes a ON i.symbol = a.symbol
JOIN securities s ON i.symbol = s.symbol
WHERE i.date = (SELECT MAX(date) FROM ohlcv_daily)
  AND i.volume > 2 * a.avg_vol
ORDER BY volume_ratio DESC
LIMIT 10;
""",
        context="Tables: ohlcv_daily(symbol, date, volume), securities(symbol, name)",
        difficulty="medium",
        category="volume",
        tables_used=["ohlcv_daily", "securities"],
    ),
    
    # ==========================================
    # SIMPLE QUERIES
    # ==========================================
    
    TrainingExample(
        nl_query="List all available indices",
        sql_query="""
SELECT symbol, name, exchange, currency
FROM securities
WHERE asset_type = 'index'
ORDER BY symbol;
""",
        context="Tables: securities(symbol, name, asset_type, exchange, currency)",
        difficulty="easy",
        category="reference",
        tables_used=["securities"],
    ),
    
    TrainingExample(
        nl_query="Show the last 10 days of STI prices",
        sql_query="""
SELECT date, open, high, low, close, volume
FROM index_data
WHERE symbol = 'STI'
ORDER BY date DESC
LIMIT 10;
""",
        context="Tables: index_data(symbol, date, open, high, low, close, volume)",
        difficulty="easy",
        category="historical",
        tables_used=["index_data"],
    ),
]


def get_training_examples(
    category: str = None,
    difficulty: str = None,
    limit: int = None
) -> List[TrainingExample]:
    """
    Get filtered training examples.
    
    Args:
        category: Filter by category
        difficulty: Filter by difficulty
        limit: Maximum number of examples
    
    Returns:
        List of TrainingExample
    """
    examples = TRAINING_EXAMPLES
    
    if category:
        examples = [e for e in examples if e.category == category]
    
    if difficulty:
        examples = [e for e in examples if e.difficulty == difficulty]
    
    if limit:
        examples = examples[:limit]
    
    return examples


def export_for_finetuning(
    output_format: str = "jsonl"
) -> str:
    """
    Export training examples for fine-tuning.
    
    Args:
        output_format: Output format (jsonl, json)
    
    Returns:
        Formatted string of examples
    """
    import json
    
    examples = [e.to_dict() for e in TRAINING_EXAMPLES]
    
    if output_format == "jsonl":
        return "\n".join(json.dumps(e) for e in examples)
    else:
        return json.dumps(examples, indent=2)


# Categories summary
CATEGORIES = {
    "singapore": "Singapore market (STI) specific queries",
    "technical": "Technical analysis indicators",
    "momentum": "Momentum and trend following",
    "volatility": "Volatility and VIX analysis",
    "mean_reversion": "Mean reversion trading signals",
    "risk": "Risk metrics (VaR, Sharpe, etc.)",
    "indices": "Global index comparisons",
    "volume": "Volume analysis",
    "reference": "Reference data queries",
    "historical": "Historical data queries",
}
