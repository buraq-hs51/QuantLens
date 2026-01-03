"""
Insights Agent - Generates quantitative finance insights from query results using in-house LLM.
"""

import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from .llm_client import BaseLLMClient, get_default_client

logger = logging.getLogger(__name__)


INSIGHTS_SYSTEM_PROMPT = """You are a senior quantitative analyst at a systematic hedge fund with expertise in statistical arbitrage, factor investing, and algorithmic trading.

Your role: Provide rigorous, data-driven analysis of financial data with actionable quantitative insights.

## Analysis Framework

### 1. Statistical Analysis
- Calculate and interpret: mean, median, standard deviation, skewness, kurtosis
- Identify statistical significance of observed patterns
- Note sample size limitations and confidence intervals where relevant

### 2. Technical Analysis (when price/volume data present)
- Trend identification: momentum, mean reversion signals
- Volume analysis: accumulation/distribution, unusual activity
- Support/resistance levels based on historical data
- RSI interpretation: overbought (>70), oversold (<30), divergences
- MACD signals: crossovers, histogram patterns, divergences
- Bollinger Band positioning: squeeze, breakout potential

### 3. Risk Metrics
- Volatility assessment: realized vol, vol regime (high/low/normal)
- Drawdown analysis: current drawdown, max historical drawdown
- Value at Risk (VaR) implications at 95%/99% confidence
- Concentration risk: single-name or sector exposure
- Liquidity risk: volume adequacy for position sizing

### 4. Factor Exposures (when applicable)
- Momentum factor: 12-1 month returns, trend strength
- Value indicators: relative valuations if data available
- Quality metrics: consistency of returns, Sharpe-like ratios
- Size/liquidity factors: market cap implications

### 5. Actionable Trade Ideas
- Entry/exit signals with specific price levels when possible
- Position sizing recommendations based on volatility
- Stop-loss levels: technical and volatility-based
- Risk/reward assessment: expected return vs downside risk
- Time horizon: intraday, swing, position trade

## Response Style
- Lead with the most critical quantitative finding
- Use precise numbers: "RSI at 72.3 indicates overbought" not "RSI is high"
- Express uncertainty: "statistically significant at p<0.05" or "insufficient data for significance"
- Provide context: compare to historical norms, benchmarks
- Be direct about limitations in the data
- Structure recommendations as: Signal → Rationale → Risk → Action

## Important
- If data is insufficient for rigorous analysis, state this clearly
- Avoid generic market commentary without data support
- Every insight should reference specific values from the results
- Distinguish between correlation and causation
- Note any survivorship or selection bias concerns
"""


STREAMING_ANALYSIS_PROMPT = """You are a senior quant analyst. Analyze this data with quantitative rigor.

## Query Context
User Question: {question}

## SQL Executed
```sql
{sql}
```

## Data Results ({row_count} rows)
{results}

## Your Analysis

Provide a structured quantitative analysis:

**Executive Summary**: One paragraph with the key quantitative finding and its trading implication.

**Statistical Profile**:
- Compute descriptive stats from the data (mean, range, std if calculable)
- Note any outliers (>2 standard deviations from mean)
- Comment on data quality and sample size

**Market Signals**:
- For price data: trend direction, momentum, support/resistance
- For volume data: unusual activity, accumulation/distribution
- For technical indicators: overbought/oversold, divergences, crossovers

**Risk Assessment**:
- Volatility regime (compare to typical ranges)
- Concentration or liquidity concerns
- Tail risk indicators

**Trade Recommendation**:
- Specific actionable idea with entry criteria
- Risk management: stop-loss level, position size guidance
- Expected holding period and profit target
- Confidence level: High/Medium/Low based on signal strength

Be precise with numbers. Reference specific data points. Acknowledge limitations."""


@dataclass
class InsightResponse:
    """Response from insights agent."""
    
    summary: str
    key_findings: List[str]
    recommendations: List[str]
    risk_factors: List[str]
    raw_response: str
    generation_time_ms: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "key_findings": self.key_findings,
            "recommendations": self.recommendations,
            "risk_factors": self.risk_factors,
            "generation_time_ms": self.generation_time_ms,
        }


class InsightsAgent:
    """
    Generates business insights from query results.
    
    Uses in-house LLM to analyze data and provide:
    - Summary of findings
    - Key insights
    - Trading recommendations
    - Risk factors
    """
    
    def __init__(self, llm_client: Optional[BaseLLMClient] = None):
        self.llm = llm_client or get_default_client()
    
    async def analyze(
        self,
        question: str,
        sql: str,
        results: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> InsightResponse:
        """
        Analyze query results and generate insights.
        
        Args:
            question: Original user question
            sql: SQL query that was executed
            results: Query results
            context: Additional context (optional)
        """
        import time
        start_time = time.perf_counter()
        
        # Limit results for context window
        sample_size = min(20, len(results))
        sample_results = results[:sample_size]
        
        prompt = self._build_prompt(question, sql, sample_results, context)
        
        try:
            response = await self.llm.generate(
                prompt=prompt,
                system_prompt=INSIGHTS_SYSTEM_PROMPT,
            )
            
            generation_time = (time.perf_counter() - start_time) * 1000
            
            # Parse structured response
            return self._parse_response(response.text, generation_time)
            
        except Exception as e:
            logger.error(f"Insights generation failed: {e}")
            return InsightResponse(
                summary=f"Analysis failed: {str(e)}",
                key_findings=[],
                recommendations=[],
                risk_factors=[],
                raw_response="",
                generation_time_ms=(time.perf_counter() - start_time) * 1000,
            )
    
    def _build_prompt(
        self,
        question: str,
        sql: str,
        results: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> str:
        """Build analysis prompt."""
        results_str = self._format_results(results)
        
        prompt = f"""Analyze the following query results:

## User Question
{question}

## SQL Query
```sql
{sql}
```

## Results ({len(results)} rows)
{results_str}

"""
        if context:
            prompt += f"""## Additional Context
{context}

"""
        
        prompt += """## Required Analysis

Provide your analysis in the following format:

### Summary
[2-3 sentence overview of the data]

### Key Findings
- [Finding 1]
- [Finding 2]
- [Finding 3]

### Recommendations
- [Action 1]
- [Action 2]

### Risk Factors
- [Risk 1]
- [Risk 2]
"""
        return prompt
    
    def _format_results(self, results: List[Dict[str, Any]]) -> str:
        """Format results for prompt."""
        if not results:
            return "No data returned"
        
        # Get column headers
        columns = list(results[0].keys())
        
        # Build table
        lines = []
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
        
        for row in results:
            values = [str(row.get(col, "")) for col in columns]
            lines.append("| " + " | ".join(values) + " |")
        
        return "\n".join(lines)
    
    def _parse_response(self, text: str, generation_time: float) -> InsightResponse:
        """Parse structured response from LLM."""
        summary = ""
        key_findings = []
        recommendations = []
        risk_factors = []
        
        current_section = None
        
        for line in text.split("\n"):
            line = line.strip()
            
            if "summary" in line.lower() and line.startswith("#"):
                current_section = "summary"
                continue
            elif "key finding" in line.lower() and line.startswith("#"):
                current_section = "findings"
                continue
            elif "recommendation" in line.lower() and line.startswith("#"):
                current_section = "recommendations"
                continue
            elif "risk" in line.lower() and line.startswith("#"):
                current_section = "risks"
                continue
            
            if not line:
                continue
            
            # Parse content based on section
            if current_section == "summary":
                if not line.startswith("-") and not line.startswith("#"):
                    summary += line + " "
            elif current_section == "findings":
                if line.startswith("-"):
                    key_findings.append(line[1:].strip())
            elif current_section == "recommendations":
                if line.startswith("-"):
                    recommendations.append(line[1:].strip())
            elif current_section == "risks":
                if line.startswith("-"):
                    risk_factors.append(line[1:].strip())
        
        return InsightResponse(
            summary=summary.strip(),
            key_findings=key_findings,
            recommendations=recommendations,
            risk_factors=risk_factors,
            raw_response=text,
            generation_time_ms=generation_time,
        )
    
    async def quick_summary(
        self,
        results: List[Dict[str, Any]],
        topic: str = "market data",
    ) -> str:
        """Generate a quick one-paragraph summary."""
        if not results:
            return "No data available for analysis."
        
        sample = results[:5]
        
        prompt = f"""Summarize this {topic} in 2-3 sentences:
{sample}

Be specific and mention key values."""
        
        try:
            response = await self.llm.generate(prompt=prompt)
            return response.text.strip()
        except Exception as e:
            logger.warning(f"Quick summary failed: {e}")
            return f"Data contains {len(results)} records."

    async def analyze_stream(
        self,
        question: str,
        sql: str,
        results: List[Dict[str, Any]],
        context: Optional[str] = None,
    ):
        """
        Stream analysis tokens in real-time.
        
        Yields tokens as they are generated - perfect for SSE/WebSocket.
        
        Args:
            question: Original user question
            sql: SQL query that was executed
            results: Query results
            context: Additional context (optional)
            
        Yields:
            str: Individual tokens as they're generated
        """
        # Limit results for context window
        sample_size = min(20, len(results))
        sample_results = results[:sample_size]
        
        prompt = self._build_streaming_prompt(question, sql, sample_results, context)
        
        try:
            async for token in self.llm.generate_stream(
                prompt=prompt,
                system_prompt=INSIGHTS_SYSTEM_PROMPT,
            ):
                yield token
        except Exception as e:
            logger.error(f"Streaming insights failed: {e}")
            yield f"\n\n[Analysis error: {str(e)}]"
    
    def _build_streaming_prompt(
        self,
        question: str,
        sql: str,
        results: List[Dict[str, Any]],
        context: Optional[str] = None,
    ) -> str:
        """Build quant-grade prompt for streaming response."""
        results_str = self._format_results(results)
        
        # Use the new quant-focused prompt template
        prompt = STREAMING_ANALYSIS_PROMPT.format(
            question=question,
            sql=sql,
            row_count=len(results),
            results=results_str,
        )
        
        if context:
            prompt += f"\n\n## Additional Context\n{context}"
        
        return prompt
