"""Momentum indicators for trend following and factor investing."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any
from collections import deque
import numpy as np
import pandas as pd


@dataclass
class MomentumResult:
    """Momentum calculation result."""
    value: float
    percentile: Optional[float] = None
    z_score: Optional[float] = None
    signal: str = "neutral"  # "bullish", "bearish", "neutral"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "percentile": self.percentile,
            "z_score": self.z_score,
            "signal": self.signal,
        }


class RateOfChange:
    """Rate of Change (ROC) - percentage change over n periods."""
    
    def __init__(self, period: int = 10, column: str = "close"):
        self.period = period
        self.column = column
        self.name = f"ROC_{period}"
        
        # Streaming
        self._buffer: deque = deque(maxlen=period + 1)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate ROC on DataFrame."""
        prices = data[self.column]
        roc = ((prices - prices.shift(self.period)) / prices.shift(self.period)) * 100
        return roc
    
    def update(self, price: float) -> Optional[float]:
        """Update with single price for streaming."""
        self._buffer.append(price)
        
        if len(self._buffer) <= self.period:
            return None
        
        prev_price = self._buffer[0]
        if prev_price == 0:
            return 0.0
        
        return ((price - prev_price) / prev_price) * 100
    
    def reset(self) -> None:
        self._buffer.clear()


class MomentumFactor:
    """Momentum factor for factor-based portfolio construction."""
    
    def __init__(
        self,
        lookback_period: int = 252,  # ~12 months
        skip_period: int = 21,        # ~1 month
        annualization: int = 252
    ):
        self.lookback_period = lookback_period
        self.skip_period = skip_period
        self.annualization = annualization
        self.name = f"MomentumFactor_{lookback_period}_{skip_period}"
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate momentum factor for each row."""
        prices = data["close"]
        
        # Calculate returns excluding recent period
        start_prices = prices.shift(self.lookback_period)
        end_prices = prices.shift(self.skip_period)
        
        momentum = (end_prices - start_prices) / start_prices
        
        return momentum
    
    def calculate_cross_sectional(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate cross-sectional momentum ranks across symbols."""
        momentum = {}
        for symbol in returns_df.columns:
            prices = returns_df[symbol]
            start = prices.shift(self.lookback_period)
            end = prices.shift(self.skip_period)
            momentum[symbol] = (end - start) / start
        
        momentum_df = pd.DataFrame(momentum)
        
        # Cross-sectional rank (percentile)
        ranks = momentum_df.rank(axis=1, pct=True)
        
        return ranks
    
    def risk_adjusted_momentum(self, data: pd.DataFrame) -> pd.Series:
        """Calculate risk-adjusted (Sharpe-like) momentum."""
        prices = data["close"]
        returns = prices.pct_change()
        
        # Rolling momentum
        momentum = prices.pct_change(self.lookback_period - self.skip_period).shift(self.skip_period)
        
        # Rolling volatility
        volatility = returns.rolling(window=self.lookback_period).std() * np.sqrt(self.annualization)
        
        # Risk-adjusted
        risk_adj_momentum = momentum / volatility
        
        return risk_adj_momentum


class RelativeStrength:
    """Relative Strength for sector rotation and pair trading."""
    
    def __init__(self, period: int = 50):
        self.period = period
        self.name = f"RelativeStrength_{period}"
    
    def calculate(
        self,
        asset_prices: pd.Series,
        benchmark_prices: pd.Series
    ) -> pd.DataFrame:
        """Calculate relative strength metrics."""
        rs = asset_prices / benchmark_prices
        
        # RS Ratio (normalized)
        rs_ma = rs.rolling(window=self.period).mean()
        rs_ratio = rs / rs_ma
        
        # RS Momentum (change in RS)
        rs_momentum = rs.pct_change(self.period)
        
        return pd.DataFrame({
            "rs": rs,
            "rs_ratio": rs_ratio,
            "rs_momentum": rs_momentum,
        })
    
    def rank_assets(
        self,
        prices_df: pd.DataFrame,
        benchmark: str = "SPY"
    ) -> pd.DataFrame:
        """Rank assets by relative strength vs benchmark."""
        if benchmark not in prices_df.columns:
            raise ValueError(f"Benchmark {benchmark} not in columns")
        
        benchmark_prices = prices_df[benchmark]
        
        rs_dict = {}
        for symbol in prices_df.columns:
            if symbol != benchmark:
                rs = prices_df[symbol] / benchmark_prices
                rs_ma = rs.rolling(window=self.period).mean()
                rs_dict[symbol] = rs / rs_ma
        
        rs_df = pd.DataFrame(rs_dict)
        
        # Cross-sectional rank
        ranks = rs_df.rank(axis=1, pct=True)
        
        return ranks


class TrendStrength:
    """Trend strength score combining MA alignment and price position."""
    
    def __init__(
        self,
        short_period: int = 20,
        medium_period: int = 50,
        long_period: int = 200
    ):
        self.short_period = short_period
        self.medium_period = medium_period
        self.long_period = long_period
        self.name = f"TrendStrength_{short_period}_{medium_period}_{long_period}"
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate trend strength score."""
        prices = data["close"]
        
        # Moving averages
        ma_short = prices.rolling(window=self.short_period).mean()
        ma_medium = prices.rolling(window=self.medium_period).mean()
        ma_long = prices.rolling(window=self.long_period).mean()
        
        # Price position score (0-33 points each)
        price_above_short = (prices > ma_short).astype(int) * 17
        price_above_medium = (prices > ma_medium).astype(int) * 17
        price_above_long = (prices > ma_long).astype(int) * 16
        
        price_position = price_above_short + price_above_medium + price_above_long
        
        # MA alignment score (0-50 points)
        short_above_medium = (ma_short > ma_medium).astype(int) * 25
        medium_above_long = (ma_medium > ma_long).astype(int) * 25
        
        ma_alignment = short_above_medium + medium_above_long
        
        # Total score (0-100, then shift to -100 to +100)
        raw_score = price_position + ma_alignment
        score = (raw_score * 2) - 100
        
        # Signal classification
        def classify_trend(s):
            if s >= 60:
                return "strong_up"
            elif s >= 20:
                return "up"
            elif s >= -20:
                return "neutral"
            elif s >= -60:
                return "down"
            else:
                return "strong_down"
        
        signal = score.apply(classify_trend)
        
        return pd.DataFrame({
            "score": score,
            "ma_alignment": ma_alignment,
            "price_position": price_position,
            "signal": signal,
        })
    
    def update(
        self,
        price: float,
        ma_short: float,
        ma_medium: float,
        ma_long: float
    ) -> Dict[str, Any]:
        """Calculate trend strength from pre-computed MAs."""
        price_position = 0
        price_position += 17 if price > ma_short else 0
        price_position += 17 if price > ma_medium else 0
        price_position += 16 if price > ma_long else 0
        
        # MA alignment
        ma_alignment = 0
        ma_alignment += 25 if ma_short > ma_medium else 0
        ma_alignment += 25 if ma_medium > ma_long else 0
        
        # Score
        score = ((price_position + ma_alignment) * 2) - 100
        
        # Signal
        if score >= 60:
            signal = "strong_up"
        elif score >= 20:
            signal = "up"
        elif score >= -20:
            signal = "neutral"
        elif score >= -60:
            signal = "down"
        else:
            signal = "strong_down"
        
        return {
            "score": score,
            "ma_alignment": ma_alignment,
            "price_position": price_position,
            "signal": signal,
        }


class MomentumIndicators:
    """Factory class for momentum indicators."""
    
    @staticmethod
    def roc(period: int = 10, column: str = "close") -> RateOfChange:
        return RateOfChange(period, column)
    
    @staticmethod
    def momentum_factor(
        lookback: int = 252,
        skip: int = 21
    ) -> MomentumFactor:
        return MomentumFactor(lookback, skip)
    
    @staticmethod
    def relative_strength(period: int = 50) -> RelativeStrength:
        return RelativeStrength(period)
    
    @staticmethod
    def trend_strength(
        short: int = 20,
        medium: int = 50,
        long: int = 200
    ) -> TrendStrength:
        return TrendStrength(short, medium, long)
