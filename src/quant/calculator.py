"""Unified calculator for technical, momentum, volatility, and risk indicators."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any, Union
import numpy as np
import pandas as pd
import logging

from .indicators import (
    TechnicalIndicators,
    RSI, MACD, BollingerBands, MovingAverage, ATR,
    StochasticOscillator, WilliamsR, ADX, OBV, VWAP,
)
from .momentum import (
    MomentumIndicators,
    RateOfChange, MomentumFactor, RelativeStrength, TrendStrength,
)
from .volatility import (
    VolatilityMetrics,
    HistoricalVolatility, RealizedVolatility, GARCHVolatility,
    ImpliedVolatility, VolatilityCone,
)
from .mean_reversion import (
    MeanReversionSignals,
    ZScore, HalfLife, HurstExponent, CointegratedPairs,
)
from .risk import (
    RiskMetrics,
    ValueAtRisk, ConditionalVaR, SharpeRatio, SortinoRatio,
    CalmarRatio, MaxDrawdown, Beta, Alpha, InformationRatio,
)

logger = logging.getLogger(__name__)


@dataclass
class IndicatorConfig:
    """Configuration for indicator calculation."""
    # Technical
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    sma_periods: List[int] = field(default_factory=lambda: [20, 50, 200])
    ema_periods: List[int] = field(default_factory=lambda: [12, 26])
    atr_period: int = 14
    stoch_k: int = 14
    stoch_d: int = 3
    
    # Momentum
    roc_period: int = 10
    momentum_lookback: int = 252
    momentum_skip: int = 21
    
    # Volatility
    vol_period: int = 20
    vol_method: str = "close"  # close, parkinson, garman_klass
    garch_alpha: float = 0.1
    garch_beta: float = 0.85
    
    # Mean Reversion
    zscore_period: int = 20
    hurst_method: str = "rs"
    
    # Risk
    var_confidence: float = 0.95
    risk_free_rate: float = 0.0
    annualization: int = 252


@dataclass
class IndicatorResult:
    """Result from indicator calculation."""
    timestamp: datetime
    symbol: str
    indicators: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            **self.indicators,
        }
    
    def to_json(self) -> str:
        import json
        return json.dumps(self.to_dict())


class IndicatorCalculator:
    """Unified indicator calculator for batch and streaming analysis."""
    
    def __init__(self, config: Optional[IndicatorConfig] = None):
        self.config = config or IndicatorConfig()
        
        # Initialize streaming indicators
        self._init_streaming_indicators()
    
    def _init_streaming_indicators(self) -> None:
        """Initialize indicators for streaming mode."""
        cfg = self.config
        
        # Technical
        self._rsi = RSI(cfg.rsi_period)
        self._macd = MACD(cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
        self._bb = BollingerBands(cfg.bb_period, cfg.bb_std)
        self._atr = ATR(cfg.atr_period)
        self._stoch = StochasticOscillator(cfg.stoch_k, cfg.stoch_d)
        
        # Moving averages
        self._smas = {p: MovingAverage(p, "sma") for p in cfg.sma_periods}
        self._emas = {p: MovingAverage(p, "ema") for p in cfg.ema_periods}
        
        # Momentum
        self._roc = RateOfChange(cfg.roc_period)
        
        # Volatility
        self._hv = HistoricalVolatility(cfg.vol_period, cfg.vol_method)
        self._garch = GARCHVolatility(
            alpha=cfg.garch_alpha,
            beta=cfg.garch_beta
        )
        
        # Mean Reversion
        self._zscore = ZScore(cfg.zscore_period)
        
        # State for streaming
        self._prev_price: Optional[float] = None
        self._prev_high: Optional[float] = None
        self._prev_low: Optional[float] = None
    
    def reset(self) -> None:
        """Reset all streaming indicators."""
        self._rsi.reset()
        self._macd.reset()
        self._bb.reset()
        self._atr.reset()
        self._stoch.reset()
        
        for sma in self._smas.values():
            sma.reset()
        for ema in self._emas.values():
            ema.reset()
        
        self._roc.reset()
        self._hv.reset()
        self._garch.reset()
        self._zscore.reset()
        
        self._prev_price = None
        self._prev_high = None
        self._prev_low = None
    
    def update(
        self,
        price: float,
        high: Optional[float] = None,
        low: Optional[float] = None,
        volume: Optional[float] = None
    ) -> Dict[str, Any]:
        """Update streaming indicators with new price data."""
        high = high or price
        low = low or price
        
        result = {}
        
        # Technical indicators
        rsi = self._rsi.update(price)
        if rsi is not None:
            result["rsi"] = round(rsi, 2)
        
        macd = self._macd.update(price)
        if macd is not None:
            result["macd"] = round(macd.macd_line, 4)
            result["macd_signal"] = round(macd.signal_line, 4)
            result["macd_histogram"] = round(macd.histogram, 4)
        
        bb = self._bb.update(price)
        if bb is not None:
            result["bb_upper"] = round(bb.upper, 2)
            result["bb_middle"] = round(bb.middle, 2)
            result["bb_lower"] = round(bb.lower, 2)
            result["bb_percent_b"] = round(bb.percent_b, 4)
        
        atr = self._atr.update(high, low, price)
        if atr is not None:
            result["atr"] = round(atr, 4)
        
        stoch = self._stoch.update(high, low, price)
        if stoch is not None:
            result["stoch_k"] = round(stoch.k, 2)
            result["stoch_d"] = round(stoch.d, 2)
        
        # Moving averages
        for period, sma in self._smas.items():
            val = sma.update(price)
            if val is not None:
                result[f"sma_{period}"] = round(val, 2)
        
        for period, ema in self._emas.items():
            val = ema.update(price)
            if val is not None:
                result[f"ema_{period}"] = round(val, 2)
        
        # Momentum
        roc = self._roc.update(price)
        if roc is not None:
            result["roc"] = round(roc, 2)
        
        # Mean Reversion
        zscore = self._zscore.update(price)
        if zscore is not None:
            result["zscore"] = round(zscore, 4)
        
        # Volatility (needs return)
        if self._prev_price is not None:
            ret = (price - self._prev_price) / self._prev_price
            
            hv = self._hv.update(ret)
            if hv is not None:
                result["volatility"] = round(hv * 100, 2)  # Percentage
            
            garch_vol = self._garch.update(ret)
            result["garch_vol"] = round(garch_vol * 100, 2)
        
        self._prev_price = price
        self._prev_high = high
        self._prev_low = low
        
        return result
    
    def calculate_all(
        self,
        data: pd.DataFrame,
        symbol: str = "",
        include_risk: bool = True,
        benchmark_data: Optional[pd.DataFrame] = None
    ) -> IndicatorResult:
        """Calculate all indicators on historical OHLCV data."""
        indicators = {}
        cfg = self.config
        
        # Validate required columns
        required = ["close"]
        for col in required:
            if col not in data.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Technical Indicators
        indicators.update(self._calculate_technical(data))
        
        # Momentum Indicators
        indicators.update(self._calculate_momentum(data))
        
        # Volatility Indicators
        indicators.update(self._calculate_volatility(data))
        
        # Mean Reversion
        indicators.update(self._calculate_mean_reversion(data))
        
        # Risk Metrics
        if include_risk:
            returns = data["close"].pct_change().dropna()
            benchmark_returns = None
            if benchmark_data is not None:
                benchmark_returns = benchmark_data["close"].pct_change().dropna()
            
            indicators.update(
                self._calculate_risk_metrics(returns, benchmark_returns)
            )
        
        return IndicatorResult(
            timestamp=datetime.now(),
            symbol=symbol,
            indicators=indicators,
        )
    
    def _calculate_technical(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate technical indicators."""
        cfg = self.config
        result = {}
        
        # RSI
        rsi = TechnicalIndicators.rsi(cfg.rsi_period)
        rsi_series = rsi.calculate(data)
        result["rsi"] = round(rsi_series.iloc[-1], 2)
        result["rsi_oversold"] = rsi_series.iloc[-1] < 30
        result["rsi_overbought"] = rsi_series.iloc[-1] > 70
        
        # MACD
        macd = TechnicalIndicators.macd(cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
        macd_df = macd.calculate(data)
        result["macd"] = round(macd_df["macd"].iloc[-1], 4)
        result["macd_signal"] = round(macd_df["signal"].iloc[-1], 4)
        result["macd_histogram"] = round(macd_df["histogram"].iloc[-1], 4)
        result["macd_bullish"] = macd_df["histogram"].iloc[-1] > 0
        
        # Bollinger Bands
        bb = TechnicalIndicators.bollinger_bands(cfg.bb_period, cfg.bb_std)
        bb_df = bb.calculate(data)
        result["bb_upper"] = round(bb_df["upper"].iloc[-1], 2)
        result["bb_middle"] = round(bb_df["middle"].iloc[-1], 2)
        result["bb_lower"] = round(bb_df["lower"].iloc[-1], 2)
        result["bb_bandwidth"] = round(bb_df["bandwidth"].iloc[-1] * 100, 2)
        result["bb_percent_b"] = round(bb_df["percent_b"].iloc[-1], 4)
        
        # Moving Averages
        for period in cfg.sma_periods:
            sma = TechnicalIndicators.sma(period)
            sma_series = sma.calculate(data)
            if not sma_series.isna().iloc[-1]:
                result[f"sma_{period}"] = round(sma_series.iloc[-1], 2)
        
        for period in cfg.ema_periods:
            ema = TechnicalIndicators.ema(period)
            ema_series = ema.calculate(data)
            if not ema_series.isna().iloc[-1]:
                result[f"ema_{period}"] = round(ema_series.iloc[-1], 2)
        
        # ATR
        if all(col in data.columns for col in ["high", "low"]):
            atr = TechnicalIndicators.atr(cfg.atr_period)
            atr_series = atr.calculate(data)
            if not atr_series.isna().iloc[-1]:
                result["atr"] = round(atr_series.iloc[-1], 4)
                result["atr_percent"] = round(
                    (atr_series.iloc[-1] / data["close"].iloc[-1]) * 100, 2
                )
        
        # Stochastic
        if all(col in data.columns for col in ["high", "low"]):
            stoch = TechnicalIndicators.stochastic(cfg.stoch_k, 3, cfg.stoch_d)
            stoch_df = stoch.calculate(data)
            if not stoch_df["k"].isna().iloc[-1]:
                result["stoch_k"] = round(stoch_df["k"].iloc[-1], 2)
                result["stoch_d"] = round(stoch_df["d"].iloc[-1], 2)
                result["stoch_oversold"] = stoch_df["k"].iloc[-1] < 20
                result["stoch_overbought"] = stoch_df["k"].iloc[-1] > 80
        
        # Williams %R
        if all(col in data.columns for col in ["high", "low"]):
            willr = TechnicalIndicators.williams_r(14)
            willr_series = willr.calculate(data)
            if not willr_series.isna().iloc[-1]:
                result["williams_r"] = round(willr_series.iloc[-1], 2)
        
        # ADX
        if all(col in data.columns for col in ["high", "low"]):
            try:
                adx = TechnicalIndicators.adx(14)
                adx_df = adx.calculate(data)
                if not adx_df["adx"].isna().iloc[-1]:
                    result["adx"] = round(adx_df["adx"].iloc[-1], 2)
                    result["plus_di"] = round(adx_df["plus_di"].iloc[-1], 2)
                    result["minus_di"] = round(adx_df["minus_di"].iloc[-1], 2)
                    result["trend_strong"] = adx_df["adx"].iloc[-1] > 25
            except:
                pass
        
        # Volume indicators
        if "volume" in data.columns:
            # OBV
            obv = TechnicalIndicators.obv()
            obv_series = obv.calculate(data)
            result["obv"] = round(obv_series.iloc[-1], 0)
            
            # VWAP
            if all(col in data.columns for col in ["high", "low"]):
                vwap = TechnicalIndicators.vwap()
                vwap_series = vwap.calculate(data)
                if not vwap_series.isna().iloc[-1]:
                    result["vwap"] = round(vwap_series.iloc[-1], 2)
        
        return result
    
    def _calculate_momentum(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate momentum indicators."""
        cfg = self.config
        result = {}
        
        # Rate of Change
        roc = MomentumIndicators.roc(cfg.roc_period)
        roc_series = roc.calculate(data)
        if not roc_series.isna().iloc[-1]:
            result["roc"] = round(roc_series.iloc[-1], 2)
        
        # Trend Strength
        if all(col in data.columns for col in ["close"]) and len(data) >= 200:
            try:
                ts = MomentumIndicators.trend_strength(20, 50, 200)
                ts_df = ts.calculate(data)
                result["trend_score"] = round(ts_df["score"].iloc[-1], 0)
                result["trend_signal"] = ts_df["signal"].iloc[-1]
            except:
                pass
        
        # Price momentum (returns)
        returns = data["close"].pct_change()
        result["return_1d"] = round(returns.iloc[-1] * 100, 2) if len(returns) > 0 else 0
        result["return_5d"] = round(returns.iloc[-5:].sum() * 100, 2) if len(returns) >= 5 else 0
        result["return_20d"] = round(returns.iloc[-20:].sum() * 100, 2) if len(returns) >= 20 else 0
        
        return result
    
    def _calculate_volatility(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate volatility indicators."""
        cfg = self.config
        result = {}
        
        # Historical Volatility
        hv = VolatilityMetrics.historical(cfg.vol_period, cfg.vol_method)
        hv_series = hv.calculate(data)
        if not hv_series.isna().iloc[-1]:
            result["volatility"] = round(hv_series.iloc[-1] * 100, 2)
        
        # Multiple volatility methods
        if all(col in data.columns for col in ["open", "high", "low"]):
            methods = ["close", "parkinson", "garman_klass"]
            for method in methods:
                hv = VolatilityMetrics.historical(cfg.vol_period, method)
                hv_series = hv.calculate(data)
                if not hv_series.isna().iloc[-1]:
                    result[f"vol_{method}"] = round(hv_series.iloc[-1] * 100, 2)
        
        # GARCH forecast
        returns = data["close"].pct_change().dropna()
        if len(returns) >= 50:
            try:
                garch = VolatilityMetrics.garch(
                    alpha=cfg.garch_alpha,
                    beta=cfg.garch_beta
                )
                garch.fit(returns)
                
                # Initialize with recent returns
                for ret in returns.iloc[-20:]:
                    garch.update(ret)
                
                result["garch_vol"] = round(garch.forecast(1), 2)
                result["garch_vol_5d"] = round(garch.forecast(5), 2)
                result["garch_persistence"] = round(garch.persistence, 4)
                result["garch_half_life"] = round(garch.half_life, 1)
            except:
                pass
        
        # Volatility cone percentile
        if len(data) >= 252:
            try:
                cone = VolatilityMetrics.cone()
                percentile = cone.current_percentile(data, cfg.vol_period)
                result["vol_percentile"] = round(percentile, 1)
                
                if percentile < 25:
                    result["vol_regime"] = "low"
                elif percentile < 75:
                    result["vol_regime"] = "normal"
                else:
                    result["vol_regime"] = "high"
            except:
                pass
        
        return result
    
    def _calculate_mean_reversion(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Calculate mean reversion indicators."""
        cfg = self.config
        result = {}
        
        # Z-Score
        zscore = MeanReversionSignals.z_score(cfg.zscore_period)
        zscore_series = zscore.calculate(data)
        if not zscore_series.isna().iloc[-1]:
            z = zscore_series.iloc[-1]
            result["zscore"] = round(z, 4)
            result["zscore_signal"] = (
                "overbought" if z > 2 else
                "oversold" if z < -2 else
                "neutral"
            )
        
        # Half-Life
        if len(data) >= 60:
            try:
                half_life = MeanReversionSignals.half_life()
                hl = half_life.calculate(data["close"])
                if hl < float('inf'):
                    result["half_life"] = round(hl, 1)
                    result["mean_reverting"] = hl < 60
            except:
                pass
        
        # Hurst Exponent
        if len(data) >= 100:
            try:
                hurst = MeanReversionSignals.hurst_exponent(cfg.hurst_method)
                h = hurst.calculate(data["close"])
                result["hurst"] = round(h, 4)
                result["hurst_interpretation"] = hurst.interpret(h)
            except:
                pass
        
        return result
    
    def _calculate_risk_metrics(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """Calculate risk metrics."""
        cfg = self.config
        result = {}
        
        if len(returns) < 20:
            return result
        
        # VaR
        var = RiskMetrics.var(cfg.var_confidence, 1, "historical")
        result["var_95"] = round(var.calculate(returns) * 100, 2)
        
        var.confidence_level = 0.99
        result["var_99"] = round(var.calculate(returns) * 100, 2)
        
        # CVaR
        cvar = RiskMetrics.cvar(cfg.var_confidence)
        result["cvar_95"] = round(cvar.calculate(returns) * 100, 2)
        
        # Sharpe Ratio
        sharpe = RiskMetrics.sharpe(cfg.risk_free_rate)
        result["sharpe"] = round(sharpe.calculate(returns), 2)
        
        # Sortino Ratio
        sortino = RiskMetrics.sortino(cfg.risk_free_rate)
        result["sortino"] = round(sortino.calculate(returns), 2)
        
        # Max Drawdown
        max_dd = RiskMetrics.max_drawdown()
        result["max_drawdown"] = round(max_dd.calculate(returns=returns) * 100, 2)
        
        # Calmar Ratio
        calmar = RiskMetrics.calmar()
        result["calmar"] = round(calmar.calculate(returns), 2)
        
        # Beta and Alpha
        if benchmark_returns is not None:
            beta = RiskMetrics.beta()
            result["beta"] = round(beta.calculate(returns, benchmark_returns), 4)
            
            alpha = RiskMetrics.alpha(cfg.risk_free_rate)
            result["alpha"] = round(alpha.calculate(returns, benchmark_returns) * 100, 2)
            
            ir = RiskMetrics.information_ratio()
            result["information_ratio"] = round(ir.calculate(returns, benchmark_returns), 2)
        
        return result
    
    # Convenience methods for individual indicators
    def calculate_rsi(
        self,
        data: pd.DataFrame,
        period: Optional[int] = None
    ) -> pd.Series:
        """Calculate RSI."""
        period = period or self.config.rsi_period
        return TechnicalIndicators.rsi(period).calculate(data)
    
    def calculate_macd(
        self,
        data: pd.DataFrame,
        fast: Optional[int] = None,
        slow: Optional[int] = None,
        signal: Optional[int] = None
    ) -> pd.DataFrame:
        """Calculate MACD."""
        cfg = self.config
        fast = fast or cfg.macd_fast
        slow = slow or cfg.macd_slow
        signal = signal or cfg.macd_signal
        return TechnicalIndicators.macd(fast, slow, signal).calculate(data)
    
    def calculate_bollinger_bands(
        self,
        data: pd.DataFrame,
        period: Optional[int] = None,
        std: Optional[float] = None
    ) -> pd.DataFrame:
        """Calculate Bollinger Bands."""
        period = period or self.config.bb_period
        std = std or self.config.bb_std
        return TechnicalIndicators.bollinger_bands(period, std).calculate(data)
    
    def calculate_volatility(
        self,
        data: pd.DataFrame,
        period: Optional[int] = None,
        method: Optional[str] = None
    ) -> pd.Series:
        """Calculate historical volatility."""
        period = period or self.config.vol_period
        method = method or self.config.vol_method
        return VolatilityMetrics.historical(period, method).calculate(data)
    
    def calculate_var(
        self,
        returns: pd.Series,
        confidence: Optional[float] = None,
        method: str = "historical"
    ) -> float:
        """Calculate Value at Risk."""
        confidence = confidence or self.config.var_confidence
        return RiskMetrics.var(confidence, 1, method).calculate(returns)
    
    def calculate_sharpe(
        self,
        returns: pd.Series,
        risk_free_rate: Optional[float] = None
    ) -> float:
        """Calculate Sharpe Ratio."""
        rf = risk_free_rate if risk_free_rate is not None else self.config.risk_free_rate
        return RiskMetrics.sharpe(rf).calculate(returns)
