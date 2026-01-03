"""Technical analysis indicators with streaming and batch calculation support."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Optional, List, Dict, Any, Union, Tuple
import numpy as np
import pandas as pd
from collections import deque


@dataclass
class IndicatorResult:
    """Container for indicator calculation output."""
    name: str
    value: float
    timestamp: datetime
    symbol: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            **self.metadata,
        }


class TechnicalIndicator(ABC):
    """Base class for all technical indicators."""
    
    name: str = "base_indicator"
    
    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate indicator on historical data."""
        pass
    
    @abstractmethod
    def update(self, price: float) -> Optional[float]:
        """Update with single price for streaming calculation."""
        pass
    
    def reset(self) -> None:
        """Reset internal state for streaming."""
        pass


class MovingAverage(TechnicalIndicator):
    """Moving Average (SMA, EMA, WMA, DEMA, TEMA)."""
    
    def __init__(
        self,
        period: int = 20,
        ma_type: str = "sma",
        column: str = "close"
    ):
        self.period = period
        self.ma_type = ma_type.lower()
        self.column = column
        self.name = f"{ma_type.upper()}_{period}"
        
        # For streaming
        self._buffer: deque = deque(maxlen=period)
        self._ema_value: Optional[float] = None
        self._multiplier = 2 / (period + 1)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate moving average on DataFrame."""
        prices = data[self.column]
        
        if self.ma_type == "sma":
            return prices.rolling(window=self.period).mean()
        
        elif self.ma_type == "ema":
            return prices.ewm(span=self.period, adjust=False).mean()
        
        elif self.ma_type == "wma":
            weights = np.arange(1, self.period + 1)
            return prices.rolling(window=self.period).apply(
                lambda x: np.dot(x, weights) / weights.sum(),
                raw=True
            )
        
        elif self.ma_type == "dema":
            ema1 = prices.ewm(span=self.period, adjust=False).mean()
            ema2 = ema1.ewm(span=self.period, adjust=False).mean()
            return 2 * ema1 - ema2
        
        elif self.ma_type == "tema":
            ema1 = prices.ewm(span=self.period, adjust=False).mean()
            ema2 = ema1.ewm(span=self.period, adjust=False).mean()
            ema3 = ema2.ewm(span=self.period, adjust=False).mean()
            return 3 * ema1 - 3 * ema2 + ema3
        
        else:
            raise ValueError(f"Unknown MA type: {self.ma_type}")
    
    def update(self, price: float) -> Optional[float]:
        """Update with single price for streaming."""
        if self.ma_type == "sma":
            self._buffer.append(price)
            if len(self._buffer) == self.period:
                return sum(self._buffer) / self.period
            return None
        
        elif self.ma_type == "ema":
            if self._ema_value is None:
                self._buffer.append(price)
                if len(self._buffer) == self.period:
                    self._ema_value = sum(self._buffer) / self.period
                return self._ema_value
            else:
                self._ema_value = (price * self._multiplier) + (self._ema_value * (1 - self._multiplier))
                return self._ema_value
        
        return None
    
    def reset(self) -> None:
        """Reset internal state."""
        self._buffer.clear()
        self._ema_value = None


class RSI(TechnicalIndicator):
    """Relative Strength Index with Wilder's smoothing."""
    
    def __init__(self, period: int = 14, column: str = "close"):
        self.period = period
        self.column = column
        self.name = f"RSI_{period}"
        
        # For streaming
        self._prev_price: Optional[float] = None
        self._avg_gain: Optional[float] = None
        self._avg_loss: Optional[float] = None
        self._gains: deque = deque(maxlen=period)
        self._losses: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate RSI on DataFrame."""
        prices = data[self.column]
        
        # Calculate price changes
        delta = prices.diff()
        
        # Separate gains and losses
        gains = delta.where(delta > 0, 0)
        losses = (-delta).where(delta < 0, 0)
        
        # Calculate average gains/losses using Wilder's smoothing
        avg_gain = gains.ewm(alpha=1/self.period, adjust=False).mean()
        avg_loss = losses.ewm(alpha=1/self.period, adjust=False).mean()
        
        # Calculate RS and RSI
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def update(self, price: float) -> Optional[float]:
        """Update with single price for streaming."""
        if self._prev_price is None:
            self._prev_price = price
            return None
        
        # Calculate gain/loss
        change = price - self._prev_price
        gain = max(0, change)
        loss = max(0, -change)
        
        self._prev_price = price
        
        if self._avg_gain is None:
            # Building initial period
            self._gains.append(gain)
            self._losses.append(loss)
            
            if len(self._gains) == self.period:
                self._avg_gain = sum(self._gains) / self.period
                self._avg_loss = sum(self._losses) / self.period
                return self._calculate_rsi()
            return None
        else:
            # Wilder's smoothing
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            return self._calculate_rsi()
    
    def _calculate_rsi(self) -> float:
        """Calculate RSI from avg gain/loss."""
        if self._avg_loss == 0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100 - (100 / (1 + rs))
    
    def reset(self) -> None:
        """Reset internal state."""
        self._prev_price = None
        self._avg_gain = None
        self._avg_loss = None
        self._gains.clear()
        self._losses.clear()


@dataclass
class MACDResult:
    """MACD calculation result."""
    macd_line: float
    signal_line: float
    histogram: float
    
    @property
    def is_bullish(self) -> bool:
        """Check for bullish crossover."""
        return self.histogram > 0
    
    @property
    def is_bearish(self) -> bool:
        """Check for bearish crossover."""
        return self.histogram < 0


class MACD(TechnicalIndicator):
    """MACD with signal line and histogram."""
    
    def __init__(
        self,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        column: str = "close"
    ):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.column = column
        self.name = f"MACD_{fast_period}_{slow_period}_{signal_period}"
        
        # For streaming
        self._fast_ema = MovingAverage(fast_period, "ema", column)
        self._slow_ema = MovingAverage(slow_period, "ema", column)
        self._signal_ema: Optional[float] = None
        self._macd_buffer: deque = deque(maxlen=signal_period)
        self._signal_multiplier = 2 / (signal_period + 1)
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate MACD on DataFrame."""
        prices = data[self.column]
        
        # Calculate EMAs
        fast_ema = prices.ewm(span=self.fast_period, adjust=False).mean()
        slow_ema = prices.ewm(span=self.slow_period, adjust=False).mean()
        
        # MACD line
        macd_line = fast_ema - slow_ema
        
        # Signal line
        signal_line = macd_line.ewm(span=self.signal_period, adjust=False).mean()
        
        # Histogram
        histogram = macd_line - signal_line
        
        return pd.DataFrame({
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram,
        })
    
    def update(self, price: float) -> Optional[MACDResult]:
        """Update with single price for streaming."""
        fast = self._fast_ema.update(price)
        slow = self._slow_ema.update(price)
        
        if fast is None or slow is None:
            return None
        
        macd_value = fast - slow
        
        if self._signal_ema is None:
            self._macd_buffer.append(macd_value)
            if len(self._macd_buffer) == self.signal_period:
                self._signal_ema = sum(self._macd_buffer) / self.signal_period
                return MACDResult(
                    macd_line=macd_value,
                    signal_line=self._signal_ema,
                    histogram=macd_value - self._signal_ema,
                )
            return None
        else:
            self._signal_ema = (macd_value * self._signal_multiplier) + \
                              (self._signal_ema * (1 - self._signal_multiplier))
            return MACDResult(
                macd_line=macd_value,
                signal_line=self._signal_ema,
                histogram=macd_value - self._signal_ema,
            )
    
    def reset(self) -> None:
        """Reset internal state."""
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._signal_ema = None
        self._macd_buffer.clear()


@dataclass
class BollingerBandsResult:
    """Bollinger Bands calculation result."""
    upper: float
    middle: float
    lower: float
    bandwidth: float
    percent_b: float
    
    @property
    def is_overbought(self) -> bool:
        """Price above upper band."""
        return self.percent_b > 1.0
    
    @property
    def is_oversold(self) -> bool:
        """Price below lower band."""
        return self.percent_b < 0.0


class BollingerBands(TechnicalIndicator):
    """Bollinger Bands with bandwidth and %B."""
    
    def __init__(
        self,
        period: int = 20,
        num_std: float = 2.0,
        column: str = "close"
    ):
        self.period = period
        self.num_std = num_std
        self.column = column
        self.name = f"BB_{period}_{num_std}"
        
        # For streaming
        self._buffer: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate Bollinger Bands on DataFrame."""
        prices = data[self.column]
        
        # Middle band (SMA)
        middle = prices.rolling(window=self.period).mean()
        
        # Standard deviation
        std = prices.rolling(window=self.period).std()
        
        # Upper and lower bands
        upper = middle + (std * self.num_std)
        lower = middle - (std * self.num_std)
        
        # %B indicator
        percent_b = (prices - lower) / (upper - lower)
        
        # Bandwidth
        bandwidth = (upper - lower) / middle
        
        return pd.DataFrame({
            "upper": upper,
            "middle": middle,
            "lower": lower,
            "bandwidth": bandwidth,
            "percent_b": percent_b,
        })
    
    def update(self, price: float) -> Optional[BollingerBandsResult]:
        """Update with single price for streaming."""
        self._buffer.append(price)
        
        if len(self._buffer) < self.period:
            return None
        
        prices = list(self._buffer)
        middle = sum(prices) / self.period
        
        # Standard deviation
        variance = sum((p - middle) ** 2 for p in prices) / self.period
        std = variance ** 0.5
        
        upper = middle + (std * self.num_std)
        lower = middle - (std * self.num_std)
        
        bandwidth = (upper - lower) / middle if middle != 0 else 0
        percent_b = (price - lower) / (upper - lower) if upper != lower else 0.5
        
        return BollingerBandsResult(
            upper=upper,
            middle=middle,
            lower=lower,
            bandwidth=bandwidth,
            percent_b=percent_b,
        )
    
    def reset(self) -> None:
        """Reset internal state."""
        self._buffer.clear()


class ATR(TechnicalIndicator):
    """Average True Range volatility indicator with Wilder's smoothing."""
    
    def __init__(self, period: int = 14):
        self.period = period
        self.name = f"ATR_{period}"
        
        # For streaming
        self._prev_close: Optional[float] = None
        self._atr: Optional[float] = None
        self._tr_buffer: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate ATR on DataFrame."""
        high = data["high"]
        low = data["low"]
        close = data["close"]
        
        # True Range
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # ATR with Wilder's smoothing
        atr = true_range.ewm(alpha=1/self.period, adjust=False).mean()
        
        return atr
    
    def update(self, high: float, low: float, close: float) -> Optional[float]:
        """Update with single bar for streaming."""
        if self._prev_close is None:
            self._prev_close = close
            return None
        
        # Calculate True Range
        tr = max(
            high - low,
            abs(high - self._prev_close),
            abs(low - self._prev_close)
        )
        
        self._prev_close = close
        
        if self._atr is None:
            self._tr_buffer.append(tr)
            if len(self._tr_buffer) == self.period:
                self._atr = sum(self._tr_buffer) / self.period
                return self._atr
            return None
        else:
            # Wilder's smoothing
            self._atr = (self._atr * (self.period - 1) + tr) / self.period
            return self._atr
    
    def reset(self) -> None:
        """Reset internal state."""
        self._prev_close = None
        self._atr = None
        self._tr_buffer.clear()


@dataclass
class StochasticResult:
    """Stochastic Oscillator result."""
    k: float  # Fast %K
    d: float  # Slow %D
    
    @property
    def is_overbought(self) -> bool:
        """Above 80 level."""
        return self.k > 80
    
    @property
    def is_oversold(self) -> bool:
        """Below 20 level."""
        return self.k < 20


class StochasticOscillator(TechnicalIndicator):
    """Stochastic Oscillator with %K and %D."""
    
    def __init__(
        self,
        k_period: int = 14,
        k_smooth: int = 3,
        d_period: int = 3
    ):
        self.k_period = k_period
        self.k_smooth = k_smooth
        self.d_period = d_period
        self.name = f"Stoch_{k_period}_{k_smooth}_{d_period}"
        
        # For streaming
        self._high_buffer: deque = deque(maxlen=k_period)
        self._low_buffer: deque = deque(maxlen=k_period)
        self._k_buffer: deque = deque(maxlen=k_smooth)
        self._d_buffer: deque = deque(maxlen=d_period)
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate Stochastic on DataFrame."""
        high = data["high"]
        low = data["low"]
        close = data["close"]
        
        # Highest high and lowest low over k_period
        highest_high = high.rolling(window=self.k_period).max()
        lowest_low = low.rolling(window=self.k_period).min()
        
        # Raw %K
        raw_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        
        # Smooth %K
        k = raw_k.rolling(window=self.k_smooth).mean()
        
        # %D (signal line)
        d = k.rolling(window=self.d_period).mean()
        
        return pd.DataFrame({
            "k": k,
            "d": d,
        })
    
    def update(self, high: float, low: float, close: float) -> Optional[StochasticResult]:
        """Update with single bar for streaming."""
        self._high_buffer.append(high)
        self._low_buffer.append(low)
        
        if len(self._high_buffer) < self.k_period:
            return None
        
        highest_high = max(self._high_buffer)
        lowest_low = min(self._low_buffer)
        
        if highest_high == lowest_low:
            raw_k = 50.0
        else:
            raw_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
        
        self._k_buffer.append(raw_k)
        
        if len(self._k_buffer) < self.k_smooth:
            return None
        
        k = sum(self._k_buffer) / len(self._k_buffer)
        self._d_buffer.append(k)
        
        if len(self._d_buffer) < self.d_period:
            return None
        
        d = sum(self._d_buffer) / len(self._d_buffer)
        
        return StochasticResult(k=k, d=d)
    
    def reset(self) -> None:
        """Reset internal state."""
        self._high_buffer.clear()
        self._low_buffer.clear()
        self._k_buffer.clear()
        self._d_buffer.clear()


class WilliamsR(TechnicalIndicator):
    """Williams %R momentum indicator."""
    
    def __init__(self, period: int = 14):
        self.period = period
        self.name = f"WilliamsR_{period}"
        
        self._high_buffer: deque = deque(maxlen=period)
        self._low_buffer: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate Williams %R on DataFrame."""
        high = data["high"]
        low = data["low"]
        close = data["close"]
        
        highest_high = high.rolling(window=self.period).max()
        lowest_low = low.rolling(window=self.period).min()
        
        williams_r = -100 * (highest_high - close) / (highest_high - lowest_low)
        
        return williams_r
    
    def update(self, high: float, low: float, close: float) -> Optional[float]:
        """Update with single bar for streaming."""
        self._high_buffer.append(high)
        self._low_buffer.append(low)
        
        if len(self._high_buffer) < self.period:
            return None
        
        highest_high = max(self._high_buffer)
        lowest_low = min(self._low_buffer)
        
        if highest_high == lowest_low:
            return -50.0
        
        return -100 * (highest_high - close) / (highest_high - lowest_low)
    
    def reset(self) -> None:
        """Reset internal state."""
        self._high_buffer.clear()
        self._low_buffer.clear()


class ADX(TechnicalIndicator):
    """Average Directional Index for trend strength measurement."""
    
    def __init__(self, period: int = 14):
        self.period = period
        self.name = f"ADX_{period}"
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate ADX on DataFrame."""
        high = data["high"]
        low = data["low"]
        close = data["close"]
        
        # True Range
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        
        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
        minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)
        
        # Smoothed values (Wilder's smoothing)
        atr = tr.ewm(alpha=1/self.period, adjust=False).mean()
        plus_dm_smooth = plus_dm.ewm(alpha=1/self.period, adjust=False).mean()
        minus_dm_smooth = minus_dm.ewm(alpha=1/self.period, adjust=False).mean()
        
        # Directional Indicators
        plus_di = 100 * plus_dm_smooth / atr
        minus_di = 100 * minus_dm_smooth / atr
        
        # DX and ADX
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = dx.ewm(alpha=1/self.period, adjust=False).mean()
        
        return pd.DataFrame({
            "adx": adx,
            "plus_di": plus_di,
            "minus_di": minus_di,
        })
    
    def update(self, high: float, low: float, close: float) -> Optional[float]:
        """Streaming update - not fully implemented for simplicity."""
        raise NotImplementedError("ADX streaming not implemented. Use calculate() with DataFrame.")
    
    def reset(self) -> None:
        pass


class OBV(TechnicalIndicator):
    """On-Balance Volume indicator."""
    
    def __init__(self):
        self.name = "OBV"
        self._prev_close: Optional[float] = None
        self._obv: float = 0.0
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate OBV on DataFrame."""
        close = data["close"]
        volume = data["volume"]
        
        # Direction: 1 if up, -1 if down, 0 if unchanged
        direction = close.diff().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        
        # OBV is cumulative sum of signed volume
        obv = (direction * volume).cumsum()
        
        return obv
    
    def update(self, close: float, volume: float) -> float:
        """Update with single bar for streaming."""
        if self._prev_close is not None:
            if close > self._prev_close:
                self._obv += volume
            elif close < self._prev_close:
                self._obv -= volume
        
        self._prev_close = close
        return self._obv
    
    def reset(self) -> None:
        """Reset internal state."""
        self._prev_close = None
        self._obv = 0.0


class VWAP(TechnicalIndicator):
    """Volume Weighted Average Price indicator."""
    
    def __init__(self):
        self.name = "VWAP"
        self._cumulative_tp_vol: float = 0.0
        self._cumulative_vol: float = 0.0
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate VWAP on DataFrame."""
        typical_price = (data["high"] + data["low"] + data["close"]) / 3
        volume = data["volume"]
        
        cumulative_tp_vol = (typical_price * volume).cumsum()
        cumulative_vol = volume.cumsum()
        
        vwap = cumulative_tp_vol / cumulative_vol
        
        return vwap
    
    def update(self, high: float, low: float, close: float, volume: float) -> float:
        """Update with single bar for streaming."""
        typical_price = (high + low + close) / 3
        
        self._cumulative_tp_vol += typical_price * volume
        self._cumulative_vol += volume
        
        if self._cumulative_vol == 0:
            return 0.0
        
        return self._cumulative_tp_vol / self._cumulative_vol
    
    def reset(self) -> None:
        """Reset for new trading day."""
        self._cumulative_tp_vol = 0.0
        self._cumulative_vol = 0.0


# Factory class
class TechnicalIndicators:
    """Factory class for technical indicators."""
    
    @staticmethod
    def sma(period: int = 20, column: str = "close") -> MovingAverage:
        return MovingAverage(period, "sma", column)
    
    @staticmethod
    def ema(period: int = 20, column: str = "close") -> MovingAverage:
        return MovingAverage(period, "ema", column)
    
    @staticmethod
    def rsi(period: int = 14, column: str = "close") -> RSI:
        return RSI(period, column)
    
    @staticmethod
    def macd(
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
        column: str = "close"
    ) -> MACD:
        return MACD(fast, slow, signal, column)
    
    @staticmethod
    def bollinger_bands(
        period: int = 20,
        num_std: float = 2.0,
        column: str = "close"
    ) -> BollingerBands:
        return BollingerBands(period, num_std, column)
    
    @staticmethod
    def atr(period: int = 14) -> ATR:
        return ATR(period)
    
    @staticmethod
    def stochastic(
        k_period: int = 14,
        k_smooth: int = 3,
        d_period: int = 3
    ) -> StochasticOscillator:
        return StochasticOscillator(k_period, k_smooth, d_period)
    
    @staticmethod
    def williams_r(period: int = 14) -> WilliamsR:
        return WilliamsR(period)
    
    @staticmethod
    def adx(period: int = 14) -> ADX:
        return ADX(period)
    
    @staticmethod
    def obv() -> OBV:
        return OBV()
    
    @staticmethod
    def vwap() -> VWAP:
        return VWAP()
