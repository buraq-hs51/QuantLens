"""Volatility metrics and forecasting models."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class VolatilityResult:
    """Volatility calculation result."""
    value: float
    annualized: float
    percentile: Optional[float] = None
    regime: str = "normal"  # "low", "normal", "high", "extreme"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "annualized": self.annualized,
            "percentile": self.percentile,
            "regime": self.regime,
        }


class HistoricalVolatility:
    """Historical volatility with multiple estimators (close-to-close, Parkinson, Garman-Klass, Yang-Zhang)."""
    
    def __init__(
        self,
        period: int = 20,
        method: str = "close",
        annualization: int = 252
    ):
        self.period = period
        self.method = method.lower()
        self.annualization = annualization
        self.name = f"HV_{period}_{method}"
        
        # Streaming
        self._returns_buffer: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate historical volatility."""
        if self.method == "close":
            return self._close_to_close(data)
        elif self.method == "parkinson":
            return self._parkinson(data)
        elif self.method == "garman_klass":
            return self._garman_klass(data)
        elif self.method == "yang_zhang":
            return self._yang_zhang(data)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _close_to_close(self, data: pd.DataFrame) -> pd.Series:
        """Standard close-to-close volatility."""
        returns = data["close"].pct_change()
        vol = returns.rolling(window=self.period).std()
        return vol * np.sqrt(self.annualization)
    
    def _parkinson(self, data: pd.DataFrame) -> pd.Series:
        """Parkinson volatility using high-low range."""
        log_hl = np.log(data["high"] / data["low"])
        vol = np.sqrt(
            (1 / (4 * np.log(2))) * 
            (log_hl ** 2).rolling(window=self.period).mean()
        )
        return vol * np.sqrt(self.annualization)
    
    def _garman_klass(self, data: pd.DataFrame) -> pd.Series:
        """Garman-Klass volatility using OHLC data."""
        log_hl = np.log(data["high"] / data["low"])
        log_co = np.log(data["close"] / data["open"])
        
        term1 = 0.5 * (log_hl ** 2)
        term2 = (2 * np.log(2) - 1) * (log_co ** 2)
        
        vol = np.sqrt(
            (term1 - term2).rolling(window=self.period).mean()
        )
        return vol * np.sqrt(self.annualization)
    
    def _yang_zhang(self, data: pd.DataFrame) -> pd.Series:
        """Yang-Zhang volatility accounting for overnight jumps."""
        log_oc = np.log(data["open"] / data["close"].shift(1))
        log_co = np.log(data["close"] / data["open"])
        log_ho = np.log(data["high"] / data["open"])
        log_lo = np.log(data["low"] / data["open"])
        log_hc = np.log(data["high"] / data["close"])
        log_lc = np.log(data["low"] / data["close"])
        
        # Overnight variance
        overnight_var = log_oc.rolling(window=self.period).var()
        
        # Open-to-close variance
        open_var = log_co.rolling(window=self.period).var()
        
        # Rogers-Satchell variance
        rs_var = (
            log_ho * log_hc + log_lo * log_lc
        ).rolling(window=self.period).mean()
        
        # Yang-Zhang variance
        k = 0.34 / (1.34 + (self.period + 1) / (self.period - 1))
        yz_var = overnight_var + k * open_var + (1 - k) * rs_var
        
        vol = np.sqrt(yz_var)
        return vol * np.sqrt(self.annualization)
    
    def update(self, return_value: float) -> Optional[float]:
        """Update with single return for streaming."""
        self._returns_buffer.append(return_value)
        
        if len(self._returns_buffer) < self.period:
            return None
        
        returns = list(self._returns_buffer)
        mean = sum(returns) / len(returns)
        variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
        
        return np.sqrt(variance) * np.sqrt(self.annualization)
    
    def reset(self) -> None:
        self._returns_buffer.clear()


class RealizedVolatility:
    """Realized volatility from high-frequency intraday data."""
    
    def __init__(
        self,
        sample_freq: str = "5T",  # 5-minute
        annualization: int = 252
    ):
        self.sample_freq = sample_freq
        self.annualization = annualization
        self.name = f"RV_{sample_freq}"
    
    def calculate(self, intraday_data: pd.DataFrame) -> float:
        """Calculate realized volatility from intraday data."""
        prices = intraday_data["close"].resample(self.sample_freq).last().dropna()
        
        # Calculate returns
        returns = prices.pct_change().dropna()
        
        # Realized variance is sum of squared returns
        realized_variance = (returns ** 2).sum()
        
        # Annualize
        daily_variance = realized_variance  # Already one day
        annualized_vol = np.sqrt(daily_variance * self.annualization)
        
        return annualized_vol
    
    def bipower_variation(self, intraday_data: pd.DataFrame) -> float:
        """Bipower variation - robust to jumps."""
        prices = intraday_data["close"].resample(self.sample_freq).last().dropna()
        returns = prices.pct_change().dropna()
        
        # Bipower variation
        abs_returns = returns.abs()
        bv = (np.pi / 2) * (abs_returns * abs_returns.shift(1)).sum()
        
        return np.sqrt(bv * self.annualization)
    
    def calculate_daily(self, intraday_data: pd.DataFrame) -> pd.Series:
        """Calculate daily realized volatility from intraday data."""
        prices = intraday_data["close"].resample(self.sample_freq).last().dropna()
        returns = prices.pct_change()
        
        # Group by date and calculate RV
        daily_rv = returns.groupby(returns.index.date).apply(
            lambda x: np.sqrt((x ** 2).sum() * self.annualization)
        )
        
        return daily_rv


class GARCHVolatility:
    """GARCH(1,1) volatility model for forecasting."""
    
    def __init__(
        self,
        omega: float = 0.00001,
        alpha: float = 0.1,
        beta: float = 0.85,
        annualization: int = 252
    ):
        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        self.annualization = annualization
        self.name = "GARCH_1_1"
        
        # State
        self._variance: Optional[float] = None
        self._long_run_var: float = omega / (1 - alpha - beta)
    
    @property
    def persistence(self) -> float:
        """GARCH persistence (α + β)."""
        return self.alpha + self.beta
    
    @property
    def half_life(self) -> float:
        """Half-life of volatility shocks (in days)."""
        if self.persistence >= 1:
            return float('inf')
        return np.log(0.5) / np.log(self.persistence)
    
    def forecast(self, horizon: int = 1) -> float:
        """Forecast volatility h steps ahead."""
        if self._variance is None:
            return np.sqrt(self._long_run_var * self.annualization)
        
        forecast_var = (
            self._long_run_var + 
            (self.persistence ** horizon) * (self._variance - self._long_run_var)
        )
        
        return np.sqrt(forecast_var * self.annualization)
    
    def update(self, return_value: float) -> float:
        """Update GARCH model with new return and get updated volatility forecast."""
        shock_squared = return_value ** 2
        
        if self._variance is None:
            # Initialize with unconditional variance
            self._variance = self._long_run_var
        
        # GARCH(1,1) update
        self._variance = (
            self.omega + 
            self.alpha * shock_squared + 
            self.beta * self._variance
        )
        
        return np.sqrt(self._variance * self.annualization)
    
    def fit(self, returns: pd.Series) -> Dict[str, float]:
        """Estimate GARCH parameters from returns using moment matching."""
        sample_var = returns.var()
        
        # Autocorrelation of squared returns
        sq_returns = returns ** 2
        rho1 = sq_returns.autocorr(lag=1)
        
        # Moment matching estimates
        # These are rough estimates - use arch package for proper MLE
        alpha_estimate = rho1 * 0.3
        beta_estimate = 0.9 - alpha_estimate
        omega_estimate = sample_var * (1 - alpha_estimate - beta_estimate)
        
        # Update parameters
        self.omega = max(0.00001, omega_estimate)
        self.alpha = max(0.01, min(0.3, alpha_estimate))
        self.beta = max(0.5, min(0.95, beta_estimate))
        
        # Ensure stationarity
        if self.alpha + self.beta >= 1:
            scale = 0.99 / (self.alpha + self.beta)
            self.alpha *= scale
            self.beta *= scale
        
        self._long_run_var = self.omega / (1 - self.alpha - self.beta)
        
        return {
            "omega": self.omega,
            "alpha": self.alpha,
            "beta": self.beta,
            "persistence": self.persistence,
            "half_life": self.half_life,
            "long_run_vol": np.sqrt(self._long_run_var * self.annualization),
        }
    
    def reset(self) -> None:
        self._variance = None


class ImpliedVolatility:
    """Black-Scholes implied volatility using Newton-Raphson."""
    
    def __init__(self):
        self.name = "IV"
    
    def black_scholes_call(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """Black-Scholes call price."""
        if T <= 0:
            return max(0, S - K)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * stats.norm.cdf(d1) - K * np.exp(-r * T) * stats.norm.cdf(d2)
        
        return call_price
    
    def black_scholes_put(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """Black-Scholes put price."""
        if T <= 0:
            return max(0, K - S)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        put_price = K * np.exp(-r * T) * stats.norm.cdf(-d2) - S * stats.norm.cdf(-d1)
        
        return put_price
    
    def vega(
        self,
        S: float,
        K: float,
        T: float,
        r: float,
        sigma: float
    ) -> float:
        """Option vega (sensitivity to volatility)."""
        if T <= 0:
            return 0
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        vega = S * stats.norm.pdf(d1) * np.sqrt(T)
        
        return vega
    
    def calculate(
        self,
        option_price: float,
        S: float,
        K: float,
        T: float,
        r: float,
        option_type: str = "call",
        initial_guess: float = 0.2,
        max_iterations: int = 100,
        tolerance: float = 1e-6
    ) -> Optional[float]:
        """Calculate implied volatility using Newton-Raphson."""
        if T <= 0:
            return None
        
        sigma = initial_guess
        price_func = self.black_scholes_call if option_type == "call" else self.black_scholes_put
        
        for _ in range(max_iterations):
            price = price_func(S, K, T, r, sigma)
            vega = self.vega(S, K, T, r, sigma)
            
            if vega < 1e-10:
                # Vega too small, can't converge
                return None
            
            diff = option_price - price
            
            if abs(diff) < tolerance:
                return sigma
            
            sigma = sigma + diff / vega
            
            # Bounds check
            if sigma <= 0:
                sigma = 0.001
            elif sigma > 5:
                sigma = 5
        
        return None  # Did not converge


class VolatilityCone:
    """Volatility cone analysis for comparing current vol to historical distribution."""
    
    def __init__(
        self,
        windows: List[int] = None,
        percentiles: List[float] = None
    ):
        self.windows = windows or [5, 10, 20, 30, 60, 90, 120]
        self.percentiles = percentiles or [10, 25, 50, 75, 90]
        self.name = "VolatilityCone"
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate volatility cone with percentiles for each window."""
        returns = data["close"].pct_change().dropna()
        
        cone_data = {}
        
        for window in self.windows:
            # Rolling volatility
            rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
            
            # Calculate percentiles
            percentile_values = {}
            for p in self.percentiles:
                percentile_values[f"p{int(p)}"] = rolling_vol.quantile(p / 100)
            
            # Add current value
            percentile_values["current"] = rolling_vol.iloc[-1]
            
            cone_data[window] = percentile_values
        
        return pd.DataFrame(cone_data).T
    
    def current_percentile(
        self,
        data: pd.DataFrame,
        window: int = 20
    ) -> float:
        """Calculate percentile rank of current volatility."""
        returns = data["close"].pct_change().dropna()
        rolling_vol = returns.rolling(window=window).std() * np.sqrt(252)
        
        current_vol = rolling_vol.iloc[-1]
        percentile = (rolling_vol < current_vol).mean() * 100
        
        return percentile


class VolatilityMetrics:
    """Factory class for volatility metrics."""
    
    @staticmethod
    def historical(
        period: int = 20,
        method: str = "close"
    ) -> HistoricalVolatility:
        return HistoricalVolatility(period, method)
    
    @staticmethod
    def realized(sample_freq: str = "5T") -> RealizedVolatility:
        return RealizedVolatility(sample_freq)
    
    @staticmethod
    def garch(
        omega: float = 0.00001,
        alpha: float = 0.1,
        beta: float = 0.85
    ) -> GARCHVolatility:
        return GARCHVolatility(omega, alpha, beta)
    
    @staticmethod
    def implied() -> ImpliedVolatility:
        return ImpliedVolatility()
    
    @staticmethod
    def cone(
        windows: List[int] = None,
        percentiles: List[float] = None
    ) -> VolatilityCone:
        return VolatilityCone(windows, percentiles)
