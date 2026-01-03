"""Mean reversion indicators for statistical arbitrage and pairs trading."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
import numpy as np
import pandas as pd
from scipy import stats
import warnings


@dataclass
class MeanReversionResult:
    """Mean reversion analysis result."""
    z_score: float
    half_life: Optional[float] = None
    hurst: Optional[float] = None
    signal: str = "neutral"
    
    @property
    def is_overbought(self) -> bool:
        return self.z_score > 2.0
    
    @property
    def is_oversold(self) -> bool:
        return self.z_score < -2.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "z_score": self.z_score,
            "half_life": self.half_life,
            "hurst": self.hurst,
            "signal": self.signal,
            "is_overbought": self.is_overbought,
            "is_oversold": self.is_oversold,
        }


class ZScore:
    """Z-Score for measuring standard deviations from the mean."""
    
    def __init__(
        self,
        period: int = 20,
        column: str = "close"
    ):
        self.period = period
        self.column = column
        self.name = f"ZScore_{period}"
        
        # Streaming
        self._buffer: deque = deque(maxlen=period)
    
    def calculate(self, data: pd.DataFrame) -> pd.Series:
        """Calculate rolling Z-Score."""
        prices = data[self.column]
        
        rolling_mean = prices.rolling(window=self.period).mean()
        rolling_std = prices.rolling(window=self.period).std()
        
        z_score = (prices - rolling_mean) / rolling_std
        
        return z_score
    
    def calculate_spread(
        self,
        series1: pd.Series,
        series2: pd.Series,
        hedge_ratio: Optional[float] = None
    ) -> pd.DataFrame:
        """Calculate Z-Score of spread between two series for pairs trading."""
        if hedge_ratio is None:
            # Calculate hedge ratio from OLS regression
            hedge_ratio = self._calculate_hedge_ratio(series1, series2)
        
        # Calculate spread
        spread = series1 - hedge_ratio * series2
        
        # Calculate Z-Score of spread
        rolling_mean = spread.rolling(window=self.period).mean()
        rolling_std = spread.rolling(window=self.period).std()
        z_score = (spread - rolling_mean) / rolling_std
        
        return pd.DataFrame({
            "spread": spread,
            "z_score": z_score,
            "hedge_ratio": hedge_ratio,
        })
    
    def _calculate_hedge_ratio(
        self,
        series1: pd.Series,
        series2: pd.Series
    ) -> float:
        """Calculate hedge ratio using OLS regression."""
        # y = β * x + ε
        # Hedge ratio β = cov(y, x) / var(x)
        aligned = pd.concat([series1, series2], axis=1).dropna()
        if len(aligned) < 2:
            return 1.0
        
        y = aligned.iloc[:, 0]
        x = aligned.iloc[:, 1]
        
        cov = np.cov(y, x)[0, 1]
        var = np.var(x)
        
        if var == 0:
            return 1.0
        
        return cov / var
    
    def update(self, value: float) -> Optional[float]:
        """Update with single value for streaming."""
        self._buffer.append(value)
        
        if len(self._buffer) < self.period:
            return None
        
        values = list(self._buffer)
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        std = variance ** 0.5
        
        if std == 0:
            return 0.0
        
        return (value - mean) / std
    
    def reset(self) -> None:
        self._buffer.clear()


class HalfLife:
    """Half-life of mean reversion based on Ornstein-Uhlenbeck process."""
    
    def __init__(self):
        self.name = "HalfLife"
    
    def calculate(self, series: pd.Series) -> float:
        """Calculate half-life from price series using OLS regression."""
        series_centered = series - series.mean()
        
        # Lagged series
        lagged = series_centered.shift(1)
        delta = series_centered.diff()
        
        # Align and drop NaN
        aligned = pd.concat([delta, lagged], axis=1).dropna()
        if len(aligned) < 2:
            return float('inf')
        
        y = aligned.iloc[:, 0].values
        x = aligned.iloc[:, 1].values
        
        # OLS regression: ΔX = θ * X_{t-1}
        # θ = cov(ΔX, X_{t-1}) / var(X_{t-1})
        cov = np.cov(y, x)[0, 1]
        var = np.var(x)
        
        if var == 0:
            return float('inf')
        
        theta = cov / var
        
        # θ should be negative for mean reversion
        if theta >= 0:
            return float('inf')
        
        half_life = -np.log(2) / theta
        
        return half_life
    
    def calculate_spread(
        self,
        series1: pd.Series,
        series2: pd.Series,
        hedge_ratio: Optional[float] = None
    ) -> Dict[str, float]:
        """Calculate half-life of spread for pairs trading."""
        if hedge_ratio is None:
            # Calculate from regression
            aligned = pd.concat([series1, series2], axis=1).dropna()
            y = aligned.iloc[:, 0]
            x = aligned.iloc[:, 1]
            hedge_ratio = np.cov(y, x)[0, 1] / np.var(x)
        
        spread = series1 - hedge_ratio * series2
        half_life = self.calculate(spread)
        
        return {
            "half_life": half_life,
            "hedge_ratio": hedge_ratio,
            "spread_mean": spread.mean(),
            "spread_std": spread.std(),
        }


class HurstExponent:
    """Hurst Exponent for measuring trending vs mean-reverting behavior."""
    
    def __init__(self, method: str = "rs"):
        self.method = method.lower()
        self.name = f"Hurst_{method}"
    
    def calculate(
        self,
        series: pd.Series,
        min_window: int = 10,
        max_window: Optional[int] = None
    ) -> float:
        """Calculate Hurst exponent using R/S or DFA method."""
        if self.method == "rs":
            return self._rs_analysis(series, min_window, max_window)
        elif self.method == "dfa":
            return self._dfa(series, min_window, max_window)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _rs_analysis(
        self,
        series: pd.Series,
        min_window: int,
        max_window: Optional[int]
    ) -> float:
        """Rescaled Range (R/S) Analysis."""
        values = series.dropna().values
        n = len(values)
        
        if max_window is None:
            max_window = n // 4
        
        # Generate window sizes (powers of 2)
        window_sizes = []
        w = min_window
        while w <= max_window:
            window_sizes.append(w)
            w *= 2
        
        if len(window_sizes) < 2:
            return 0.5  # Not enough data
        
        rs_values = []
        
        for window in window_sizes:
            # Number of windows
            num_windows = n // window
            if num_windows == 0:
                continue
            
            rs_window = []
            
            for i in range(num_windows):
                # Extract window
                start = i * window
                end = start + window
                window_data = values[start:end]
                
                # Mean-adjusted cumulative sum
                mean = np.mean(window_data)
                cumsum = np.cumsum(window_data - mean)
                
                # Range
                R = np.max(cumsum) - np.min(cumsum)
                
                # Standard deviation
                S = np.std(window_data, ddof=1)
                
                if S > 0:
                    rs_window.append(R / S)
            
            if rs_window:
                rs_values.append((window, np.mean(rs_window)))
        
        if len(rs_values) < 2:
            return 0.5
        
        # Log-log regression
        log_n = np.log([x[0] for x in rs_values])
        log_rs = np.log([x[1] for x in rs_values])
        
        # OLS to find slope (Hurst exponent)
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, log_rs)
        
        # Bound Hurst exponent
        hurst = max(0, min(1, slope))
        
        return hurst
    
    def _dfa(
        self,
        series: pd.Series,
        min_window: int,
        max_window: Optional[int]
    ) -> float:
        """Detrended Fluctuation Analysis (DFA)."""
        values = series.dropna().values
        n = len(values)
        
        if max_window is None:
            max_window = n // 4
        
        # Integrate the series
        cumsum = np.cumsum(values - np.mean(values))
        
        # Window sizes
        window_sizes = []
        w = min_window
        while w <= max_window:
            window_sizes.append(w)
            w = int(w * 1.5)
        
        if len(window_sizes) < 2:
            return 0.5
        
        fluctuations = []
        
        for window in window_sizes:
            num_windows = n // window
            if num_windows == 0:
                continue
            
            f2_values = []
            
            for i in range(num_windows):
                start = i * window
                end = start + window
                segment = cumsum[start:end]
                
                # Linear fit (detrend)
                x = np.arange(len(segment))
                coeffs = np.polyfit(x, segment, 1)
                trend = np.polyval(coeffs, x)
                
                # Calculate fluctuation
                f2 = np.mean((segment - trend) ** 2)
                f2_values.append(f2)
            
            if f2_values:
                fluctuations.append((window, np.sqrt(np.mean(f2_values))))
        
        if len(fluctuations) < 2:
            return 0.5
        
        # Log-log regression
        log_n = np.log([x[0] for x in fluctuations])
        log_f = np.log([x[1] for x in fluctuations])
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, log_f)
        
        # Bound Hurst exponent
        hurst = max(0, min(1, slope))
        
        return hurst
    
    def interpret(self, hurst: float) -> str:
        """Interpret Hurst exponent value."""
        if hurst < 0.4:
            return "strong_mean_reversion"
        elif hurst < 0.5:
            return "weak_mean_reversion"
        elif hurst < 0.55:
            return "random_walk"
        elif hurst < 0.7:
            return "weak_trend"
        else:
            return "strong_trend"


class CointegratedPairs:
    """Cointegration analysis for pairs trading strategies."""
    
    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        self.name = "Cointegration"
    
    def engle_granger_test(
        self,
        series1: pd.Series,
        series2: pd.Series
    ) -> Dict[str, Any]:
        """
        Engle-Granger two-step cointegration test.
        
        1. Regress y on x to get residuals
        2. Test residuals for stationarity (ADF test)
        
        Returns:
            Dictionary with test results
        """
        # Align series
        aligned = pd.concat([series1, series2], axis=1).dropna()
        y = aligned.iloc[:, 0].values
        x = aligned.iloc[:, 1].values
        
        # Step 1: OLS regression
        # y = β * x + ε
        x_with_const = np.column_stack([np.ones(len(x)), x])
        
        try:
            beta = np.linalg.lstsq(x_with_const, y, rcond=None)[0]
        except:
            return {"cointegrated": False, "error": "Regression failed"}
        
        intercept, hedge_ratio = beta
        
        # Residuals (spread)
        residuals = y - (intercept + hedge_ratio * x)
        
        # Step 2: ADF test on residuals
        adf_result = self._adf_test(residuals)
        
        # Critical values (approximate for EG test)
        critical_values = {
            0.01: -3.96,
            0.05: -3.37,
            0.10: -3.07,
        }
        
        is_cointegrated = adf_result["adf_stat"] < critical_values.get(
            self.significance_level,
            critical_values[0.05]
        )
        
        return {
            "cointegrated": is_cointegrated,
            "adf_stat": adf_result["adf_stat"],
            "p_value": adf_result["p_value"],
            "hedge_ratio": hedge_ratio,
            "intercept": intercept,
            "spread_mean": np.mean(residuals),
            "spread_std": np.std(residuals),
            "critical_value": critical_values.get(self.significance_level, -3.37),
        }
    
    def _adf_test(self, series: np.ndarray) -> Dict[str, float]:
        """
        Augmented Dickey-Fuller test for stationarity.
        
        Simplified implementation using OLS.
        """
        # ΔY_t = α + β*Y_{t-1} + Σγ_i*ΔY_{t-i} + ε
        n = len(series)
        max_lag = min(int(np.floor(12 * (n / 100) ** 0.25)), n // 3)
        
        # Create lagged differences
        y_diff = np.diff(series)
        y_lag = series[:-1]
        
        # Basic ADF (no lagged differences for simplicity)
        # ΔY_t = α + β*Y_{t-1} + ε
        x = np.column_stack([np.ones(len(y_lag)), y_lag])
        
        try:
            beta = np.linalg.lstsq(x, y_diff, rcond=None)[0]
            residuals = y_diff - x @ beta
            
            # Standard error of β
            var_resid = np.sum(residuals ** 2) / (len(y_diff) - 2)
            var_beta = var_resid * np.linalg.inv(x.T @ x)[1, 1]
            se_beta = np.sqrt(var_beta)
            
            # t-statistic
            adf_stat = beta[1] / se_beta
            
            # Approximate p-value (using normal approximation)
            # Real implementation should use MacKinnon critical values
            p_value = stats.norm.cdf(adf_stat) * 2
            
        except:
            return {"adf_stat": 0, "p_value": 1.0}
        
        return {
            "adf_stat": adf_stat,
            "p_value": p_value,
        }
    
    def find_cointegrated_pairs(
        self,
        prices_df: pd.DataFrame,
        min_correlation: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Find cointegrated pairs from a universe of assets.
        
        Args:
            prices_df: DataFrame with asset prices as columns
            min_correlation: Minimum correlation to test for cointegration
        
        Returns:
            List of cointegrated pairs with statistics
        """
        symbols = prices_df.columns.tolist()
        cointegrated_pairs = []
        
        # Pre-filter by correlation
        correlations = prices_df.corr()
        
        # Test all pairs
        for i in range(len(symbols)):
            for j in range(i + 1, len(symbols)):
                sym1, sym2 = symbols[i], symbols[j]
                
                # Check correlation threshold
                if abs(correlations.loc[sym1, sym2]) < min_correlation:
                    continue
                
                # Test cointegration
                result = self.engle_granger_test(
                    prices_df[sym1],
                    prices_df[sym2]
                )
                
                if result.get("cointegrated"):
                    result["symbol1"] = sym1
                    result["symbol2"] = sym2
                    result["correlation"] = correlations.loc[sym1, sym2]
                    cointegrated_pairs.append(result)
        
        # Sort by ADF statistic (more negative = more cointegrated)
        cointegrated_pairs.sort(key=lambda x: x["adf_stat"])
        
        return cointegrated_pairs
    
    def calculate_spread(
        self,
        series1: pd.Series,
        series2: pd.Series,
        hedge_ratio: Optional[float] = None,
        normalize: bool = True
    ) -> pd.DataFrame:
        """
        Calculate spread for pairs trading.
        
        Args:
            series1: First price series (long leg)
            series2: Second price series (short leg)
            hedge_ratio: Optional hedge ratio
            normalize: If True, return z-score of spread
        
        Returns:
            DataFrame with spread and signals
        """
        # Calculate hedge ratio if not provided
        if hedge_ratio is None:
            result = self.engle_granger_test(series1, series2)
            hedge_ratio = result["hedge_ratio"]
        
        # Calculate spread
        spread = series1 - hedge_ratio * series2
        
        # Calculate z-score
        spread_mean = spread.rolling(window=20).mean()
        spread_std = spread.rolling(window=20).std()
        z_score = (spread - spread_mean) / spread_std
        
        # Generate signals
        def get_signal(z):
            if z > 2.0:
                return "short_spread"
            elif z < -2.0:
                return "long_spread"
            elif abs(z) < 0.5:
                return "exit"
            else:
                return "hold"
        
        signals = z_score.apply(get_signal)
        
        return pd.DataFrame({
            "spread": spread if not normalize else z_score,
            "z_score": z_score,
            "signal": signals,
            "hedge_ratio": hedge_ratio,
        })


class MeanReversionSignals:
    """
    Factory class for mean reversion indicators.
    """
    
    @staticmethod
    def z_score(period: int = 20, column: str = "close") -> ZScore:
        return ZScore(period, column)
    
    @staticmethod
    def half_life() -> HalfLife:
        return HalfLife()
    
    @staticmethod
    def hurst_exponent(method: str = "rs") -> HurstExponent:
        return HurstExponent(method)
    
    @staticmethod
    def cointegration(significance: float = 0.05) -> CointegratedPairs:
        return CointegratedPairs(significance)
