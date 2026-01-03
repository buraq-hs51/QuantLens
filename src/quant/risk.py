"""Risk metrics including VaR, CVaR, Sharpe, Sortino, and drawdown analysis."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
from collections import deque
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class RiskMetricsResult:
    """Risk metrics calculation result."""
    var_95: float
    var_99: float
    cvar_95: float
    sharpe: float
    sortino: float
    max_drawdown: float
    beta: Optional[float] = None
    alpha: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "var_95": self.var_95,
            "var_99": self.var_99,
            "cvar_95": self.cvar_95,
            "sharpe_ratio": self.sharpe,
            "sortino_ratio": self.sortino,
            "max_drawdown": self.max_drawdown,
            "beta": self.beta,
            "alpha": self.alpha,
        }


class ValueAtRisk:
    """Value at Risk with parametric, historical, and Monte Carlo methods."""
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        horizon: int = 1,
        method: str = "parametric"
    ):
        self.confidence_level = confidence_level
        self.horizon = horizon
        self.method = method.lower()
        self.name = f"VaR_{int(confidence_level*100)}_{method}"
    
    def calculate(
        self,
        returns: pd.Series,
        portfolio_value: float = 1.0
    ) -> float:
        """Calculate VaR using specified method."""
        if self.method == "parametric":
            return self._parametric_var(returns, portfolio_value)
        elif self.method == "historical":
            return self._historical_var(returns, portfolio_value)
        elif self.method == "monte_carlo":
            return self._monte_carlo_var(returns, portfolio_value)
        elif self.method == "cornish_fisher":
            return self._cornish_fisher_var(returns, portfolio_value)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _parametric_var(
        self,
        returns: pd.Series,
        portfolio_value: float
    ) -> float:
        """Parametric (Variance-Covariance) VaR assuming normal distribution."""
        mu = returns.mean()
        sigma = returns.std()
        
        # Z-score for confidence level
        z_score = stats.norm.ppf(1 - self.confidence_level)
        
        # Daily VaR
        daily_var = -(mu + sigma * z_score)
        
        # Scale to horizon (square root of time)
        var = daily_var * np.sqrt(self.horizon)
        
        return var * portfolio_value
    
    def _historical_var(
        self,
        returns: pd.Series,
        portfolio_value: float
    ) -> float:
        """Historical Simulation VaR using actual return distribution."""
        percentile = (1 - self.confidence_level) * 100
        
        # VaR is negative of the percentile
        daily_var = -np.percentile(returns.dropna(), percentile)
        
        # Scale to horizon
        var = daily_var * np.sqrt(self.horizon)
        
        return var * portfolio_value
    
    def _monte_carlo_var(
        self,
        returns: pd.Series,
        portfolio_value: float,
        num_simulations: int = 10000
    ) -> float:
        """
        Monte Carlo Simulation VaR.
        
        Simulates future returns using estimated distribution.
        """
        mu = returns.mean()
        sigma = returns.std()
        
        # Simulate returns
        np.random.seed(42)  # For reproducibility
        simulated_returns = np.random.normal(mu, sigma, num_simulations)
        
        # Calculate portfolio values
        simulated_values = portfolio_value * (1 + simulated_returns)
        losses = portfolio_value - simulated_values
        
        # VaR is percentile of losses
        var = np.percentile(losses, self.confidence_level * 100)
        
        # Scale to horizon
        var *= np.sqrt(self.horizon)
        
        return var
    
    def _cornish_fisher_var(
        self,
        returns: pd.Series,
        portfolio_value: float
    ) -> float:
        """
        Cornish-Fisher VaR (Modified VaR).
        
        Adjusts for skewness and kurtosis.
        Better for non-normal distributions.
        """
        mu = returns.mean()
        sigma = returns.std()
        skew = returns.skew()
        kurt = returns.kurtosis()  # Excess kurtosis
        
        # Z-score
        z = stats.norm.ppf(1 - self.confidence_level)
        
        # Cornish-Fisher expansion
        z_cf = (
            z +
            (z**2 - 1) * skew / 6 +
            (z**3 - 3*z) * kurt / 24 -
            (2*z**3 - 5*z) * skew**2 / 36
        )
        
        # Modified VaR
        daily_var = -(mu + sigma * z_cf)
        var = daily_var * np.sqrt(self.horizon)
        
        return var * portfolio_value
    
    def calculate_all_methods(
        self,
        returns: pd.Series,
        portfolio_value: float = 1.0
    ) -> Dict[str, float]:
        """Calculate VaR using all methods for comparison."""
        methods = ["parametric", "historical", "monte_carlo", "cornish_fisher"]
        
        results = {}
        for method in methods:
            self.method = method
            results[f"var_{method}"] = self.calculate(returns, portfolio_value)
        
        return results


class ConditionalVaR:
    """CVaR (Expected Shortfall) - expected loss given loss exceeds VaR."""
    
    def __init__(
        self,
        confidence_level: float = 0.95,
        method: str = "historical"
    ):
        self.confidence_level = confidence_level
        self.method = method.lower()
        self.name = f"CVaR_{int(confidence_level*100)}"
    
    def calculate(
        self,
        returns: pd.Series,
        portfolio_value: float = 1.0
    ) -> float:
        """Calculate CVaR (Expected Shortfall)."""
        if self.method == "parametric":
            return self._parametric_cvar(returns, portfolio_value)
        elif self.method == "historical":
            return self._historical_cvar(returns, portfolio_value)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _parametric_cvar(
        self,
        returns: pd.Series,
        portfolio_value: float
    ) -> float:
        """Parametric CVaR assuming normal distribution."""
        mu = returns.mean()
        sigma = returns.std()
        
        alpha = 1 - self.confidence_level
        z_alpha = stats.norm.ppf(alpha)
        pdf_z = stats.norm.pdf(z_alpha)
        
        cvar = -(mu - sigma * pdf_z / alpha)
        
        return cvar * portfolio_value
    
    def _historical_cvar(
        self,
        returns: pd.Series,
        portfolio_value: float
    ) -> float:
        """Historical CVaR - average of returns below VaR threshold."""
        threshold = np.percentile(returns.dropna(), (1 - self.confidence_level) * 100)
        
        # Average of returns below threshold
        tail_returns = returns[returns <= threshold]
        cvar = -tail_returns.mean()
        
        return cvar * portfolio_value


class SharpeRatio:
    """Sharpe Ratio - risk-adjusted return measure."""
    
    def __init__(
        self,
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ):
        self.risk_free_rate = risk_free_rate
        self.annualization = annualization
        self.name = "Sharpe"
    
    def calculate(
        self,
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None
    ) -> float:
        """Calculate annualized Sharpe Ratio."""
        if benchmark_returns is not None:
            excess_returns = returns - benchmark_returns
        else:
            daily_rf = self.risk_free_rate / self.annualization
            excess_returns = returns - daily_rf
        
        if excess_returns.std() == 0:
            return 0.0
        
        # Daily Sharpe
        daily_sharpe = excess_returns.mean() / excess_returns.std()
        
        # Annualize
        annual_sharpe = daily_sharpe * np.sqrt(self.annualization)
        
        return annual_sharpe
    
    def rolling(
        self,
        returns: pd.Series,
        window: int = 252
    ) -> pd.Series:
        """Calculate rolling Sharpe ratio."""
        daily_rf = self.risk_free_rate / self.annualization
        excess_returns = returns - daily_rf
        
        rolling_mean = excess_returns.rolling(window=window).mean()
        rolling_std = excess_returns.rolling(window=window).std()
        
        rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(self.annualization)
        
        return rolling_sharpe


class SortinoRatio:
    """Sortino Ratio - uses only downside volatility."""
    
    def __init__(
        self,
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ):
        self.risk_free_rate = risk_free_rate
        self.annualization = annualization
        self.name = "Sortino"
    
    def calculate(
        self,
        returns: pd.Series,
        mar: Optional[float] = None  # Minimum acceptable return
    ) -> float:
        """
        Calculate Sortino Ratio.
        
        Args:
            returns: Strategy returns
            mar: Minimum acceptable return (default: risk-free rate)
        
        Returns:
            Annualized Sortino ratio
        """
        if mar is None:
            mar = self.risk_free_rate / self.annualization
        
        excess_returns = returns - mar
        
        # Downside returns only
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return float('inf') if excess_returns.mean() > 0 else 0.0
        
        # Downside deviation
        downside_std = np.sqrt(np.mean(downside_returns ** 2))
        
        # Daily Sortino
        daily_sortino = excess_returns.mean() / downside_std
        
        # Annualize
        annual_sortino = daily_sortino * np.sqrt(self.annualization)
        
        return annual_sortino


class CalmarRatio:
    """Calmar Ratio - annualized return divided by max drawdown."""
    
    def __init__(self, annualization: int = 252):
        self.annualization = annualization
        self.name = "Calmar"
    
    def calculate(
        self,
        returns: pd.Series,
        prices: Optional[pd.Series] = None
    ) -> float:
        """Calculate Calmar Ratio."""
        if prices is None:
            prices = (1 + returns).cumprod()
        
        # Annualized return
        total_return = prices.iloc[-1] / prices.iloc[0] - 1
        num_years = len(returns) / self.annualization
        annual_return = (1 + total_return) ** (1 / num_years) - 1
        
        # Maximum drawdown
        max_dd = MaxDrawdown().calculate(prices=prices)
        
        if max_dd == 0:
            return float('inf') if annual_return > 0 else 0.0
        
        return annual_return / abs(max_dd)


class MaxDrawdown:
    """Maximum drawdown calculation for risk assessment."""
    
    def __init__(self):
        self.name = "MaxDrawdown"
    
    def calculate(
        self,
        returns: Optional[pd.Series] = None,
        prices: Optional[pd.Series] = None
    ) -> float:
        """Calculate maximum drawdown."""
        if prices is None:
            if returns is None:
                raise ValueError("Must provide either returns or prices")
            prices = (1 + returns).cumprod()
        
        # Running maximum
        running_max = prices.cummax()
        
        # Drawdown series
        drawdown = (prices - running_max) / running_max
        
        # Maximum drawdown
        max_drawdown = drawdown.min()
        
        return max_drawdown
    
    def calculate_series(
        self,
        returns: Optional[pd.Series] = None,
        prices: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """Calculate drawdown series with peak, trough, and recovery info."""
        if prices is None:
            if returns is None:
                raise ValueError("Must provide either returns or prices")
            prices = (1 + returns).cumprod()
        
        running_max = prices.cummax()
        drawdown = (prices - running_max) / running_max
        
        # Find max drawdown point
        max_dd_idx = drawdown.idxmin()
        max_dd = drawdown.loc[max_dd_idx]
        
        # Find peak before max drawdown
        peak_idx = prices.loc[:max_dd_idx].idxmax()
        peak_value = prices.loc[peak_idx]
        
        # Find recovery point (if exists)
        post_trough = prices.loc[max_dd_idx:]
        recovery_mask = post_trough >= peak_value
        recovery_idx = post_trough[recovery_mask].index[0] if recovery_mask.any() else None
        
        return pd.DataFrame({
            "drawdown": drawdown,
            "peak": running_max,
            "max_drawdown": max_dd,
            "peak_date": peak_idx,
            "trough_date": max_dd_idx,
            "recovery_date": recovery_idx,
        })


class Beta:
    """Beta coefficient measuring sensitivity to market movements."""
    
    def __init__(self, annualization: int = 252):
        self.annualization = annualization
        self.name = "Beta"
    
    def calculate(
        self,
        returns: pd.Series,
        market_returns: pd.Series
    ) -> float:
        """Calculate beta coefficient."""
        aligned = pd.concat([returns, market_returns], axis=1).dropna()
        if len(aligned) < 2:
            return 1.0
        
        asset_ret = aligned.iloc[:, 0]
        market_ret = aligned.iloc[:, 1]
        
        # Beta = Cov(asset, market) / Var(market)
        cov_matrix = np.cov(asset_ret, market_ret)
        covariance = cov_matrix[0, 1]
        market_variance = cov_matrix[1, 1]
        
        if market_variance == 0:
            return 1.0
        
        beta = covariance / market_variance
        
        return beta
    
    def rolling(
        self,
        returns: pd.Series,
        market_returns: pd.Series,
        window: int = 60
    ) -> pd.Series:
        """Calculate rolling beta."""
        aligned = pd.concat([returns, market_returns], axis=1).dropna()
        asset_ret = aligned.iloc[:, 0]
        market_ret = aligned.iloc[:, 1]
        
        rolling_cov = asset_ret.rolling(window=window).cov(market_ret)
        rolling_var = market_ret.rolling(window=window).var()
        
        rolling_beta = rolling_cov / rolling_var
        
        return rolling_beta


class Alpha:
    """
    Jensen's Alpha.
    
    α = R_p - [R_f + β(R_m - R_f)]
    
    Excess return after adjusting for market risk.
    
    Positive alpha = outperformance
    Negative alpha = underperformance
    """
    
    def __init__(
        self,
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ):
        self.risk_free_rate = risk_free_rate
        self.annualization = annualization
        self.name = "Alpha"
    
    def calculate(
        self,
        returns: pd.Series,
        market_returns: pd.Series,
        beta: Optional[float] = None
    ) -> float:
        """Calculate Jensen's Alpha."""
        if beta is None:
            beta = Beta(self.annualization).calculate(returns, market_returns)
        
        # Align returns
        aligned = pd.concat([returns, market_returns], axis=1).dropna()
        strategy_ret = aligned.iloc[:, 0]
        market_ret = aligned.iloc[:, 1]
        
        # Daily risk-free rate
        daily_rf = self.risk_free_rate / self.annualization
        
        # Expected return based on CAPM
        expected_return = daily_rf + beta * (market_ret.mean() - daily_rf)
        
        # Alpha = actual - expected
        daily_alpha = strategy_ret.mean() - expected_return
        
        # Annualize
        annual_alpha = daily_alpha * self.annualization
        
        return annual_alpha


class InformationRatio:
    """Information Ratio - active return per unit of tracking error."""
    
    def __init__(self, annualization: int = 252):
        self.annualization = annualization
        self.name = "IR"
    
    def calculate(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series
    ) -> float:
        """Calculate Information Ratio."""
        active_returns = returns - benchmark_returns
        
        # Tracking error
        tracking_error = active_returns.std()
        
        if tracking_error == 0:
            return 0.0
        
        # Daily IR
        daily_ir = active_returns.mean() / tracking_error
        
        # Annualize
        annual_ir = daily_ir * np.sqrt(self.annualization)
        
        return annual_ir


class RiskMetrics:
    """Factory class for risk metrics."""
    
    @staticmethod
    def var(
        confidence: float = 0.95,
        horizon: int = 1,
        method: str = "parametric"
    ) -> ValueAtRisk:
        return ValueAtRisk(confidence, horizon, method)
    
    @staticmethod
    def cvar(
        confidence: float = 0.95,
        method: str = "historical"
    ) -> ConditionalVaR:
        return ConditionalVaR(confidence, method)
    
    @staticmethod
    def sharpe(
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ) -> SharpeRatio:
        return SharpeRatio(risk_free_rate, annualization)
    
    @staticmethod
    def sortino(
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ) -> SortinoRatio:
        return SortinoRatio(risk_free_rate, annualization)
    
    @staticmethod
    def calmar(annualization: int = 252) -> CalmarRatio:
        return CalmarRatio(annualization)
    
    @staticmethod
    def max_drawdown() -> MaxDrawdown:
        return MaxDrawdown()
    
    @staticmethod
    def beta(annualization: int = 252) -> Beta:
        return Beta(annualization)
    
    @staticmethod
    def alpha(
        risk_free_rate: float = 0.0,
        annualization: int = 252
    ) -> Alpha:
        return Alpha(risk_free_rate, annualization)
    
    @staticmethod
    def information_ratio(annualization: int = 252) -> InformationRatio:
        return InformationRatio(annualization)
    
    @staticmethod
    def calculate_all(
        returns: pd.Series,
        benchmark_returns: Optional[pd.Series] = None,
        risk_free_rate: float = 0.0,
        portfolio_value: float = 1.0
    ) -> Dict[str, float]:
        """Calculate all risk metrics at once."""
        metrics = {}
        
        # VaR
        var_calc = ValueAtRisk(0.95, 1, "historical")
        metrics["var_95"] = var_calc.calculate(returns, portfolio_value)
        var_calc.confidence_level = 0.99
        metrics["var_99"] = var_calc.calculate(returns, portfolio_value)
        
        # CVaR
        cvar_calc = ConditionalVaR(0.95, "historical")
        metrics["cvar_95"] = cvar_calc.calculate(returns, portfolio_value)
        
        # Sharpe
        sharpe = SharpeRatio(risk_free_rate)
        metrics["sharpe"] = sharpe.calculate(returns)
        
        # Sortino
        sortino = SortinoRatio(risk_free_rate)
        metrics["sortino"] = sortino.calculate(returns)
        
        # Max Drawdown
        max_dd = MaxDrawdown()
        metrics["max_drawdown"] = max_dd.calculate(returns=returns)
        
        # Calmar
        calmar = CalmarRatio()
        metrics["calmar"] = calmar.calculate(returns)
        
        # Beta and Alpha (if benchmark provided)
        if benchmark_returns is not None:
            beta_calc = Beta()
            metrics["beta"] = beta_calc.calculate(returns, benchmark_returns)
            
            alpha_calc = Alpha(risk_free_rate)
            metrics["alpha"] = alpha_calc.calculate(returns, benchmark_returns, metrics["beta"])
            
            ir_calc = InformationRatio()
            metrics["information_ratio"] = ir_calc.calculate(returns, benchmark_returns)
        
        # Volatility
        metrics["volatility"] = returns.std() * np.sqrt(252)
        
        # Total return
        metrics["total_return"] = (1 + returns).prod() - 1
        
        return metrics
