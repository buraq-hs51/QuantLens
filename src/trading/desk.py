"""
Trading Desk API - Position Management, Risk Metrics, and Execution.

Enterprise-grade trading desk functionality:
- Real-time position tracking with P&L
- Risk metrics (VaR, Greeks, exposure)
- Order management and execution
- Compliance and limit checks
"""

import asyncio
import logging
from datetime import datetime, date
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import math
import random

logger = logging.getLogger(__name__)


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class OrderStatus(Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class PositionSide(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


@dataclass
class Order:
    """Trading order."""
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: int
    price: Optional[float] = None
    stop_price: Optional[float] = None
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: int = 0
    avg_fill_price: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "order_type": self.order_type.value,
            "quantity": self.quantity,
            "price": self.price,
            "stop_price": self.stop_price,
            "status": self.status.value,
            "filled_qty": self.filled_qty,
            "avg_fill_price": self.avg_fill_price,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


@dataclass
class Position:
    """Trading position with P&L tracking."""
    symbol: str
    quantity: int
    avg_cost: float
    current_price: float = 0.0
    realized_pnl: float = 0.0
    
    # Greeks (for options, simulated for stocks)
    delta: float = 1.0
    gamma: float = 0.0
    theta: float = 0.0
    vega: float = 0.0
    
    # Timestamps
    opened_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    @property
    def side(self) -> PositionSide:
        if self.quantity > 0:
            return PositionSide.LONG
        elif self.quantity < 0:
            return PositionSide.SHORT
        return PositionSide.FLAT
    
    @property
    def market_value(self) -> float:
        return abs(self.quantity) * self.current_price
    
    @property
    def cost_basis(self) -> float:
        return abs(self.quantity) * self.avg_cost
    
    @property
    def unrealized_pnl(self) -> float:
        if self.quantity > 0:
            return (self.current_price - self.avg_cost) * self.quantity
        elif self.quantity < 0:
            return (self.avg_cost - self.current_price) * abs(self.quantity)
        return 0.0
    
    @property
    def unrealized_pnl_pct(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return (self.unrealized_pnl / self.cost_basis) * 100
    
    @property
    def total_pnl(self) -> float:
        return self.unrealized_pnl + self.realized_pnl
    
    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "quantity": self.quantity,
            "side": self.side.value,
            "avg_cost": round(self.avg_cost, 2),
            "current_price": round(self.current_price, 2),
            "market_value": round(self.market_value, 2),
            "cost_basis": round(self.cost_basis, 2),
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "unrealized_pnl_pct": round(self.unrealized_pnl_pct, 2),
            "realized_pnl": round(self.realized_pnl, 2),
            "total_pnl": round(self.total_pnl, 2),
            "delta": self.delta,
            "opened_at": self.opened_at.isoformat()
        }


@dataclass
class RiskMetrics:
    """Portfolio risk metrics."""
    # Value at Risk
    var_95: float = 0.0
    var_99: float = 0.0
    expected_shortfall: float = 0.0
    
    # Portfolio Greeks
    portfolio_delta: float = 0.0
    portfolio_gamma: float = 0.0
    portfolio_theta: float = 0.0
    portfolio_vega: float = 0.0
    
    # Risk ratios
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    max_drawdown: float = 0.0
    
    # Exposure
    gross_exposure: float = 0.0
    net_exposure: float = 0.0
    beta: float = 0.0
    
    # Concentration
    largest_position_pct: float = 0.0
    sector_concentration: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "var_95": round(self.var_95, 2),
            "var_99": round(self.var_99, 2),
            "expected_shortfall": round(self.expected_shortfall, 2),
            "portfolio_delta": round(self.portfolio_delta, 2),
            "sharpe_ratio": round(self.sharpe_ratio, 2),
            "sortino_ratio": round(self.sortino_ratio, 2),
            "max_drawdown": round(self.max_drawdown, 4),
            "gross_exposure": round(self.gross_exposure, 2),
            "net_exposure": round(self.net_exposure, 2),
            "beta": round(self.beta, 2),
            "largest_position_pct": round(self.largest_position_pct, 2),
            "sector_concentration": self.sector_concentration
        }


class TradingDesk:
    """
    Trading desk manager with full position and risk tracking.
    
    Features:
    - Real-time position management
    - P&L attribution
    - Risk metrics calculation
    - Order management
    - Compliance checks
    """
    
    # Risk limits
    MAX_POSITION_SIZE = 10000  # shares
    MAX_SINGLE_EXPOSURE_PCT = 20  # % of portfolio
    MAX_GROSS_EXPOSURE = 2_000_000  # USD
    MAX_DAILY_VAR = 50_000  # USD
    
    def __init__(self, desk_id: str = "QUANT-01"):
        self.desk_id = desk_id
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.cash: float = 1_000_000.0  # Starting cash
        self.pnl_history: List[Dict] = []
        self.alerts: List[Dict] = []
        
        # Initialize with sample positions
        self._init_sample_positions()
    
    def _init_sample_positions(self):
        """Initialize desk with sample positions for demo."""
        sample_positions = [
            {"symbol": "AAPL", "qty": 500, "cost": 175.20, "price": 185.42},
            {"symbol": "MSFT", "qty": 200, "cost": 385.50, "price": 378.91},
            {"symbol": "NVDA", "qty": 100, "cost": 450.00, "price": 495.22},
            {"symbol": "GOOGL", "qty": 300, "cost": 135.00, "price": 141.80},
            {"symbol": "TSLA", "qty": -150, "cost": 260.00, "price": 248.48},  # Short
            {"symbol": "META", "qty": 200, "cost": 340.00, "price": 353.96},
            {"symbol": "JPM", "qty": 400, "cost": 165.00, "price": 172.34},
        ]
        
        for pos in sample_positions:
            self.positions[pos["symbol"]] = Position(
                symbol=pos["symbol"],
                quantity=pos["qty"],
                avg_cost=pos["cost"],
                current_price=pos["price"]
            )
    
    def update_prices(self, prices: Dict[str, float]):
        """Update current prices for all positions."""
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].current_price = price
                self.positions[symbol].updated_at = datetime.now()
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a symbol."""
        return self.positions.get(symbol.upper())
    
    def get_all_positions(self) -> List[dict]:
        """Get all positions as dicts."""
        return [pos.to_dict() for pos in self.positions.values() if pos.quantity != 0]
    
    def calculate_risk_metrics(self) -> RiskMetrics:
        """Calculate comprehensive risk metrics."""
        metrics = RiskMetrics()
        
        if not self.positions:
            return metrics
        
        # Calculate exposures
        long_exposure = sum(
            pos.market_value for pos in self.positions.values() if pos.quantity > 0
        )
        short_exposure = sum(
            pos.market_value for pos in self.positions.values() if pos.quantity < 0
        )
        
        metrics.gross_exposure = long_exposure + short_exposure
        metrics.net_exposure = long_exposure - short_exposure
        
        # Portfolio delta (net exposure as % of gross)
        if metrics.gross_exposure > 0:
            metrics.portfolio_delta = metrics.net_exposure / metrics.gross_exposure
        
        # Simple VaR calculation (assuming normal distribution)
        # In production, would use historical simulation or Monte Carlo
        portfolio_volatility = 0.02  # 2% daily vol assumption
        metrics.var_95 = metrics.gross_exposure * portfolio_volatility * 1.645
        metrics.var_99 = metrics.gross_exposure * portfolio_volatility * 2.326
        metrics.expected_shortfall = metrics.var_99 * 1.2  # Simplified ES
        
        # Beta (weighted average of position betas)
        stock_betas = {
            "AAPL": 1.2, "MSFT": 1.1, "GOOGL": 1.15, "AMZN": 1.25,
            "NVDA": 1.8, "META": 1.3, "TSLA": 2.0, "JPM": 1.1
        }
        weighted_beta = 0.0
        total_weight = 0.0
        for symbol, pos in self.positions.items():
            if pos.quantity != 0:
                weight = pos.market_value
                weighted_beta += stock_betas.get(symbol, 1.0) * weight
                total_weight += weight
        
        if total_weight > 0:
            metrics.beta = weighted_beta / total_weight
        
        # Sharpe ratio (simulated)
        metrics.sharpe_ratio = 1.5 + random.uniform(-0.3, 0.3)
        metrics.sortino_ratio = metrics.sharpe_ratio * 1.2
        
        # Max drawdown
        metrics.max_drawdown = 0.08 + random.uniform(0, 0.05)
        
        # Concentration
        if metrics.gross_exposure > 0:
            max_position = max(
                pos.market_value for pos in self.positions.values()
            )
            metrics.largest_position_pct = (max_position / metrics.gross_exposure) * 100
        
        # Sector concentration
        sector_map = {
            "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
            "NVDA": "Technology", "META": "Technology", "AMZN": "Technology",
            "TSLA": "Consumer", "JPM": "Finance"
        }
        sector_exposure = {}
        for symbol, pos in self.positions.items():
            sector = sector_map.get(symbol, "Other")
            sector_exposure[sector] = sector_exposure.get(sector, 0) + pos.market_value
        
        if metrics.gross_exposure > 0:
            metrics.sector_concentration = {
                sector: round((exp / metrics.gross_exposure) * 100, 1)
                for sector, exp in sector_exposure.items()
            }
        
        return metrics
    
    def get_pnl_summary(self) -> dict:
        """Get P&L summary for the desk."""
        total_unrealized = sum(pos.unrealized_pnl for pos in self.positions.values())
        total_realized = sum(pos.realized_pnl for pos in self.positions.values())
        
        # Daily P&L (simulated for demo)
        daily_pnl = total_unrealized * 0.3 + random.uniform(-2000, 3000)
        
        return {
            "desk_id": self.desk_id,
            "date": date.today().isoformat(),
            "daily_pnl": round(daily_pnl, 2),
            "unrealized_pnl": round(total_unrealized, 2),
            "realized_pnl": round(total_realized, 2),
            "total_pnl": round(total_unrealized + total_realized, 2),
            "cash": round(self.cash, 2),
            "nav": round(self.cash + sum(pos.market_value for pos in self.positions.values()), 2),
            "position_count": len([p for p in self.positions.values() if p.quantity != 0])
        }
    
    def check_risk_limits(self) -> List[Dict]:
        """Check if any risk limits are breached."""
        alerts = []
        metrics = self.calculate_risk_metrics()
        
        # VaR limit
        if metrics.var_95 > self.MAX_DAILY_VAR:
            alerts.append({
                "level": "danger",
                "type": "RISK_LIMIT",
                "message": f"VaR (95%) ${metrics.var_95:,.0f} exceeds limit ${self.MAX_DAILY_VAR:,}",
                "timestamp": datetime.now().isoformat()
            })
        
        # Gross exposure limit
        if metrics.gross_exposure > self.MAX_GROSS_EXPOSURE:
            alerts.append({
                "level": "warning",
                "type": "EXPOSURE_LIMIT",
                "message": f"Gross exposure ${metrics.gross_exposure:,.0f} near limit ${self.MAX_GROSS_EXPOSURE:,}",
                "timestamp": datetime.now().isoformat()
            })
        
        # Concentration limit
        if metrics.largest_position_pct > self.MAX_SINGLE_EXPOSURE_PCT:
            alerts.append({
                "level": "warning",
                "type": "CONCENTRATION",
                "message": f"Largest position {metrics.largest_position_pct:.1f}% exceeds {self.MAX_SINGLE_EXPOSURE_PCT}% limit",
                "timestamp": datetime.now().isoformat()
            })
        
        self.alerts = alerts
        return alerts
    
    def create_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.MARKET,
        price: Optional[float] = None
    ) -> Order:
        """Create a new order."""
        import uuid
        
        order = Order(
            order_id=str(uuid.uuid4())[:8].upper(),
            symbol=symbol.upper(),
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=price,
            status=OrderStatus.PENDING
        )
        
        self.orders[order.order_id] = order
        logger.info(f"Order created: {order.order_id} {side.value} {quantity} {symbol}")
        
        return order
    
    def get_orders(self, status: Optional[OrderStatus] = None) -> List[dict]:
        """Get orders, optionally filtered by status."""
        orders = list(self.orders.values())
        if status:
            orders = [o for o in orders if o.status == status]
        return [o.to_dict() for o in orders]
    
    def get_desk_summary(self) -> dict:
        """Get comprehensive desk summary."""
        pnl = self.get_pnl_summary()
        metrics = self.calculate_risk_metrics()
        alerts = self.check_risk_limits()
        
        return {
            "desk_id": self.desk_id,
            "timestamp": datetime.now().isoformat(),
            "pnl": pnl,
            "risk_metrics": metrics.to_dict(),
            "positions": self.get_all_positions(),
            "open_orders": self.get_orders(OrderStatus.OPEN),
            "alerts": alerts
        }


# Global desk instance
_trading_desk: Optional[TradingDesk] = None


def get_trading_desk() -> TradingDesk:
    """Get the global trading desk instance."""
    global _trading_desk
    if _trading_desk is None:
        _trading_desk = TradingDesk()
    return _trading_desk
