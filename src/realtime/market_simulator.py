"""
Real-time Market Data Simulator for QuantDesk Pro.

Simulates:
- Live price ticks with realistic movements
- Order book updates (bid/ask)
- Volume spikes and patterns
- Market microstructure noise

This runs as a background task and broadcasts via WebSocket.
"""

import asyncio
import random
import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class MarketTick:
    """Single market tick."""
    symbol: str
    timestamp: datetime
    price: float
    bid: float
    ask: float
    bid_size: int
    ask_size: int
    last_size: int
    volume: int
    vwap: float
    
    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "price": round(self.price, 2),
            "bid": round(self.bid, 2),
            "ask": round(self.ask, 2),
            "bid_size": self.bid_size,
            "ask_size": self.ask_size,
            "last_size": self.last_size,
            "volume": self.volume,
            "vwap": round(self.vwap, 2)
        }


@dataclass
class StockState:
    """Current state of a stock."""
    symbol: str
    name: str
    sector: str
    base_price: float
    current_price: float = 0.0
    open_price: float = 0.0
    high: float = 0.0
    low: float = float('inf')
    volume: int = 0
    vwap_sum: float = 0.0
    tick_count: int = 0
    volatility: float = 0.02  # Daily volatility
    beta: float = 1.0
    
    # Microstructure
    spread_bps: float = 5.0  # Spread in basis points
    avg_trade_size: int = 100
    
    def __post_init__(self):
        if self.current_price == 0:
            self.current_price = self.base_price
        if self.open_price == 0:
            self.open_price = self.base_price
        if self.high == 0:
            self.high = self.base_price
        if self.low == float('inf'):
            self.low = self.base_price
    
    @property
    def change(self) -> float:
        return self.current_price - self.open_price
    
    @property
    def change_pct(self) -> float:
        return (self.change / self.open_price) * 100 if self.open_price else 0
    
    @property
    def vwap(self) -> float:
        return self.vwap_sum / self.volume if self.volume else self.current_price
    
    @property
    def spread(self) -> float:
        return self.current_price * (self.spread_bps / 10000)
    
    @property
    def bid(self) -> float:
        return self.current_price - self.spread / 2
    
    @property
    def ask(self) -> float:
        return self.current_price + self.spread / 2


class MarketDataSimulator:
    """
    Simulates realistic market data for a quant trading desk.
    
    Features:
    - GBM (Geometric Brownian Motion) price movements
    - Intraday patterns (U-shape volume)
    - Market-wide correlation via beta
    - News/event-driven jumps
    - Bid-ask spread dynamics
    """
    
    # Major US stocks with realistic parameters
    STOCK_UNIVERSE = [
        # Tech
        {"symbol": "AAPL", "name": "Apple Inc", "sector": "Technology", "price": 185.0, "vol": 0.25, "beta": 1.2},
        {"symbol": "MSFT", "name": "Microsoft", "sector": "Technology", "price": 378.0, "vol": 0.22, "beta": 1.1},
        {"symbol": "GOOGL", "name": "Alphabet", "sector": "Technology", "price": 141.0, "vol": 0.28, "beta": 1.15},
        {"symbol": "AMZN", "name": "Amazon", "sector": "Technology", "price": 178.0, "vol": 0.30, "beta": 1.25},
        {"symbol": "NVDA", "name": "NVIDIA", "sector": "Technology", "price": 495.0, "vol": 0.45, "beta": 1.8},
        {"symbol": "META", "name": "Meta Platforms", "sector": "Technology", "price": 354.0, "vol": 0.35, "beta": 1.3},
        {"symbol": "TSLA", "name": "Tesla", "sector": "Automotive", "price": 248.0, "vol": 0.50, "beta": 2.0},
        
        # Finance
        {"symbol": "JPM", "name": "JPMorgan Chase", "sector": "Finance", "price": 172.0, "vol": 0.20, "beta": 1.1},
        {"symbol": "GS", "name": "Goldman Sachs", "sector": "Finance", "price": 385.0, "vol": 0.25, "beta": 1.3},
        {"symbol": "MS", "name": "Morgan Stanley", "sector": "Finance", "price": 92.0, "vol": 0.25, "beta": 1.25},
        
        # Healthcare
        {"symbol": "JNJ", "name": "Johnson & Johnson", "sector": "Healthcare", "price": 156.0, "vol": 0.15, "beta": 0.7},
        {"symbol": "PFE", "name": "Pfizer", "sector": "Healthcare", "price": 28.0, "vol": 0.22, "beta": 0.65},
        
        # Consumer
        {"symbol": "WMT", "name": "Walmart", "sector": "Consumer", "price": 165.0, "vol": 0.15, "beta": 0.5},
        {"symbol": "KO", "name": "Coca-Cola", "sector": "Consumer", "price": 60.0, "vol": 0.12, "beta": 0.6},
    ]
    
    # Market indices
    INDEX_UNIVERSE = [
        {"symbol": "SPY", "name": "S&P 500 ETF", "sector": "Index", "price": 475.0, "vol": 0.15, "beta": 1.0},
        {"symbol": "QQQ", "name": "NASDAQ 100 ETF", "sector": "Index", "price": 405.0, "vol": 0.20, "beta": 1.1},
        {"symbol": "DIA", "name": "Dow Jones ETF", "sector": "Index", "price": 380.0, "vol": 0.12, "beta": 0.95},
    ]
    
    def __init__(self, tick_interval_ms: int = 500):
        self.tick_interval = tick_interval_ms / 1000.0
        self.stocks: Dict[str, StockState] = {}
        self.market_factor: float = 0.0  # Common market movement
        self.running = False
        self.subscribers: List[asyncio.Queue] = []
        
        # Initialize stocks
        for stock in self.STOCK_UNIVERSE + self.INDEX_UNIVERSE:
            self.stocks[stock["symbol"]] = StockState(
                symbol=stock["symbol"],
                name=stock["name"],
                sector=stock["sector"],
                base_price=stock["price"],
                volatility=stock["vol"],
                beta=stock["beta"]
            )
    
    def subscribe(self) -> asyncio.Queue:
        """Subscribe to market data updates."""
        queue = asyncio.Queue()
        self.subscribers.append(queue)
        return queue
    
    def unsubscribe(self, queue: asyncio.Queue):
        """Unsubscribe from market data."""
        if queue in self.subscribers:
            self.subscribers.remove(queue)
    
    async def broadcast(self, data: dict):
        """Broadcast data to all subscribers."""
        for queue in self.subscribers:
            try:
                await queue.put(data)
            except asyncio.QueueFull:
                pass  # Skip if queue is full
    
    def _generate_market_factor(self) -> float:
        """Generate common market movement (systemic risk)."""
        # Mean-reverting market factor
        reversion_speed = 0.1
        noise = random.gauss(0, 0.001)
        self.market_factor = self.market_factor * (1 - reversion_speed) + noise
        return self.market_factor
    
    def _get_intraday_volume_factor(self) -> float:
        """U-shaped intraday volume pattern."""
        now = datetime.now()
        # Simulate market hours (9:30 - 16:00 ET)
        minutes_from_open = (now.hour - 9) * 60 + now.minute - 30
        total_minutes = 390  # 6.5 hours
        
        if minutes_from_open < 0 or minutes_from_open > total_minutes:
            return 0.3  # Low volume outside market hours
        
        # U-shape: high at open, low at midday, high at close
        x = minutes_from_open / total_minutes
        return 0.5 + 0.8 * (4 * (x - 0.5) ** 2)
    
    def _generate_tick(self, stock: StockState) -> MarketTick:
        """Generate a realistic price tick using GBM."""
        # Time step (annualized)
        dt = self.tick_interval / (252 * 6.5 * 3600)  # Seconds to years
        
        # GBM: dS = μSdt + σSdW
        # With market factor for correlation
        market_return = self._generate_market_factor() * stock.beta
        idio_return = random.gauss(0, 1) * stock.volatility * math.sqrt(dt)
        total_return = market_return + idio_return
        
        # Apply return
        new_price = stock.current_price * (1 + total_return)
        
        # Occasional jumps (1% chance of news event)
        if random.random() < 0.01:
            jump = random.choice([-1, 1]) * random.uniform(0.01, 0.03)
            new_price *= (1 + jump)
            logger.debug(f"Price jump for {stock.symbol}: {jump:.2%}")
        
        # Update state
        stock.current_price = max(0.01, new_price)
        stock.high = max(stock.high, stock.current_price)
        stock.low = min(stock.low, stock.current_price)
        
        # Volume
        volume_factor = self._get_intraday_volume_factor()
        trade_size = int(stock.avg_trade_size * volume_factor * (0.5 + random.random()))
        stock.volume += trade_size
        stock.vwap_sum += stock.current_price * trade_size
        stock.tick_count += 1
        
        # Dynamic spread (wider when volatile)
        spread = stock.spread * (1 + abs(total_return) * 10)
        
        return MarketTick(
            symbol=stock.symbol,
            timestamp=datetime.now(),
            price=stock.current_price,
            bid=stock.current_price - spread / 2,
            ask=stock.current_price + spread / 2,
            bid_size=random.randint(100, 1000),
            ask_size=random.randint(100, 1000),
            last_size=trade_size,
            volume=stock.volume,
            vwap=stock.vwap
        )
    
    async def run(self):
        """Main simulation loop."""
        self.running = True
        logger.info("Market data simulator started")
        
        while self.running:
            # Generate ticks for all stocks
            ticks = []
            for symbol, stock in self.stocks.items():
                tick = self._generate_tick(stock)
                ticks.append(tick.to_dict())
            
            # Broadcast updates
            await self.broadcast({
                "type": "market_update",
                "timestamp": datetime.now().isoformat(),
                "ticks": ticks
            })
            
            # Wait for next tick
            await asyncio.sleep(self.tick_interval)
    
    def stop(self):
        """Stop the simulator."""
        self.running = False
        logger.info("Market data simulator stopped")
    
    def get_snapshot(self) -> Dict[str, dict]:
        """Get current market snapshot."""
        return {
            symbol: {
                "symbol": stock.symbol,
                "name": stock.name,
                "sector": stock.sector,
                "price": round(stock.current_price, 2),
                "open": round(stock.open_price, 2),
                "high": round(stock.high, 2),
                "low": round(stock.low, 2),
                "change": round(stock.change, 2),
                "change_pct": round(stock.change_pct, 2),
                "volume": stock.volume,
                "vwap": round(stock.vwap, 2),
                "bid": round(stock.bid, 2),
                "ask": round(stock.ask, 2)
            }
            for symbol, stock in self.stocks.items()
        }
    
    def get_quote(self, symbol: str) -> Optional[dict]:
        """Get quote for a single symbol."""
        stock = self.stocks.get(symbol.upper())
        if not stock:
            return None
        
        return {
            "symbol": stock.symbol,
            "name": stock.name,
            "price": round(stock.current_price, 2),
            "bid": round(stock.bid, 2),
            "ask": round(stock.ask, 2),
            "change": round(stock.change, 2),
            "change_pct": round(stock.change_pct, 2),
            "volume": stock.volume,
            "high": round(stock.high, 2),
            "low": round(stock.low, 2)
        }


# Singleton instance
_simulator: Optional[MarketDataSimulator] = None


def get_simulator() -> MarketDataSimulator:
    """Get the global market data simulator instance."""
    global _simulator
    if _simulator is None:
        _simulator = MarketDataSimulator()
    return _simulator


async def start_market_simulator():
    """Start the market data simulator as a background task."""
    simulator = get_simulator()
    if not simulator.running:
        asyncio.create_task(simulator.run())
        logger.info("Market data simulator background task started")


def stop_market_simulator():
    """Stop the market data simulator."""
    global _simulator
    if _simulator:
        _simulator.stop()
