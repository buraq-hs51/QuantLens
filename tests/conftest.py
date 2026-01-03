"""
Pytest configuration and fixtures.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_ddl():
    """Sample DDL statements for testing."""
    return {
        "users": """
            CREATE TABLE users (
                id INT PRIMARY KEY,
                name VARCHAR(255),
                email VARCHAR(255),
                created_at TIMESTAMP
            )
        """,
        "orders": """
            CREATE TABLE orders (
                id INT PRIMARY KEY,
                user_id INT,
                amount DECIMAL(10,2),
                status VARCHAR(50),
                created_at TIMESTAMP
            )
        """,
        "products": """
            CREATE TABLE products (
                id INT PRIMARY KEY,
                name VARCHAR(255),
                price DECIMAL(10,2),
                category VARCHAR(100)
            )
        """
    }


@pytest.fixture
def sample_questions():
    """Sample question-SQL pairs for testing."""
    return [
        {
            "question": "Get all users",
            "sql": "SELECT * FROM users",
            "tables": ["users"],
            "difficulty": "easy"
        },
        {
            "question": "Count orders by status",
            "sql": "SELECT status, COUNT(*) FROM orders GROUP BY status",
            "tables": ["orders"],
            "difficulty": "easy"
        },
        {
            "question": "Total revenue per user",
            "sql": """
                SELECT u.name, SUM(o.amount) as total
                FROM users u
                JOIN orders o ON u.id = o.user_id
                GROUP BY u.id, u.name
            """,
            "tables": ["users", "orders"],
            "difficulty": "medium"
        },
    ]


@pytest.fixture
def trading_ddl():
    """Trading-specific DDL for quant tests."""
    return {
        "trades": """
            CREATE TABLE trades (
                trade_id VARCHAR(36) PRIMARY KEY,
                symbol VARCHAR(10) NOT NULL,
                side ENUM('BUY', 'SELL') NOT NULL,
                price DECIMAL(18, 8) NOT NULL,
                quantity DECIMAL(18, 8) NOT NULL,
                trade_timestamp TIMESTAMP NOT NULL,
                trader_id VARCHAR(36) NOT NULL
            )
        """,
        "positions": """
            CREATE TABLE positions (
                position_id VARCHAR(36) PRIMARY KEY,
                account_id VARCHAR(36) NOT NULL,
                symbol VARCHAR(10) NOT NULL,
                quantity DECIMAL(18, 8) NOT NULL,
                average_entry_price DECIMAL(18, 8) NOT NULL,
                current_price DECIMAL(18, 8),
                unrealized_pnl DECIMAL(18, 8)
            )
        """,
        "market_data": """
            CREATE TABLE market_data (
                id BIGINT PRIMARY KEY,
                symbol VARCHAR(10) NOT NULL,
                timestamp TIMESTAMP NOT NULL,
                open DECIMAL(18, 8),
                high DECIMAL(18, 8),
                low DECIMAL(18, 8),
                close DECIMAL(18, 8),
                volume DECIMAL(18, 8)
            )
        """
    }


@pytest.fixture
def trading_questions():
    """Trading-specific question-SQL pairs."""
    return [
        {
            "question": "What is the total trading volume for AAPL?",
            "sql": "SELECT SUM(quantity) FROM trades WHERE symbol = 'AAPL'",
            "tables": ["trades"],
            "difficulty": "easy"
        },
        {
            "question": "Calculate VWAP for TSLA",
            "sql": """
                SELECT symbol, 
                    SUM(price * quantity) / SUM(quantity) as vwap
                FROM trades 
                WHERE symbol = 'TSLA'
                GROUP BY symbol
            """,
            "tables": ["trades"],
            "difficulty": "medium"
        },
        {
            "question": "Find top 5 positions by unrealized P&L",
            "sql": """
                SELECT symbol, quantity, unrealized_pnl
                FROM positions
                ORDER BY unrealized_pnl DESC
                LIMIT 5
            """,
            "tables": ["positions"],
            "difficulty": "easy"
        }
    ]
