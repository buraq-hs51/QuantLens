<div align="center">

# QuantLens

### Talk to Your Trading Data

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Llama](https://img.shields.io/badge/Llama_3.1-Local_LLM-FF6600?style=for-the-badge)](https://ollama.ai/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black)](https://duckdb.org/)

*Ask questions in English. Get SQL and data back. No cloud. No API keys. 100% local.*

[Quick Start](#quick-start) · [Demo](#demo) · [How It Works](#how-it-works) · [API](#api)

</div>

---

## What is QuantLens?

QuantLens is a natural language to SQL system built for quantitative finance. It lets you query trading data using plain English instead of writing SQL.

**Who is it for?**
- Portfolio managers who want quick answers without waiting for engineering
- Quant developers who want faster data exploration
- Trading desks that need real-time data access
- Anyone working with financial data who doesn't want to write SQL

**What can you ask?**
- "Show me Apple's closing price this week"
- "What are the top 5 performing stocks?"
- "Compare AAPL vs MSFT performance"
- "What's my portfolio's total P&L?"
- "Which stocks have the highest volatility?"

---

## The Problem

You have trading data. You want answers. But first you have to write SQL.

**The old way:**
```sql
SELECT symbol, close, volume 
FROM stock_prices 
WHERE symbol = 'AAPL' 
AND date >= '2026-01-01'
ORDER BY date DESC;
```

**The QuantLens way:**
```
"Show me Apple's closing prices this month"
```

Same result. No SQL required.

---

## The Solution

QuantLens converts natural language into SQL using a local LLM. Your data never leaves your machine.

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   "What are the top 5 performing stocks?"                       │
│                          │                                      │
│                          ▼                                      │
│                 ┌─────────────────┐                             │
│                 │  Intent Router  │                             │
│                 └────────┬────────┘                             │
│                          │                                      │
│        ┌─────────────────┼─────────────────┐                    │
│        ▼                 ▼                 ▼                    │
│   ┌─────────┐       ┌─────────┐       ┌─────────┐               │
│   │  TURBO  │       │  FAST   │       │   LLM   │               │
│   │ <10ms   │       │ 20-50ms │       │  1-2s   │               │
│   └────┬────┘       └────┬────┘       └────┬────┘               │
│        └─────────────────┼─────────────────┘                    │
│                          ▼                                      │
│                 ┌─────────────────┐                             │
│                 │     DuckDB      │                             │
│                 └────────┬────────┘                             │
│                          ▼                                      │
│   {                                                             │
│     "sql": "SELECT symbol, gain FROM ...",                      │
│     "data": [{"symbol": "NVDA", "gain": 12.4}, ...],            │
│     "insight": "NVDA leads with 12.4% gain"                     │
│   }                                                             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Demo

### Top Performing Stocks
![Top Performing Stocks](images/workingimage1.png)

### Microsoft Closing Price Last Week
![Microsoft Closing Price Last Week](images/workingimage2.png)

### Compare AAPL vs MSFT vs STI vs DJI
![Compare AAPL vs MSFT vs STI vs DJI](images/workingimage3.png)

### SPX History Last Week
![SPX History Last Week](images/workingimage4.png)

---

## How It Works

### The Query Pipeline

When you ask a question, QuantLens doesn't just blindly call an LLM. It follows a smart routing process:

1. **Intent Classification** — First, the system analyzes your question to understand what you're asking for (price lookup, comparison, aggregation, etc.)

2. **Engine Selection** — Based on the intent, it picks the fastest engine that can handle the query

3. **SQL Generation** — The selected engine generates the appropriate SQL query

4. **Execution** — The query runs against DuckDB and returns results

5. **Response** — You get back the SQL, the data, and an optional insight explaining the results

### Three Engines

Not every question needs an LLM. QuantLens picks the fastest path.

| Engine | Speed | Used For |
| ------ | ----- | -------- |
| **TurboEngine** | < 10ms | Price lookups, symbol search, pre-computed metrics |
| **Fast Query** | 20-50ms | Date ranges, aggregations, patterns |
| **LLM Agent** | 1-2s | Complex joins, free-form questions |

### Why Local?

- **Privacy** — Your trading data stays on your machine
- **Cost** — No per-query API fees
- **Speed** — No network round-trip for LLM calls
- **Control** — Fine-tune on your own data if needed

### Stack

```mermaid
graph TB
    A[Web Terminal] --> B[FastAPI]
    B --> C{Router}
    C --> D[TurboEngine]
    C --> E[Fast Query]
    C --> F[LLM Agent]
    F --> G[Ollama + Llama 3.1]
    D --> H[(DuckDB)]
    E --> H
    F --> H
```

---

## Quick Start

### Prerequisites

- **Python 3.10+** — The server and all dependencies require Python 3.10 or later
- **Ollama** — Download from [ollama.ai](https://ollama.ai/) and make sure it's running

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/quantlens.git
cd quantlens

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Pull the Llama 3.1 model (this may take a few minutes)
ollama pull llama3.1:8b

# Start the server
python server_llm.py
```

### Access the Application

Once the server starts, you'll see:

```
🔍 QuantLens - See Through Your Data
   
   Terminal: http://127.0.0.1:8000/terminal
   API Docs: http://127.0.0.1:8000/docs
```

Open the terminal URL in your browser and start asking questions!

---

## API

QuantLens exposes a REST API that you can integrate into your own applications.

### Query Endpoints

The three query endpoints represent different trade-offs between speed and flexibility:

| Endpoint | Speed | Best For |
| -------- | ----- | -------- |
| `POST /api/v4/query` | < 10ms | Known patterns, symbol lookups, pre-computed metrics |
| `POST /api/v3/query` | 20-50ms | Auto-routing, smart engine selection |
| `POST /api/v1/query` | 1-2s | Complex questions, multi-table joins, anything unusual |

### Example Request

```bash
curl -X POST http://localhost:8000/api/v4/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Show AAPL price"}'
```

### Example Response

```json
{
  "success": true,
  "sql": "SELECT symbol, date, close FROM stock_prices WHERE symbol = 'AAPL' ORDER BY date DESC LIMIT 10",
  "data": [
    {"symbol": "AAPL", "date": "2026-01-03", "close": 198.45},
    {"symbol": "AAPL", "date": "2026-01-02", "close": 196.20}
  ],
  "insight": "AAPL closed at $198.45, up 1.15% from the previous day",
  "latency_ms": 8.2
}
```

### Trading Desk Endpoints

| Endpoint | Description |
| -------- | ----------- |
| `GET /api/v1/desk/summary` | Portfolio overview with key metrics |
| `GET /api/v1/desk/positions` | Current holdings and unrealized P&L |
| `GET /api/v1/desk/pnl` | Detailed profit & loss breakdown |
| `GET /api/v1/desk/risk` | Risk metrics: VaR, beta, exposure |

### Other Endpoints

| Endpoint | Description |
| -------- | ----------- |
| `GET /api/v4/securities` | List all available securities |
| `GET /api/realtime/prices` | Simulated live price feed |
| `GET /health` | Health check for monitoring |
| `GET /docs` | Interactive API documentation (Swagger) |

---

## Data Model

QuantLens comes with a pre-configured trading database. The schema is designed to cover common quant use cases:

| Table | Contents | Example Questions |
| ----- | -------- | ----------------- |
| stock_prices | Daily OHLCV | "Show AAPL closing prices", "What's the volume for MSFT?" |
| securities | Symbol, name, sector | "List all tech stocks", "What sector is GOOGL in?" |
| trades | Trade history | "Show my trades today", "Total shares traded" |
| positions | Current holdings | "What's my current position in AAPL?" |
| pnl_history | Daily P&L | "Show P&L for last week", "Best performing day" |
| risk_metrics | VaR, beta, Sharpe | "Which stocks have highest beta?", "Portfolio VaR" |

You can replace this with your own data by updating the DuckDB database at `data/warehouse.duckdb`.

---

## Project Structure

```
quantlens/
├── server_llm.py              # Main FastAPI server - start here
├── src/
│   ├── agents/                # LLM integration layer
│   │   ├── llm_client.py      # Ollama client wrapper
│   │   ├── nl2sql_agent.py    # Natural language to SQL conversion
│   │   └── insights_agent.py  # Generates human-readable insights
│   ├── intelligence/          # Query optimization
│   │   ├── turbo_engine.py    # Pre-computed fast queries (<10ms)
│   │   ├── schema_router.py   # Routes queries to right tables
│   │   └── fast_query_engine.py
│   ├── trading/               # Trading desk simulation
│   ├── realtime/              # Market data simulation
│   └── quant/                 # Risk metrics & indicators
├── static/
│   └── quant_terminal.html    # Web-based query interface
├── data/
│   └── warehouse.duckdb       # DuckDB database with sample data
├── config/                    # Configuration files
├── tests/                     # Test suite
└── scripts/                   # Utility scripts
```

---

## Config

```bash
export LLM_PROVIDER=ollama
export LLM_MODEL=llama3.1:8b
export LLM_BASE_URL=http://localhost:11434
```

---

## Docker

```bash
docker build -t quantlens .
docker run -p 8000:8000 quantlens
```

---

## Roadmap

Features planned or in progress:

- [ ] **More LLM providers** — Support for vLLM, OpenAI-compatible APIs, and other local inference servers
- [ ] **Query caching** — Cache frequent queries for even faster responses
- [ ] **Chart generation** — Ask for charts in natural language ("Plot AAPL vs MSFT")
- [ ] **Voice input** — Speak your queries instead of typing
- [ ] **Custom training** — Fine-tune on your organization's specific query patterns
- [ ] **Multi-database support** — Connect to PostgreSQL, MySQL, Snowflake

---

## Technology

| Component | Technology | Why |
| --------- | ---------- | --- |
| LLM | Llama 3.1 via Ollama | Free, local, no API costs, good SQL generation |
| Database | DuckDB | Fast analytics, embedded, zero configuration |
| API | FastAPI | Fast, async, automatic OpenAPI docs |
| Frontend | Vanilla HTML/JS | No build step, easy to customize |

---

## License

MIT

---

<div align="center">

*Built for quants who'd rather ask questions than write SQL.*

</div>
