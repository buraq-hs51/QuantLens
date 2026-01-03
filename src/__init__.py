"""
🔍 QuantLens - See Through Your Data

AI-powered Natural Language to SQL for Quantitative Finance.
Ask questions in plain English, get instant insights from your trading data.

Usage:
    # Start the server
    LLM_PROVIDER=ollama LLM_MODEL=llama3.1:8b python server_llm.py
    
    # Access the terminal
    http://localhost:8000/terminal

Key Modules:
    - agents: LLM client, NL2SQL agent, insights agent
    - intelligence: TurboEngine, schema router, fast query engine
    - trading: Trading desk simulation
    - realtime: Market data simulator
    - quant: Technical indicators, risk metrics
"""

__version__ = "2.0.0"
__author__ = "Shadaab Ahmed"

__all__ = [
    "__version__",
    "__author__",
]