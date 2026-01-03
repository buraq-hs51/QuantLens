#!/bin/bash
# =============================================================================
# Quick Start Script for NL2SQL with In-house LLM
# =============================================================================
# Fast setup for testing the LLM-based NL2SQL API
#
# This script:
#   1. Installs Ollama (if not installed)
#   2. Starts Ollama server
#   3. Pulls a lightweight LLM model
#   4. Starts the NL2SQL API server
#
# Usage:
#   ./scripts/quick_start.sh
# =============================================================================

set -e

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

echo -e "${BLUE}🚀 NL2SQL Quick Start${NC}"
echo ""

# -----------------------------------------------------------------------------
# Step 1: Check/Install Ollama
# -----------------------------------------------------------------------------
echo -e "${YELLOW}Step 1: Checking Ollama...${NC}"

if command -v ollama &> /dev/null; then
    echo -e "${GREEN}✓ Ollama is installed${NC}"
else
    echo "Installing Ollama..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        curl -fsSL https://ollama.ai/install.sh | sh
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        curl -fsSL https://ollama.ai/install.sh | sh
    else
        echo -e "${RED}Unsupported OS. Please install Ollama manually: https://ollama.ai${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Ollama installed${NC}"
fi

# -----------------------------------------------------------------------------
# Step 2: Start Ollama Server
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Step 2: Starting Ollama server...${NC}"

# Check if already running
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${GREEN}✓ Ollama is already running${NC}"
else
    echo "Starting Ollama in background..."
    ollama serve > /dev/null 2>&1 &
    
    # Wait for it to start
    echo -n "Waiting for Ollama"
    for i in {1..30}; do
        if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
            echo ""
            echo -e "${GREEN}✓ Ollama is running${NC}"
            break
        fi
        echo -n "."
        sleep 1
    done
fi

# -----------------------------------------------------------------------------
# Step 3: Pull Model
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Step 3: Pulling LLM model...${NC}"

# Use a smaller, faster model for testing
MODEL="llama3.1:8b"

# Check if model exists
if ollama list 2>/dev/null | grep -q "$MODEL"; then
    echo -e "${GREEN}✓ Model $MODEL is available${NC}"
else
    echo "Pulling $MODEL (this may take 5-10 minutes on first run)..."
    ollama pull $MODEL
    echo -e "${GREEN}✓ Model downloaded${NC}"
fi

# -----------------------------------------------------------------------------
# Step 4: Setup Python Environment
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Step 4: Setting up Python environment...${NC}"

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

source venv/bin/activate
pip install --upgrade pip -q

# Install requirements
pip install -r requirements.txt -q 2>/dev/null || {
    echo "Installing minimal requirements..."
    pip install fastapi uvicorn httpx pydantic python-dotenv duckdb sentence-transformers faiss-cpu -q
}

echo -e "${GREEN}✓ Python environment ready${NC}"

# -----------------------------------------------------------------------------
# Step 5: Start API Server
# -----------------------------------------------------------------------------
echo ""
echo -e "${YELLOW}Step 5: Starting NL2SQL API server...${NC}"

# Set environment variables
export LLM_PROVIDER=ollama
export LLM_MODEL=$MODEL
export LLM_BASE_URL=http://localhost:11434
export GENERATE_INSIGHTS=true

# Check if port 8000 is in use
if lsof -Pi :8000 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo -e "${YELLOW}Port 8000 is in use. Killing existing process...${NC}"
    lsof -ti:8000 | xargs kill -9 2>/dev/null || true
    sleep 2
fi

# Start the server
echo "Starting server on http://localhost:8000..."
python server_llm.py &
SERVER_PID=$!
echo $SERVER_PID > /tmp/nl2sql-server.pid

# Wait for server to be ready
echo -n "Waiting for server"
for i in {1..30}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo ""
        echo -e "${GREEN}✓ Server is running (PID: $SERVER_PID)${NC}"
        break
    fi
    echo -n "."
    sleep 1
done

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo ""
echo -e "${BLUE}=========================================${NC}"
echo -e "${BLUE}  🎉 NL2SQL is Ready!${NC}"
echo -e "${BLUE}=========================================${NC}"
echo ""
echo -e "${GREEN}Endpoints:${NC}"
echo "  • API:          http://localhost:8000"
echo "  • Docs:         http://localhost:8000/docs"
echo "  • Health:       http://localhost:8000/health"
echo ""
echo -e "${GREEN}Test Commands:${NC}"
echo ""
echo "# Basic query:"
echo "curl -X POST http://localhost:8000/api/v1/nl2sql/query \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"question\": \"Show top 5 performing stocks this month\"}'"
echo ""
echo "# Streaming query:"
echo "curl -X POST http://localhost:8000/api/v1/nl2sql/query/stream \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"question\": \"What is the average daily volume for AAPL?\"}'"
echo ""
echo -e "${YELLOW}To stop:${NC}"
echo "  kill \$(cat /tmp/nl2sql-server.pid)"
echo ""
