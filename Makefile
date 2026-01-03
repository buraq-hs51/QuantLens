# =============================================================================
# QuantLens Makefile
# =============================================================================
# See Through Your Data - AI-powered NL2SQL for Quantitative Finance
# Usage: make <target>
# =============================================================================

.PHONY: help install install-dev test test-cov lint format type-check \
        clean docker-build docker-run docker-stop docker-logs \
        serve train demo benchmark docs

# Default target
.DEFAULT_GOAL := help

# Project settings
PROJECT_NAME := quantlens
PYTHON := python3
PIP := pip3
DOCKER_IMAGE := quantlens:latest
DOCKER_GPU_IMAGE := quantlens:gpu

# Colors for terminal output
BLUE := \033[0;34m
GREEN := \033[0;32m
YELLOW := \033[0;33m
RED := \033[0;31m
NC := \033[0m  # No Color

# =============================================================================
# Help
# =============================================================================

help:
	@echo "$(BLUE)🔍 QuantLens - Development Commands$(NC)"
	@echo ""
	@echo "$(GREEN)Setup:$(NC)"
	@echo "  install       Install production dependencies"
	@echo "  install-dev   Install development dependencies"
	@echo "  setup-env     Create virtual environment and install deps"
	@echo ""
	@echo "$(GREEN)Development:$(NC)"
	@echo "  serve         Start QuantLens server"
	@echo "  demo          Run end-to-end demo"
	@echo "  train         Run training pipeline"
	@echo ""
	@echo "$(GREEN)Testing:$(NC)"
	@echo "  test          Run unit tests"
	@echo "  test-cov      Run tests with coverage report"
	@echo "  test-int      Run integration tests"
	@echo "  benchmark     Run performance benchmarks"
	@echo ""
	@echo "$(GREEN)Code Quality:$(NC)"
	@echo "  lint          Run linters (ruff, bandit)"
	@echo "  format        Format code (black, isort)"
	@echo "  type-check    Run type checking (mypy)"
	@echo "  quality       Run all quality checks"
	@echo ""
	@echo "$(GREEN)Docker:$(NC)"
	@echo "  docker-build  Build Docker image"
	@echo "  docker-run    Run Docker container"
	@echo "  docker-stop   Stop Docker container"
	@echo "  docker-logs   View container logs"
	@echo "  docker-gpu    Build and run GPU container"
	@echo "  compose-up    Start all services with docker-compose"
	@echo "  compose-down  Stop all services"
	@echo ""
	@echo "$(GREEN)Utilities:$(NC)"
	@echo "  clean         Remove build artifacts"
	@echo "  clean-all     Remove all generated files"
	@echo "  docs          Generate documentation"

# =============================================================================
# Setup
# =============================================================================

install:
	@echo "$(BLUE)Installing production dependencies...$(NC)"
	$(PIP) install -r requirements.txt

install-dev: install
	@echo "$(BLUE)Installing development dependencies...$(NC)"
	$(PIP) install pytest pytest-cov pytest-asyncio pytest-mock
	$(PIP) install ruff black isort mypy bandit safety
	$(PIP) install pre-commit

setup-env:
	@echo "$(BLUE)Creating virtual environment...$(NC)"
	$(PYTHON) -m venv .venv
	@echo "$(GREEN)Activate with: source .venv/bin/activate$(NC)"
	@echo "$(BLUE)Then run: make install-dev$(NC)"

# =============================================================================
# Development
# =============================================================================

serve:
	@echo "$(BLUE)🔍 Starting QuantLens...$(NC)"
	LLM_PROVIDER=ollama LLM_MODEL=llama3.1:8b $(PYTHON) server_llm.py

demo:
	@echo "$(BLUE)Running end-to-end demo...$(NC)"
	$(PYTHON) scripts/demo.py

train:
	@echo "$(BLUE)Starting training pipeline...$(NC)"
	$(PYTHON) scripts/cli.py train \
		--data data/examples/trading_examples.json \
		--epochs 3 \
		--batch-size 4

# =============================================================================
# Testing
# =============================================================================

test:
	@echo "$(BLUE)Running unit tests...$(NC)"
	$(PYTHON) -m pytest tests/ -v --tb=short

test-cov:
	@echo "$(BLUE)Running tests with coverage...$(NC)"
	$(PYTHON) -m pytest tests/ \
		--cov=src \
		--cov-report=term-missing \
		--cov-report=html \
		--cov-fail-under=60 \
		-v

test-int:
	@echo "$(BLUE)Running integration tests...$(NC)"
	$(PYTHON) -m pytest tests/integration/ -v --tb=short

benchmark:
	@echo "$(BLUE)Running performance benchmarks...$(NC)"
	$(PYTHON) -m pytest tests/benchmarks/ --benchmark-only -v

# =============================================================================
# Code Quality
# =============================================================================

lint:
	@echo "$(BLUE)Running linters...$(NC)"
	ruff check src/ tests/
	bandit -r src/ -ll -x tests/

format:
	@echo "$(BLUE)Formatting code...$(NC)"
	black src/ tests/
	isort src/ tests/

type-check:
	@echo "$(BLUE)Running type checker...$(NC)"
	mypy src/ --ignore-missing-imports

quality: lint type-check
	@echo "$(GREEN)All quality checks passed!$(NC)"

pre-commit:
	@echo "$(BLUE)Installing pre-commit hooks...$(NC)"
	pre-commit install
	pre-commit run --all-files

# =============================================================================
# Docker
# =============================================================================

docker-build:
	@echo "$(BLUE)Building Docker image...$(NC)"
	docker build -t $(DOCKER_IMAGE) --target runtime .

docker-build-gpu:
	@echo "$(BLUE)Building GPU Docker image...$(NC)"
	docker build -t $(DOCKER_GPU_IMAGE) --target gpu-runtime .

docker-run:
	@echo "$(BLUE)Running Docker container...$(NC)"
	docker run -d \
		--name nl2sql-api \
		-p 8000:8000 \
		-v $(PWD)/config:/app/config:ro \
		-v $(PWD)/data:/app/data:ro \
		$(DOCKER_IMAGE)

docker-run-gpu:
	@echo "$(BLUE)Running GPU Docker container...$(NC)"
	docker run -d \
		--name nl2sql-api-gpu \
		--gpus all \
		-p 8000:8000 \
		-v $(PWD)/config:/app/config:ro \
		-v $(PWD)/data:/app/data:ro \
		$(DOCKER_GPU_IMAGE)

docker-stop:
	@echo "$(BLUE)Stopping Docker container...$(NC)"
	docker stop nl2sql-api 2>/dev/null || true
	docker rm nl2sql-api 2>/dev/null || true

docker-logs:
	@echo "$(BLUE)Viewing container logs...$(NC)"
	docker logs -f nl2sql-api

compose-up:
	@echo "$(BLUE)Starting all services...$(NC)"
	docker-compose up -d

compose-up-gpu:
	@echo "$(BLUE)Starting all services with GPU...$(NC)"
	docker-compose --profile gpu up -d

compose-down:
	@echo "$(BLUE)Stopping all services...$(NC)"
	docker-compose down

compose-logs:
	@echo "$(BLUE)Viewing all service logs...$(NC)"
	docker-compose logs -f

# =============================================================================
# Utilities
# =============================================================================

clean:
	@echo "$(BLUE)Cleaning build artifacts...$(NC)"
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage 2>/dev/null || true
	@echo "$(GREEN)Clean complete!$(NC)"

clean-all: clean
	@echo "$(BLUE)Cleaning all generated files...$(NC)"
	rm -rf .venv/ cache/ models/ logs/ 2>/dev/null || true
	rm -rf data/vector_store/ 2>/dev/null || true
	@echo "$(GREEN)Deep clean complete!$(NC)"

docs:
	@echo "$(BLUE)Generating documentation...$(NC)"
	@echo "$(YELLOW)Documentation generation not yet implemented$(NC)"

# =============================================================================
# Database
# =============================================================================

db-init:
	@echo "$(BLUE)Initializing database...$(NC)"
	PGPASSWORD=nl2sql_secret psql -h localhost -U nl2sql -d nl2sql -f scripts/init_db.sql

db-reset:
	@echo "$(BLUE)Resetting database...$(NC)"
	PGPASSWORD=nl2sql_secret psql -h localhost -U nl2sql -d nl2sql -c "DROP SCHEMA IF EXISTS trading CASCADE;"
	$(MAKE) db-init

# =============================================================================
# Release
# =============================================================================

version:
	@$(PYTHON) -c "from src import __version__; print(__version__)"

release-patch:
	@echo "$(BLUE)Creating patch release...$(NC)"
	bump2version patch

release-minor:
	@echo "$(BLUE)Creating minor release...$(NC)"
	bump2version minor

release-major:
	@echo "$(BLUE)Creating major release...$(NC)"
	bump2version major
