# =============================================================================
# InHouse-NL2SQL Production Dockerfile
# =============================================================================
# Multi-stage build for minimal production image
# Optimized for ML/LLM workloads with GPU support
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: Builder - Install dependencies and build wheels
# -----------------------------------------------------------------------------
FROM python:3.11-slim as builder

# Set build arguments
ARG DEBIAN_FRONTEND=noninteractive

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip and install wheel
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Copy requirements first for better caching
COPY requirements.txt /tmp/requirements.txt

# Install Python dependencies
# Note: For GPU support, install torch with CUDA separately
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# -----------------------------------------------------------------------------
# Stage 2: Runtime - Minimal production image
# -----------------------------------------------------------------------------
FROM python:3.11-slim as runtime

# Labels for container registry
LABEL maintainer="NL2SQL Team"
LABEL version="0.1.0"
LABEL description="Production-grade Natural Language to SQL generation system"

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/app \
    APP_USER=nl2sql \
    APP_GROUP=nl2sql

# Create non-root user for security
RUN groupadd --gid 1000 ${APP_GROUP} \
    && useradd --uid 1000 --gid ${APP_GROUP} --shell /bin/bash --create-home ${APP_USER}

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=${APP_USER}:${APP_GROUP} src/ /app/src/
COPY --chown=${APP_USER}:${APP_GROUP} config/ /app/config/
COPY --chown=${APP_USER}:${APP_GROUP} data/ /app/data/
COPY --chown=${APP_USER}:${APP_GROUP} scripts/ /app/scripts/
COPY --chown=${APP_USER}:${APP_GROUP} server.py /app/server.py
COPY --chown=${APP_USER}:${APP_GROUP} server_llm.py /app/server_llm.py

# Create directories for runtime data
RUN mkdir -p /app/cache /app/models /app/logs \
    && chown -R ${APP_USER}:${APP_GROUP} /app

# Switch to non-root user
USER ${APP_USER}

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - run the LLM-based API server
# Set SERVER_TYPE=basic for keyword-based server, or llm for LLM-based server
ENV SERVER_TYPE=llm
CMD ["sh", "-c", "if [ \"$SERVER_TYPE\" = 'llm' ]; then python server_llm.py; else python server.py; fi"]

# -----------------------------------------------------------------------------
# Stage 3: GPU Runtime - For inference with GPU acceleration
# -----------------------------------------------------------------------------
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 as gpu-runtime

# Labels
LABEL maintainer="NL2SQL Team"
LABEL version="0.1.0-gpu"
LABEL description="GPU-accelerated NL2SQL inference server"

# Environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HOME=/app \
    APP_USER=nl2sql \
    APP_GROUP=nl2sql \
    CUDA_VISIBLE_DEVICES=0

# Install Python and dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    libgomp1 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

# Create non-root user
RUN groupadd --gid 1000 ${APP_GROUP} \
    && useradd --uid 1000 --gid ${APP_GROUP} --shell /bin/bash --create-home ${APP_USER}

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Set working directory
WORKDIR /app

# Copy requirements and install with CUDA support
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121 \
    && pip install --no-cache-dir -r /tmp/requirements.txt

# Copy application code
COPY --chown=${APP_USER}:${APP_GROUP} src/ /app/src/
COPY --chown=${APP_USER}:${APP_GROUP} config/ /app/config/
COPY --chown=${APP_USER}:${APP_GROUP} data/ /app/data/
COPY --chown=${APP_USER}:${APP_GROUP} scripts/ /app/scripts/

# Create runtime directories
RUN mkdir -p /app/cache /app/models /app/logs \
    && chown -R ${APP_USER}:${APP_GROUP} /app

# Switch to non-root user
USER ${APP_USER}

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["python", "-m", "uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
