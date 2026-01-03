#!/bin/bash
# =============================================================================
# Build and Push Spark Docker Images
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

# Configuration
REGISTRY="${DOCKER_REGISTRY:-localhost:5000}"
SPARK_IMAGE="nl2sql-spark"
SPARK_TAG="${SPARK_TAG:-3.5.0}"

echo "=========================================="
echo "  Building NL2SQL Spark Images"
echo "=========================================="

# Build Spark image
echo "Building Spark image..."
docker build \
    -t "${REGISTRY}/${SPARK_IMAGE}:${SPARK_TAG}" \
    -t "${REGISTRY}/${SPARK_IMAGE}:latest" \
    -f "${SCRIPT_DIR}/Dockerfile.spark" \
    "${PROJECT_ROOT}"

echo ""
echo "Built images:"
echo "  - ${REGISTRY}/${SPARK_IMAGE}:${SPARK_TAG}"
echo "  - ${REGISTRY}/${SPARK_IMAGE}:latest"

# Push to registry if specified
if [ "${PUSH_IMAGES:-false}" = "true" ]; then
    echo ""
    echo "Pushing images to registry..."
    docker push "${REGISTRY}/${SPARK_IMAGE}:${SPARK_TAG}"
    docker push "${REGISTRY}/${SPARK_IMAGE}:latest"
    echo "Images pushed successfully"
fi

# Load into Kind cluster if available
if command -v kind &> /dev/null; then
    CLUSTER_NAME="${KIND_CLUSTER:-nl2sql-spark-cluster}"
    
    if kind get clusters 2>/dev/null | grep -q "^${CLUSTER_NAME}$"; then
        echo ""
        echo "Loading images into Kind cluster: ${CLUSTER_NAME}"
        kind load docker-image "${REGISTRY}/${SPARK_IMAGE}:${SPARK_TAG}" --name "${CLUSTER_NAME}"
        kind load docker-image "${REGISTRY}/${SPARK_IMAGE}:latest" --name "${CLUSTER_NAME}"
        echo "Images loaded into Kind cluster"
    fi
fi

echo ""
echo "Build complete!"
