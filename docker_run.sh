#!/usr/bin/env bash
# ============================================================
# Quick Docker build & run script for IDS Benchmark
# Usage:
#   ./docker_run.sh                   # Run full benchmark
#   ./docker_run.sh --quick           # Quick test (2 epochs)
#   ./docker_run.sh dashboard         # Start Streamlit dashboard
# ============================================================

set -e

IMAGE_NAME="ids-benchmark"

echo "=========================================="
echo "  IDS Benchmark — Docker Runner"
echo "=========================================="

# Build the image
echo "[1/2] Building Docker image..."
docker build -t "$IMAGE_NAME" .

# Run based on argument
if [ "$1" == "dashboard" ]; then
    echo "[2/2] Starting Streamlit dashboard on port 8501..."
    docker run --rm -it \
        --gpus all \
        -p 8501:8501 \
        -v "$(pwd)/outputs:/app/outputs:ro" \
        "$IMAGE_NAME" \
        python -m streamlit run dashboard/app.py --server.address 0.0.0.0
else
    echo "[2/2] Running benchmark..."
    docker run --rm -it \
        --gpus all \
        -v "$(pwd)/data/raw:/app/data/raw:ro" \
        -v "$(pwd)/data/processed:/app/data/processed" \
        -v "$(pwd)/outputs:/app/outputs" \
        "$IMAGE_NAME" \
        python -u run_benchmark.py "$@"
fi

echo ""
echo "✅ Done! Results are in ./outputs/"
