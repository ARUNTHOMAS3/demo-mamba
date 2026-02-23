# ============================================================
# IDS Benchmark — Docker Image
# Supports GPU (NVIDIA CUDA) with automatic CPU fallback
# ============================================================
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.10 and essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/pip3 /usr/bin/pip \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies first (Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY configs/ configs/
COPY datasets/ datasets/
COPY models/ models/
COPY preprocess/ preprocess/
COPY scripts/ scripts/
COPY train/ train/
COPY utils/ utils/
COPY dashboard/ dashboard/
COPY evaluate.py .
COPY generate_tables.py .
COPY run_benchmark.py .
COPY kaggle_dual_gpu.py .
COPY colab_benchmark.py .
COPY streaming_eval.py .
COPY benchmark_system.py .
COPY real_bridge.py .
COPY run_experiment_pipeline.py .
COPY verify_benchmark.py .

# Create directories for data and outputs
RUN mkdir -p data/raw data/processed outputs/benchmark_results outputs/checkpoints

# Expose Streamlit dashboard port
EXPOSE 8501

# Default: run the benchmark
CMD ["python", "-u", "run_benchmark.py"]
