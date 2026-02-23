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
COPY utils/ utils/
COPY evaluate.py .
COPY generate_tables.py .
COPY run_benchmark.py .

# Create directories for data and outputs
RUN mkdir -p data/raw data/processed outputs/benchmark_results outputs/checkpoints

# Default: run the benchmark
CMD ["python", "-u", "run_benchmark.py"]
