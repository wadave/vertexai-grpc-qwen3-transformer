# Dockerfile for Qwen3-Omni gRPC Streaming Inference Container
# Uses PyTorch CUDA base image with Hugging Face Transformers
# Optimized for Vertex AI StreamDirectRawPredict deployment with audio output
#
# Build with HF token for model download:
#   docker build --build-arg HF_TOKEN=$HF_TOKEN -t qwen-omni-grpc .

FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# Switch to root for installations
USER root

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies (ffmpeg for audio, Google Cloud SDK, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    git \
    curl \
    apt-transport-https \
    ca-certificates \
    gnupg \
    && echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | \
    tee -a /etc/apt/sources.list.d/google-cloud-sdk.list && \
    curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | \
    gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg && \
    apt-get update && apt-get install -y google-cloud-cli \
    && rm -rf /var/lib/apt/lists/*

# Install Hugging Face Transformers from GitHub (for Qwen3-Omni audio support)
# and other ML dependencies - Updated to force rebuild
RUN pip install --no-cache-dir --upgrade \
    git+https://github.com/huggingface/transformers.git \
    accelerate \
    qwen-omni-utils \
    sentencepiece>=0.2.0 \
    huggingface-hub>=0.24.0 \
    safetensors>=0.4.0 \
    av \
    networkx

# Install audio processing dependencies
RUN pip install --no-cache-dir \
    soundfile>=0.12.0 \
    librosa>=0.10.0 \
    scipy>=1.10.0

# Install Flash Attention 2 (optional but highly recommended for performance)
RUN pip install --no-cache-dir flash-attn>=2.6.0 --no-build-isolation || \
    echo "Flash Attention install failed - continuing without it (will use slower attention)"

# Install gRPC server dependencies
RUN pip install --no-cache-dir \
    grpcio>=1.60.0 \
    grpcio-tools>=1.60.0 \
    grpcio-health-checking>=1.60.0 \
    protobuf>=4.25.0 \
    python-dotenv>=1.0.0 \
    pydantic>=2.5.0 \
    gcsfs>=2024.2.0 \
    google-cloud-storage>=2.14.0

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml README.md /app/
COPY src/ /app/src/
COPY protos/ /app/protos/

# Install the project (without dependencies since base image has them)
RUN pip install --no-cache-dir --no-deps -e .

# Generate protobuf code to shared proto directory
RUN mkdir -p /app/src/proto && \
    python -m grpc_tools.protoc \
    -I./protos \
    --python_out=./src/proto \
    --grpc_python_out=./src/proto \
    ./protos/prediction_service.proto

# Fix imports in generated files
RUN sed -i 's/^import prediction_service_pb2/from . import prediction_service_pb2/' \
    /app/src/proto/prediction_service_pb2_grpc.py

# HuggingFace token for model download (build arg)
ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}
ENV HF_HOME=/app/.cache/huggingface

# Create cache directories
RUN mkdir -p /app/.cache/huggingface /app/models

# Expose ports
# 8080: HTTP health check (required by Vertex AI)
# 9000: gRPC server for predictions
EXPOSE 8080 9000

# Health check for container orchestration
# CRITICAL: Extended timeouts for large model loading from GCS
# - start-period=1800s (30 min): Model download from GCS + GPU loading for Qwen3-Omni 30B (~65GB)
# - interval=60s: Check less frequently during startup to reduce overhead
# - timeout=60s: Allow more time for health endpoint response during heavy model operations
# - retries=10: More retries before declaring container unhealthy
HEALTHCHECK --interval=60s --timeout=60s --start-period=1800s --retries=10 \
    CMD curl -f http://localhost:8080/health || exit 1

# Environment variables for Vertex AI with Transformers
ENV GRPC_PORT=9000 \
    HEALTH_PORT=8080 \
    DEVICE=cuda \
    DTYPE=bfloat16 \
    TRANSFORMERS_CACHE=/app/.cache/transformers \
    HF_HOME=/app/.cache/huggingface \
    ATTN_IMPLEMENTATION=flash_attention_2 \
    ENABLE_AUDIO_OUTPUT=true \
    DEFAULT_SAMPLE_RATE=24000 \
    DEVICE_MAP=auto \
    TORCH_COMPILE=false \
    OMP_NUM_THREADS=1 \
    CUDA_DEVICE_MAX_CONNECTIONS=1 \
    NCCL_P2P_DISABLE=1 \
    NCCL_SHM_DISABLE=1

# Entry point
ENTRYPOINT ["python", "-m", "src.server.grpc_server"]

# Default arguments (can be overridden)
CMD ["--grpc-port", "9000", "--health-port", "8080", "--device", "cuda", "--dtype", "bfloat16"]
