#!/bin/bash

# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Run the Qwen3-Omni gRPC server locally for development/testing
#
# Usage: ./scripts/run_local.sh [--cpu] [--mock]
#
# Configuration is loaded from .env file.
#
# Options:
#   --cpu   Run on CPU instead of GPU
#   --mock  Run in mock mode (no model loading, tests gRPC infrastructure)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Load .env file if it exists
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
fi

# Default settings from .env or fallback
DEVICE="${DEVICE:-cuda}"
GRPC_PORT="${AIP_GRPC_PORT:-${GRPC_PORT:-9000}}"
HEALTH_PORT="${HEALTH_PORT:-8080}"
MOCK_MODE=""

# Parse arguments
for arg in "$@"; do
    case $arg in
        --cpu)
            DEVICE="cpu"
            shift
            ;;
        --mock)
            MOCK_MODE="1"
            shift
            ;;
        *)
            ;;
    esac
done

echo "=== Qwen3-Omni gRPC Server (Local) ==="
echo "Device: $DEVICE"
echo "gRPC Port: $GRPC_PORT"
echo "Health Port: $HEALTH_PORT"
if [[ -n "${VLLM_TENSOR_PARALLEL_SIZE:-}" ]]; then
    echo "Tensor Parallel: $VLLM_TENSOR_PARALLEL_SIZE"
fi
echo ""

# Set environment for mock mode
if [[ -n "$MOCK_MODE" ]]; then
    echo "Running in MOCK mode (no model loading)"
    export MOCK_INFERENCE=1
fi

# PyTorch tensor parallelism settings from .env (for multi-GPU)
export VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-1}"
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
export VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-28672}"
export VLLM_USE_V1=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Fix for NCCL error: "unhandled system error"
# This disables InfiniBand which is usually not available on local/VM setups
export NCCL_IB_DISABLE=1
# Disable shared memory for NCCL to avoid /dev/shm limits
export NCCL_SHM_DISABLE=1
# Set the correct network interface
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
# Enable warning logs for NCCL
export NCCL_DEBUG=WARN

cd "$PROJECT_ROOT"

# Run the server using uv
uv run python -m src.server.grpc_server \
    --grpc-port "$GRPC_PORT" \
    --health-port "$HEALTH_PORT" \
    --device "$DEVICE" \
    --dtype "float32"
