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
# End-to-end Deployment script for Qwen 3 gRPC Server on Vertex AI
#
# Usage: ./scripts/deploy.sh [OPTIONS]
#
# Options:
#   --skip-build    Skip container build (use existing image)
#   --no-cache      Disable build cache (force fresh dependencies)
#   --detach        Run deployment in background and exit
#
# Uses official qwenllm/qwen3-omni Docker image as base
#
# Configuration is loaded from .env file. Override with environment variables.
#
# This script:
# 1. Creates Artifact Registry repository (if not exists)
# 2. Builds and pushes container using Cloud Build (unless --skip-build)
# 3. Uploads the model to Vertex AI with startup probe configuration
# 4. Creates/updates the endpoint
# 5. Undeploys any existing models from the endpoint
# 6. Deploys the new model to the endpoint
# 7. Waits for deployment completion (unless --detach)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Activate project's virtual environment if it exists
if [[ -f "$PROJECT_ROOT/.venv/bin/activate" ]]; then
    echo "Activating project virtual environment..."
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

# Load .env file if it exists
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    echo "Loading configuration from .env..."
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
fi

# Configuration (from .env or defaults)
PROJECT_ID="${PROJECT_ID:-${GOOGLE_CLOUD_PROJECT:-}}"
REGION="${REGION:-us-east5}"
ENDPOINT_NAME="${ENDPOINT_NAME:-qwen-grpc-endpoint}"
MODEL_NAME="${MODEL_NAME:-qwen3-omni-30b-grpc}"
IMAGE_REPO="${IMAGE_REPO:-qwen-serving}"
IMAGE_NAME="qwen3-grpc-audio-server"
IMAGE_TAG="${IMAGE_TAG:-latest}"
MACHINE_TYPE="${MACHINE_TYPE:-a3-megagpu-8g}"
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-NVIDIA_H100_MEGA_80GB}"
ACCELERATOR_COUNT="${ACCELERATOR_COUNT:-8}"
AIP_HTTP_PORT="${AIP_HTTP_PORT:-8080}"
AIP_GRPC_PORT="${AIP_GRPC_PORT:-9000}"
MODEL_GCS_PATH="${MODEL_GCS_PATH:-}"
DETACH_MODE=false
SKIP_BUILD=false
NO_CACHE=false
MODEL_NUM_ARG=""
ENDPOINT_NUM_ARG=""

# Parse arguments
for arg in "$@"; do
    case $arg in
        --detach)
        DETACH_MODE=true
        shift
        ;;
        --skip-build)
        SKIP_BUILD=true
        shift
        ;;
        --no-cache)
        NO_CACHE=true
        shift
        ;;
        --model-id)
        MODEL_NUM_ARG="$2"
        shift 2
        ;;
        --endpoint-id)
        ENDPOINT_NUM_ARG="$2"
        shift 2
        ;;
    esac
done

# Validate inputs
if [[ -z "$PROJECT_ID" ]]; then
    echo "Error: PROJECT_ID is required"
    echo "Set PROJECT_ID in .env or as environment variable"
    exit 1
fi

echo "=== qwen 3 gRPC Server Deployment ==="
echo "Project: $PROJECT_ID"
echo "Region: $REGION"
echo "Endpoint: $ENDPOINT_NAME"
echo "Model: $MODEL_NAME"
echo "Machine: $MACHINE_TYPE + $ACCELERATOR_COUNT x $ACCELERATOR_TYPE"
if [[ -n "$MODEL_GCS_PATH" ]]; then
    echo "Model Path: $MODEL_GCS_PATH - will be downloaded from GCS"
else
    echo "Model Path: HuggingFace download"
fi
if [[ "$DETACH_MODE" == "true" ]]; then
    echo "Mode: Detached - will exit after triggering deployment"
fi
echo ""


# Full image path
IMAGE_PATH="${REGION}-docker.pkg.dev/${PROJECT_ID}/${IMAGE_REPO}/${IMAGE_NAME}:${IMAGE_TAG}"

# Step 1: Create Artifact Registry repository (if not exists)
echo "Step 1: Ensuring Artifact Registry repository exists..."
gcloud artifacts repositories describe "$IMAGE_REPO" \
    --project="$PROJECT_ID" \
    --location="$REGION" 2>/dev/null || \
gcloud artifacts repositories create "$IMAGE_REPO" \
    --project="$PROJECT_ID" \
    --location="$REGION" \
    --repository-format=docker \
    --description="qwen 3 serving containers"

# Step 2: Build and push container using Cloud Build
if [[ "$SKIP_BUILD" == "true" ]]; then
    echo "Step 2: Skipping build - --skip-build specified..."
    echo "  Using existing image: ${IMAGE_PATH}"
else
    echo "Step 2: Building and pushing container with Cloud Build..."
    echo "  Cloud Build has more resources and pushes directly to Artifact Registry"

    # Create substitutions for build args
    SUBSTITUTIONS="_IMAGE_PATH=${IMAGE_PATH}"
    if [[ -n "${HF_TOKEN:-}" ]]; then
        echo "  with HF_TOKEN for model authentication"
        SUBSTITUTIONS="${SUBSTITUTIONS},_HF_TOKEN=${HF_TOKEN}"
    fi

    # Handle fresh build flag via substitution
    if [[ "$NO_CACHE" == "true" ]]; then
        echo "  Disabling build cache to force fresh installation of dependencies"
        SUBSTITUTIONS="${SUBSTITUTIONS},_CACHE_FLAG=--no-cache"
    else
        SUBSTITUTIONS="${SUBSTITUTIONS},_CACHE_FLAG="
    fi

    echo "  Using official qwenllm/qwen3-omni Docker image as base"
    BUILD_TIMEOUT="3600s"  # 60 minutes

    # Build command
    BUILD_CMD=(
        gcloud builds submit "$PROJECT_ROOT"
        --project="$PROJECT_ID"
        --region="$REGION"
        --timeout="$BUILD_TIMEOUT"
        --machine-type=e2-highcpu-32
        --substitutions="${SUBSTITUTIONS}"
        --config="$PROJECT_ROOT/cloudbuild.yaml"
    )

    # Execute build
    "${BUILD_CMD[@]}"

    echo "  Container built and pushed to: ${IMAGE_PATH}"
fi

if [[ -n "$MODEL_NUM_ARG" ]]; then
    echo "Using provided Model ID: $MODEL_NUM_ARG (skipping upload)"
    MODEL_ID="$MODEL_NUM_ARG"
else
    # Step 3: Upload model to Vertex AI
echo "Step 3: Uploading new model version to Vertex AI..."

# Always upload a new model to ensure latest code/image is used
# We append a timestamp to the display name or just allow duplicate display names (Vertex handles this by ID)
# To keep it clean, we'll use the same display name, but capture the specific new ID.

# Build upload command with optional artifact-uri for GCS model storage
# When artifact-uri is set, Vertex AI mounts the GCS path at AIP_STORAGE_URI
# Startup probe configuration for large models that take time to load
# The 30B Qwen model can take 15-20 minutes to download from GCS and load into GPU
# Health check server starts BEFORE model loading, so probe passes immediately
# This allows container to start and load model in background
UPLOAD_ARGS=(
    --project="$PROJECT_ID"
    --region="$REGION"
    --display-name="$MODEL_NAME"
    --container-image-uri="${IMAGE_PATH}"
    --container-ports="$AIP_HTTP_PORT"
    --container-grpc-ports="$AIP_GRPC_PORT"
    --container-health-route="/health"
    --container-env-vars="PROJECT_ID=${PROJECT_ID},REGION=${REGION},VLLM_TENSOR_PARALLEL_SIZE=${VLLM_TENSOR_PARALLEL_SIZE:-1},VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.90},VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-28672}"
    # CRITICAL: Extended startup probe for large model loading
    # - timeout=120s: Allow 2 min per health check (model loading is resource intensive)
    # - period=60s: Check every minute (less overhead during startup)
    --container-startup-probe-exec="curl,-f,http://localhost:8080/health"
    --container-startup-probe-timeout-seconds=120
    --container-startup-probe-period-seconds=60
)

# Add artifact-uri if GCS path is configured
# This makes model weights available at AIP_STORAGE_URI in the container
if [[ -n "$MODEL_GCS_PATH" ]]; then
    echo "Using artifact-uri for model storage: $MODEL_GCS_PATH"
    echo "  Model will be available at AIP_STORAGE_URI in container"
    UPLOAD_ARGS+=(--artifact-uri="$MODEL_GCS_PATH")
fi

# Upload and capture the full output to parse the model name
# We use an if statement to prevent set -e from exiting the script if the command fails,
# allowing us to print the error message.
if UPLOAD_OUTPUT=$(gcloud ai models upload "${UPLOAD_ARGS[@]}" 2>&1); then
    echo "$UPLOAD_OUTPUT"
else
    echo "Error: Model upload failed."
    echo "$UPLOAD_OUTPUT"
    exit 1
fi

# Extract model ID from the output (format: projects/.../models/MODEL_ID)
# Using grep -E for portability instead of grep -oP
# We add "|| true" to prevent the script from exiting if grep finds no match (due to set -e and pipefail)
MODEL_ID=$(echo "$UPLOAD_OUTPUT" | grep -oE 'models/[0-9]+' | head -n1 | sed 's/models\///' || true)

# If that didn't work, try to get the most recently uploaded model with this display name
if [[ -z "$MODEL_ID" ]]; then
    echo "Could not parse model ID from upload output, fetching latest model..."
    # Small delay to ensure model is indexed
    sleep 2
    # Capture the full resource name first to avoid pipe errors
    LATEST_MODEL_RESOURCE=$(gcloud ai models list \
        --project="$PROJECT_ID" \
        --region="$REGION" \
        --filter="displayName=${MODEL_NAME}" \
        --sort-by="~createTime" \
        --limit=1 \
        --format="value(name)" 2>/dev/null || true)

    if [[ -n "$LATEST_MODEL_RESOURCE" ]]; then
        MODEL_ID=$(basename "$LATEST_MODEL_RESOURCE")
    fi
fi

echo "Extracted MODEL_ID: $MODEL_ID"

if [[ -z "$MODEL_ID" ]]; then
    echo "Error: Failed to extract Model ID."
    echo "Please check if the model upload was successful in the Cloud Console."
    exit 1
fi
fi # End of Model ID check

if [[ -n "$ENDPOINT_NUM_ARG" ]]; then
    echo "Using provided Endpoint ID: $ENDPOINT_NUM_ARG (skipping endpoint check/create)"
    ENDPOINT_ID="$ENDPOINT_NUM_ARG"
else
    # Step 4: Create endpoint (if not exists)
echo "Step 4: Ensuring endpoint exists..."

ENDPOINT_ID=$(gcloud ai endpoints list \
    --project="$PROJECT_ID" \
    --region="$REGION" \
    --filter="displayName=${ENDPOINT_NAME}" \
    --format="value(name)" 2>/dev/null | head -n1) || true

if [[ -z "$ENDPOINT_ID" ]]; then
    echo "Creating new endpoint..."
    gcloud ai endpoints create \
        --project="$PROJECT_ID" \
        --region="$REGION" \
        --display-name="$ENDPOINT_NAME"

    ENDPOINT_ID=$(gcloud ai endpoints list \
        --project="$PROJECT_ID" \
        --region="$REGION" \
        --filter="displayName=${ENDPOINT_NAME}" \
        --format="value(name)" | head -n1)
fi
fi # End of Endpoint ID check

echo "Endpoint ID: $ENDPOINT_ID"

# Step 5: Undeploy any existing models from endpoint
echo "Step 5: Checking for existing deployed models..."

ENDPOINT_NUM=$(basename "$ENDPOINT_ID")
MODEL_NUM=$(basename "$MODEL_ID")

# Get list of currently deployed models on this endpoint
DEPLOYED_MODELS=$(gcloud ai endpoints describe "$ENDPOINT_NUM" \
    --project="$PROJECT_ID" \
    --region="$REGION" \
    --format="value(deployedModels[].id)" 2>/dev/null || true)

if [[ -n "$DEPLOYED_MODELS" ]]; then
    echo "  Found deployed models: $DEPLOYED_MODELS"
    echo "  Undeploying existing models to avoid conflicts..."

    for DEPLOYED_MODEL_ID in $DEPLOYED_MODELS; do
        echo "  Undeploying model $DEPLOYED_MODEL_ID..."
        gcloud ai endpoints undeploy-model "$ENDPOINT_NUM" \
            --project="$PROJECT_ID" \
            --region="$REGION" \
            --deployed-model-id="$DEPLOYED_MODEL_ID" \
            --quiet || echo "  Warning: Failed to undeploy $DEPLOYED_MODEL_ID - it may already be undeployed"
    done
    echo "  Existing models undeployed."
else
    echo "  No existing models deployed on endpoint."
fi

# Step 6: Deploy model to endpoint
echo "Step 6: Deploying model to endpoint..."

if [[ -z "$ENDPOINT_NUM" || "$ENDPOINT_NUM" == "." ]]; then
    echo "Error: Failed to extract Endpoint ID."
    exit 1
fi

if [[ -z "$MODEL_NUM" || "$MODEL_NUM" == "." ]]; then
    echo "Error: Failed to extract Model ID."
    exit 1
fi

echo "Deploying model $MODEL_NUM to endpoint $ENDPOINT_NUM..."

# Map accelerator type format (gcloud expects lowercase with hyphens)
case "$ACCELERATOR_TYPE" in
    NVIDIA_L4|nvidia_l4)
        ACCELERATOR="nvidia-l4"
        ;;
    NVIDIA_T4|nvidia_t4|NVIDIA_TESLA_T4)
        ACCELERATOR="nvidia-tesla-t4"
        ;;
    NVIDIA_TESLA_A100|nvidia_tesla_a100|nvidia-a100)
        ACCELERATOR="nvidia-tesla-a100"
        ;;
    NVIDIA_A100_80GB|nvidia_a100_80gb)
        ACCELERATOR="nvidia-a100-80gb"
        ;;
    NVIDIA_H100_80GB|nvidia_h100_80gb)
        ACCELERATOR="nvidia-h100-80gb"
        ;;
    NVIDIA_H100_MEGA_80GB|nvidia_h100_mega_80gb)
        ACCELERATOR="nvidia-h100-mega-80gb"
        ;;
    *)
        # Use as-is (should already be in correct format like nvidia-l4)
        ACCELERATOR="$ACCELERATOR_TYPE"
        ;;
esac

# Use custom Python script for deployment
# The Python SDK deploy() with sync=True blocks until completion
echo "Installing client dependencies for deployment script..."
pip install --quiet google-cloud-aiplatform google-auth 2>/dev/null || \
    uv pip install --quiet google-cloud-aiplatform google-auth

# Note: Boot disk size is NOT configurable for Vertex AI Prediction endpoints
# The default is 100GB. Large models are downloaded from GCS at container startup.
#
# Note: Shared memory (/dev/shm) cannot be increased via gcloud for prediction endpoints.
# NCCL is configured in Dockerfile to use socket transport only (NCCL_P2P_DISABLE=1,
# NCCL_SHM_DISABLE=1) to avoid shared memory exhaustion.

# Use gcloud for deployment
DEPLOY_CMD=(
    gcloud ai endpoints deploy-model "$ENDPOINT_NUM"
    --project="$PROJECT_ID"
    --region="$REGION"
    --model="$MODEL_NUM"
    --display-name="$MODEL_NAME"
    --machine-type="$MACHINE_TYPE"
    --accelerator="type=${ACCELERATOR},count=${ACCELERATOR_COUNT}"
    --min-replica-count=1
    --max-replica-count=1
)

if [[ "$DETACH_MODE" == "true" ]]; then
    LOG_FILE="$PROJECT_ROOT/deploy.log"
    echo "Running in detached mode. Output redirected to: $LOG_FILE"
    echo "This may take 30-60 minutes..."
    echo ""

    nohup "${DEPLOY_CMD[@]}" >> "$LOG_FILE" 2>&1 &

    echo "Deployment triggered in background - PID: $!"
    echo "Monitor progress with:"
    echo "  tail -f $LOG_FILE"
    echo ""
    echo "Or check endpoint status in Cloud Console."
    exit 0
else
    echo "Starting deployment - sync mode - will wait for completion..."
    echo "This may take 30-60 minutes."
    echo ""

    # Run gcloud deploy synchronously
    "${DEPLOY_CMD[@]}"

    DEPLOY_EXIT_CODE=$?
    if [[ $DEPLOY_EXIT_CODE -ne 0 ]]; then
        echo "Error: Deployment failed with exit code $DEPLOY_EXIT_CODE"
        exit 1
    fi
    echo ""
fi

echo "=== Deployment Complete ==="
echo "Endpoint: $ENDPOINT_ID"
echo ""
echo "To test the endpoint, first install client dependencies:"
echo "  uv pip install -e '.[client]'"
echo ""
echo "Then run the client:"
echo "  uv run python -m src.client.streaming_client \\"
echo "    --endpoint $ENDPOINT_NUM \\"
echo "    --prompt 'Hello, how are you?'"
