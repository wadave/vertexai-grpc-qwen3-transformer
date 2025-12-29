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
# Upload Qwen3-Omni model weights to GCS
#
# This script downloads the model from HuggingFace and uploads to GCS.
# The model is downloaded from GCS at container startup (not using GCS FUSE).
# Run this ONCE before deploying to Vertex AI.
#
# Prerequisites:
#   - HF_TOKEN environment variable set (for gated models)
#   - Sufficient local disk space (~80GB) for temporary download
#   - gsutil configured with appropriate permissions
#
# Usage:
#   ./scripts/upload_model_to_gcs.sh [GCS_BUCKET] [MODEL_ID]
#
# Example:
#   ./scripts/upload_model_to_gcs.sh gs://my-bucket/models Qwen/Qwen3-Omni-30B-A3B-Instruct

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Load .env if exists
if [[ -f "$PROJECT_ROOT/.env" ]]; then
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
fi

# Configuration
GCS_DEST="${1:-${MODEL_GCS_PATH:-}}"
MODEL_ID="${2:-${HF_MODEL_ID:-Qwen/Qwen3-Omni-30B-A3B-Instruct}}"
LOCAL_CACHE="${LOCAL_MODEL_CACHE:-/tmp/hf_model_cache}"

if [[ -z "$GCS_DEST" ]]; then
    echo "Error: GCS destination not specified."
    echo ""
    echo "Usage: $0 <GCS_PATH> [MODEL_ID]"
    echo ""
    echo "Examples:"
    echo "  $0 gs://my-bucket/models/qwen3-omni"
    echo "  $0 gs://my-bucket/models/qwen3-omni Qwen/Qwen3-Omni-30B-A3B-Instruct"
    echo ""
    echo "Or set MODEL_GCS_PATH in your .env file"
    exit 1
fi

# Validate GCS path format
if [[ ! "$GCS_DEST" =~ ^gs:// ]]; then
    echo "Error: GCS_DEST must start with gs://"
    exit 1
fi

echo "=== Upload Model to GCS ==="
echo "Model: $MODEL_ID"
echo "Destination: $GCS_DEST"
echo "Local cache: $LOCAL_CACHE"
echo ""

# Check if model already exists in GCS
echo "Checking if model already exists in GCS..."
EXISTING_FILES=$(gsutil ls "$GCS_DEST/*.safetensors" 2>/dev/null | wc -l || echo "0")
if [[ "$EXISTING_FILES" -gt 0 ]]; then
    echo ""
    echo "Model already exists in GCS! Found $EXISTING_FILES safetensor files."
    gsutil ls -l "$GCS_DEST/" | head -10
    echo "..."
    echo ""
    read -p "Skip download and use existing files? [Y/n] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Nn]$ ]]; then
        echo "Using existing model in GCS. Skipping download."
        echo ""
        echo "=== Model Ready ==="
        echo "Model path: $GCS_DEST"
        echo ""
        echo "Ensure your .env has:"
        echo "  MODEL_GCS_PATH=$GCS_DEST"
        echo "  MODEL_LOCAL_PATH=/gcs/$(echo $GCS_DEST | sed 's|gs://||')"
        exit 0
    fi
    echo "Re-downloading model..."
fi

# Check for HF token
if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "Warning: HF_TOKEN not set. This may fail for gated models."
    echo "Set HF_TOKEN in .env or environment."
    read -p "Continue anyway? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Create local cache directory
mkdir -p "$LOCAL_CACHE"

# Step 1: Download model from HuggingFace
echo "Step 1: Downloading model from HuggingFace..."
echo "  This may take a while for large models (~75GB for Qwen3-Omni-30B)"
echo ""

# Use huggingface-cli for efficient downloading
if command -v huggingface-cli &> /dev/null; then
    huggingface-cli download "$MODEL_ID" \
        --local-dir "$LOCAL_CACHE/$MODEL_ID" \
        --local-dir-use-symlinks False \
        ${HF_TOKEN:+--token "$HF_TOKEN"}
else
    # Fallback to Python
    python3 -c "
from huggingface_hub import snapshot_download
import os

snapshot_download(
    '$MODEL_ID',
    local_dir='$LOCAL_CACHE/$MODEL_ID',
    local_dir_use_symlinks=False,
    token=os.getenv('HF_TOKEN'),
)
print('Download complete!')
"
fi

echo ""
echo "Step 2: Uploading to GCS..."
echo "  Using parallel composite uploads for speed..."
echo ""

# Upload to GCS with parallel composite uploads
# -m: parallel uploads
# -o: enable parallel composite uploads for large files
gsutil -m -o GSUtil:parallel_composite_upload_threshold=150M \
    cp -r "$LOCAL_CACHE/$MODEL_ID"/* "$GCS_DEST/"

echo ""
echo "Step 3: Verifying upload..."
gsutil ls -l "$GCS_DEST/" | head -20
echo "..."

# Calculate total size
TOTAL_SIZE=$(gsutil du -s "$GCS_DEST" | awk '{print $1}')
TOTAL_GB=$(echo "scale=2; $TOTAL_SIZE / 1024 / 1024 / 1024" | bc)
echo ""
echo "Total size: ${TOTAL_GB}GB"

echo ""
echo "=== Upload Complete ==="
echo ""
echo "Model uploaded to: $GCS_DEST"
echo ""
echo "Next steps:"
echo "1. Update your .env file:"
echo "   MODEL_GCS_PATH=$GCS_DEST"
echo ""
echo "2. Deploy with GCS Fuse mounting:"
echo "   ./scripts/deploy.sh"
echo ""
echo "Optional: Clean up local cache to free disk space:"
echo "   rm -rf $LOCAL_CACHE"
