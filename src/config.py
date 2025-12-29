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
# Author: Dave Wang

"""
Configuration management for Qwen3-Omni gRPC Server.

This module loads configuration from environment variables and .env files,
providing centralized access to all server and deployment settings.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load .env file from project root
_project_root = Path(__file__).parent.parent
_env_file = _project_root / ".env"
if _env_file.exists():
    load_dotenv(_env_file)


@dataclass
class GoogleCloudConfig:
    """Google Cloud configuration.

    Note: Vertex AI automatically sets CLOUD_ML_PROJECT_ID (project number)
    in prediction containers. We check for it as a fallback.
    """

    project_id: str = field(
        default_factory=lambda: os.getenv(
            "PROJECT_ID", os.getenv("GOOGLE_CLOUD_PROJECT", os.getenv("CLOUD_ML_PROJECT_ID", ""))
        )
    )
    region: str = field(
        default_factory=lambda: os.getenv(
            "REGION", os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        )
    )
    service_account_email: Optional[str] = field(
        default_factory=lambda: os.getenv("SERVICE_ACCOUNT_EMAIL")
    )


@dataclass
class ModelConfig:
    """Model configuration."""

    model_name: str = field(default_factory=lambda: os.getenv("MODEL_NAME", "qwen3-omni-30b-grpc"))
    model_gcs_path: Optional[str] = field(default_factory=lambda: os.getenv("MODEL_GCS_PATH"))
    # Local path for model weights (for local development)
    # Priority order for resolution:
    # 1. AIP_STORAGE_URI - Set by Vertex AI when artifact-uri is used during model upload
    # 2. MODEL_LOCAL_PATH - Manual override (for local dev)
    model_local_path: Optional[str] = field(default_factory=lambda: os.getenv("MODEL_LOCAL_PATH"))
    # Vertex AI sets AIP_STORAGE_URI when model is uploaded with --artifact-uri
    # This points to where the model artifacts are mounted in the container
    aip_storage_uri: Optional[str] = field(default_factory=lambda: os.getenv("AIP_STORAGE_URI"))
    hf_model_id: str = field(
        default_factory=lambda: os.getenv("HF_MODEL_ID", "Qwen/Qwen3-Omni-30B-A3B-Instruct")
    )
    hf_token: Optional[str] = field(default_factory=lambda: os.getenv("HF_TOKEN"))

    def get_model_path(self) -> str:
        """Get the model path, with priority for Vertex AI artifact storage.

        Priority:
        1. AIP_STORAGE_URI - Vertex AI artifact storage (set when using --artifact-uri)
           - If gs:// URI: Download to local disk then load
           - If local path: Use if exists
        2. MODEL_LOCAL_PATH - Manual local path (for local dev)
        3. HF_MODEL_ID - Download from HuggingFace (fallback)

        Note: AIP_STORAGE_URI is automatically set by Vertex AI Prediction when
        the model is uploaded with --artifact-uri pointing to GCS.
        """
        import logging

        logger = logging.getLogger(__name__)

        # Priority 1: Vertex AI artifact storage (production on Vertex AI Prediction)
        if self.aip_storage_uri:
            # Vertex AI sets AIP_STORAGE_URI to "gs://bucket/path" when using --artifact-uri
            # We download the model from GCS to local disk
            if self.aip_storage_uri.startswith("gs://"):
                logger.info(f"Using AIP_STORAGE_URI GCS path: {self.aip_storage_uri}")
                logger.info("  (Will download from GCS to local disk)")
                return self.aip_storage_uri

            # If it's already a local path
            aip_path = Path(self.aip_storage_uri)
            if aip_path.exists():
                return self.aip_storage_uri

            # Log but don't fail - might be set but not mounted yet
            logger.info(f"AIP_STORAGE_URI set to {self.aip_storage_uri} but path not found yet")

        # Priority 2: Manual local path
        if self.model_local_path:
            local_path = Path(self.model_local_path)
            if local_path.exists():
                return self.model_local_path

        # Priority 3: HuggingFace model ID (will download)
        return self.hf_model_id


@dataclass
class ServerConfig:
    """Server configuration."""

    grpc_port: int = field(
        default_factory=lambda: int(os.getenv("AIP_GRPC_PORT", os.getenv("GRPC_PORT", "9000")))
    )
    # Health port defaults to 8080 for Vertex AI compatibility (health check on HTTP port)
    health_port: int = field(
        default_factory=lambda: int(os.getenv("HEALTH_PORT", os.getenv("AIP_HTTP_PORT", "8080")))
    )
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cuda"))
    dtype: str = field(default_factory=lambda: os.getenv("DTYPE", "bfloat16"))
    max_workers: int = field(default_factory=lambda: int(os.getenv("MAX_WORKERS", "10")))


@dataclass
class DeploymentConfig:
    """Vertex AI deployment configuration."""

    endpoint_name: str = field(
        default_factory=lambda: os.getenv("ENDPOINT_NAME", "gemma-grpc-endpoint")
    )
    machine_type: str = field(default_factory=lambda: os.getenv("MACHINE_TYPE", "g2-standard-24"))
    accelerator_type: str = field(
        default_factory=lambda: os.getenv("ACCELERATOR_TYPE", "nvidia-tesla-a100")
    )
    accelerator_count: int = field(default_factory=lambda: int(os.getenv("ACCELERATOR_COUNT", "1")))
    image_repo: str = field(default_factory=lambda: os.getenv("IMAGE_REPO", "gemma-serving"))
    dest_gcs_bucket: Optional[str] = field(default_factory=lambda: os.getenv("DEST_GCS_BUCKET"))


@dataclass
class TransformersConfig:
    """Hugging Face Transformers configuration for Qwen3-Omni audio generation."""

    # Attention implementation: "flash_attention_2", "sdpa", or "eager"
    # flash_attention_2 provides 2-3x speedup and 40-50% memory reduction
    attn_implementation: str = field(
        default_factory=lambda: os.getenv("ATTN_IMPLEMENTATION", "flash_attention_2")
    )

    # Quantization method: "none", "awq", "gptq", "bitsandbytes"
    # AWQ 4-bit reduces VRAM from 60GB → 17.5GB (fits RTX 3090/4090)
    # GPTQ 4-bit similar to AWQ
    # bitsandbytes: 8-bit or 4-bit (more flexible but slower)
    quantization: str = field(default_factory=lambda: os.getenv("QUANTIZATION", "none"))

    # Quantization bits (4 or 8) - only used for bitsandbytes
    quantization_bits: int = field(default_factory=lambda: int(os.getenv("QUANTIZATION_BITS", "4")))

    # AWQ/GPTQ version override (leave empty for auto-detect)
    # Example: "Qwen/Qwen3-Omni-30B-A3B-Instruct-AWQ-4bit"
    quantized_model_id: Optional[str] = field(
        default_factory=lambda: os.getenv("QUANTIZED_MODEL_ID")
    )

    # Enable audio output generation
    # Set to false for text-only mode (saves ~10-15GB VRAM)
    enable_audio_output: bool = field(
        default_factory=lambda: os.getenv("ENABLE_AUDIO_OUTPUT", "true").lower() == "true"
    )

    # Audio sample rate (Hz)
    # Qwen3-Omni uses 24kHz for audio generation
    audio_sample_rate: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_SAMPLE_RATE", "24000"))
    )

    # Default voice persona for audio generation
    # Options: "Ethan" (male, upbeat), "Chelsie" (female, velvety), "Aiden" (male, relaxed)
    # Leave empty for model default (Ethan)
    default_speaker: Optional[str] = field(default_factory=lambda: os.getenv("DEFAULT_SPEAKER"))

    # Enable torch.compile for faster inference (PyTorch 2.0+)
    # Provides 10-30% speedup after warmup, but first inference is slow
    torch_compile: bool = field(
        default_factory=lambda: os.getenv("TORCH_COMPILE", "false").lower() == "true"
    )

    # Device map strategy: "auto", "balanced", "sequential"
    # "auto" automatically distributes layers across available GPUs
    device_map: str = field(default_factory=lambda: os.getenv("DEVICE_MAP", "auto"))


@dataclass
class InferenceConfig:
    """Inference request limits and defaults."""

    # Maximum tokens per generation request
    max_tokens_limit: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS_LIMIT", "4096"))
    )
    # Default max tokens if not specified
    default_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_MAX_TOKENS", "1024"))
    )
    # Default temperature
    default_temperature: float = field(
        default_factory=lambda: float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))
    )
    # Maximum input payload size in bytes (2MB default for audio)
    max_input_size: int = field(
        default_factory=lambda: int(os.getenv("MAX_INPUT_SIZE", "15000000"))
    )
    # Maximum base64 audio size in bytes (10MB default)
    max_audio_size: int = field(
        default_factory=lambda: int(os.getenv("MAX_AUDIO_SIZE", "10000000"))
    )


@dataclass
class Config:
    """Main configuration container."""

    gcloud: GoogleCloudConfig = field(default_factory=GoogleCloudConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)
    transformers: TransformersConfig = field(default_factory=TransformersConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def from_env(cls) -> "Config":
        """Load configuration from environment variables."""
        return cls()

    def validate(self) -> list[str]:
        """Validate configuration and return list of errors."""
        errors = []
        if not self.gcloud.project_id:
            errors.append("PROJECT_ID or GOOGLE_CLOUD_PROJECT is required")
        return errors


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def reload_config() -> Config:
    """Reload configuration from environment."""
    global _config
    # Reload .env file
    if _env_file.exists():
        load_dotenv(_env_file, override=True)
    _config = Config.from_env()
    return _config
