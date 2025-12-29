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
Streaming Inference Engine using Hugging Face Transformers
"""

import asyncio
import base64
import json
import logging
import os
import queue
import re
import tempfile
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
from transformers import Qwen3OmniMoeForConditionalGeneration
from transformers.generation.streamers import BaseStreamer

try:
    from huggingface_hub import snapshot_download
except ImportError:
    snapshot_download = None

from ..config import get_config
from .prompt_processor import QwenPromptProcessor
from .prompt_templates import PromptTemplate, get_template_for_model

logger = logging.getLogger(__name__)

# Check for mock mode
MOCK_MODE = os.getenv("MOCK_INFERENCE", "").lower() in ("1", "true", "yes")


@dataclass
class GenerationConfig:
    """Configuration for text and audio generation."""

    max_tokens: int = 1024
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0
    stop_tokens: Optional[list[int]] = None
    stop_strings: Optional[list[str]] = None
    audio_input: Optional[Any] = None
    return_audio: bool = True  # Enable audio output generation
    speaker: Optional[str] = (
        None  # Voice persona: "Ethan" (male, upbeat), "Chelsie" (female, velvety), "Aiden" (male, relaxed)
    )


class TokenIteratorStreamer(BaseStreamer):
    """
    Streamer that separates text and audio tokens into different queues.
    Supports immediate cancellation and skips the prompt tokens.
    """

    def __init__(
        self,
        timeout: Optional[float] = None,
        cancellation_event: Optional[asyncio.Event] = None,
        processor: Optional[QwenPromptProcessor] = None,
        input_token_count: int = 0,
    ):
        self.token_queue = queue.Queue()
        self.audio_queue = queue.Queue()
        self.stop_signal = object()
        self.timeout = timeout
        self.cancellation_event = cancellation_event
        self.processor = processor
        self.input_token_count = input_token_count

        # Audio state tracking
        self.in_audio_block = False
        self.audio_start_id = None
        self.audio_end_id = None

        if self.processor:
            self.audio_start_id, self.audio_end_id = self.processor.get_audio_special_token_ids()
            logger.info(
                f"Streamer using audio special tokens: start={self.audio_start_id}, end={self.audio_end_id}"
            )

        # New: Global token counter to ensure perfect sync with input_token_count
        self.put_count = 0

    def put(self, value):
        """Receives tokens from generate()"""
        # Check for cancellation to stop generation early
        if self.cancellation_event and self.cancellation_event.is_set():
            # Raise RuntimeError instead of StopIteration to avoid asyncio future issues
            raise RuntimeError("Generation cancelled")

        if isinstance(value, torch.Tensor):
            if value.ndim > 1:
                value = value[0]
            value = value.tolist()

        # Helper to process a single token ID
        def process_token(token_id):
            self.put_count += 1

            # SKIP PROMPT TOKENS
            if self.put_count <= self.input_token_count:
                return

            # DEBUG: Log every token with detailed routing information
            is_audio_start = token_id == self.audio_start_id
            is_audio_end = token_id == self.audio_end_id

            # Try to decode token for debugging (may fail for special tokens)
            token_text = "?"
            if self.processor and hasattr(self.processor, "processor"):
                try:
                    token_text = self.processor.processor.tokenizer.decode([token_id])
                except:
                    token_text = f"<special:{token_id}>"

            logger.debug(
                f"TOKEN #{self.put_count}: id={token_id}, "
                f"text='{token_text}', "
                f"is_audio_start={is_audio_start}, "
                f"is_audio_end={is_audio_end}, "
                f"in_audio_block={self.in_audio_block}"
            )

            # Check for audio delimiters
            if is_audio_start:
                logger.info(f"🎵 AUDIO BLOCK START (token #{self.put_count})")
                self.in_audio_block = True
                # Still put in token_queue to maintain sync, loop will handle it
                self.token_queue.put((token_id, self.put_count))
                return
            elif is_audio_end:
                logger.info(f"🎵 AUDIO BLOCK END (token #{self.put_count})")
                self.in_audio_block = False
                self.token_queue.put((token_id, self.put_count))
                return

            # Route token based on state
            if self.in_audio_block:
                logger.debug("  → Routed to AUDIO queue")
                self.audio_queue.put((token_id, self.put_count))
            else:
                logger.debug("  → Routed to TEXT queue")
                # CRITICAL: We NO LONGER use is_audio_token fallback here
                # because it overlaps with common text tokens (IDs < 4210).
                # Audio codes only appear inside <|audio_start|> blocks.
                self.token_queue.put((token_id, self.put_count))

        if isinstance(value, int):
            process_token(value)
        elif isinstance(value, list):
            for token in value:
                process_token(token)

    def end(self):
        """Signal end of generation"""
        self.token_queue.put(self.stop_signal)
        self.audio_queue.put(self.stop_signal)

    def __iter__(self):
        return self

    def __next__(self):
        # Default iterator behavior returns TEXT tokens only
        # Returns raw token_id for backward compatibility
        res = self.token_queue.get(timeout=self.timeout)
        if res == self.stop_signal:
            raise StopIteration()
        return res[0]  # Return only the token_id


class StreamingInferenceEngine:
    """
    Streaming inference engine wrapping Hugging Face Transformers.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        session_manager=None,
        prompt_template: Optional[PromptTemplate] = None,
        **kwargs,
    ):
        config = get_config()
        self.model_path = model_path or config.model.get_model_path()
        self.device = device or config.server.device
        self.dtype = dtype or config.server.dtype
        self.session_manager = session_manager
        self.hf_token = config.model.hf_token or os.getenv("HF_TOKEN")
        self.template = prompt_template

        # Determine torch dtype
        self.torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
        if self.dtype == "float32":
            self.torch_dtype = torch.float32

        self.processor = None
        self.model = None
        self._loaded = False

        # Runtime audio enable/disable flag (can be toggled via HTTP API)
        # Defaults to enabled, controlled by config
        self.audio_enabled = getattr(config.transformers, "enable_audio_output", True)

    def _patch_model_config(self, model_path: str):
        """Patch model config to fix Qwen3-Omni rope scaling issues.

        Attempts to patch config.json if writable. If read-only (common in K8s/Vertex AI),
        logs warning and skips file modification. In-memory config patching in load() still applies.
        """
        config_path = os.path.join(model_path, "config.json")
        logger.info(f"Checking for config patch at: {config_path}")

        if not os.path.exists(config_path):
            logger.warning(f"Config file not found at {config_path}")
            return

        try:
            # Check if filesystem is writable
            is_writable = os.access(config_path, os.W_OK)
            if not is_writable:
                # Try to make writable (only works if we own the file)
                try:
                    current_mode = os.stat(config_path).st_mode
                    os.chmod(config_path, current_mode | 0o200)
                    is_writable = os.access(config_path, os.W_OK)
                    if is_writable:
                        logger.info(f"Made config file writable: {config_path}")
                except (OSError, PermissionError) as e:
                    logger.warning(
                        f"Cannot modify config.json (read-only filesystem): {e}. "
                        f"Skipping file patch. In-memory config will be patched during load()."
                    )
                    return  # Skip file patching

            if not is_writable:
                logger.warning(f"Config file is read-only: {config_path}. Skipping file patch.")
                return

            with open(config_path) as f:
                config = json.load(f)

            updated = False

            # 1. Fix rope scaling configuration
            # Check both 'rope_scaling' and 'rope_parameters'
            for key in ["rope_scaling", "rope_parameters"]:
                rope_cfg = config.get(key, {})
                if isinstance(rope_cfg, dict):
                    # Check both 'type' and 'rope_type'
                    current_type = rope_cfg.get("type") or rope_cfg.get("rope_type")

                    if "mrope_section" in rope_cfg:
                        if current_type == "default":
                            logger.info(
                                f"Patching config: {key}.type was '{current_type}', setting to 'mrope'"
                            )
                            rope_cfg["type"] = "mrope"
                            # For rope_parameters, we might need to ensure consistency
                            if key == "rope_parameters":
                                rope_cfg["rope_type"] = "mrope"
                            config[key] = rope_cfg
                            updated = True

                    # Cleanup specific keys if type is still default (e.g. if logic above didn't switch it for some reason)
                    # This suppresses: "Unrecognized keys in rope_parameters for 'rope_type'='default': {'interleaved', 'mrope_section'}"
                    if rope_cfg.get("type") == "default" or rope_cfg.get("rope_type") == "default":
                        keys_to_remove = [
                            k for k in ["mrope_section", "interleaved"] if k in rope_cfg
                        ]
                        if keys_to_remove:
                            logger.info(
                                f"Removing incompatible keys from {key} (type=default): {keys_to_remove}"
                            )
                            for k in keys_to_remove:
                                del rope_cfg[k]
                            config[key] = rope_cfg
                            updated = True

            # 2. Critical Fix: Disable tied word embeddings
            # The Talker component doesn't have an lm_head, but transformers tries to tie weights
            # if this is True (default), causing the AttributeError: ... has no attribute 'lm_head'
            if config.get("tie_word_embeddings") is not False:
                logger.info(
                    "Patching config: setting tie_word_embeddings to False to avoid lm_head check"
                )
                config["tie_word_embeddings"] = False
                updated = True

            # 2b. Patch top-level config for Flash Attention
            if "initializer_range" not in config:
                logger.info("Patching top-level config: adding initializer_range=0.02")
                config["initializer_range"] = 0.02
                updated = True
            if "layer_norm_eps" not in config:
                logger.info("Patching top-level config: adding layer_norm_eps=1e-6")
                config["layer_norm_eps"] = 1e-6
                updated = True
            if "rms_norm_eps" not in config:
                logger.info("Patching top-level config: adding rms_norm_eps=1e-6")
                config["rms_norm_eps"] = 1e-6
                updated = True

            # 3. Recursively patch talker_config and code2wav_config if present
            for cfg_name in ["talker_config", "code2wav_config"]:
                if cfg_name in config and isinstance(config[cfg_name], dict):
                    sub_cfg = config[cfg_name]
                    modified_sub = False

                    if sub_cfg.get("tie_word_embeddings") is not False:
                        logger.info(f"Patching {cfg_name}: setting tie_word_embeddings to False")
                        sub_cfg["tie_word_embeddings"] = False
                        modified_sub = True

                    if "initializer_range" not in sub_cfg:
                        logger.info(f"Patching {cfg_name}: adding initializer_range=0.02")
                        sub_cfg["initializer_range"] = 0.02
                        modified_sub = True

                    # Patch nested code2wav_config inside talker_config
                    if cfg_name == "talker_config" and "code2wav_config" in sub_cfg:
                        c2w = sub_cfg["code2wav_config"]
                        if isinstance(c2w, dict):
                            if "initializer_range" not in c2w:
                                logger.info(
                                    f"Patching {cfg_name}.code2wav_config: adding initializer_range=0.02"
                                )
                                c2w["initializer_range"] = 0.02
                                modified_sub = True
                            if "layer_norm_eps" not in c2w:
                                logger.info(
                                    f"Patching {cfg_name}.code2wav_config: adding layer_norm_eps=1e-6"
                                )
                                c2w["layer_norm_eps"] = 1e-6
                                modified_sub = True
                            if "rms_norm_eps" not in c2w:
                                logger.info(
                                    f"Patching {cfg_name}.code2wav_config: adding rms_norm_eps=1e-6"
                                )
                                c2w["rms_norm_eps"] = 1e-6
                                modified_sub = True

                    if modified_sub:
                        config[cfg_name] = sub_cfg
                        updated = True

            # Ensure transformers version is recent enough if present
            # This can sometimes trigger different behavior in remote code
            if "transformers_version" in config:
                logger.info(
                    f"Current config transformers_version: {config['transformers_version']}"
                )

            if updated:
                with open(config_path, "w") as f:
                    json.dump(config, f, indent=2)
                logger.info(f"Successfully patched and saved config at {config_path}")

                # Verify the write
                with open(config_path) as f:
                    new_config = json.load(f)
                    if new_config.get("tie_word_embeddings") is False:
                        logger.info("Verification successful: tie_word_embeddings is False")
                    else:
                        logger.error(
                            "Verification failed: tie_word_embeddings is NOT False after write"
                        )
            else:
                logger.info("No patching needed for config.json (all settings correct)")

        except Exception as e:
            logger.error(f"Error patching model config: {e}")

    def _download_from_gcs(self, gcs_uri: str, local_path: str):
        """Download model files from GCS to a local directory."""
        import subprocess
        import time

        logger.info(f"Downloading model from {gcs_uri} to {local_path}")
        os.makedirs(local_path, exist_ok=True)
        cmd = ["gcloud", "storage", "cp", "-r", f"{gcs_uri}/*", local_path]

        # Simple retry logic
        for attempt in range(1, 4):
            try:
                subprocess.run(cmd, check=True, timeout=1800)
                logger.info("Download successful")
                return
            except Exception as e:
                logger.warning(f"Download attempt {attempt} failed: {e}")
                time.sleep(10 * attempt)

        # Fallback to python gcsfs
        try:
            import gcsfs

            fs = gcsfs.GCSFileSystem()
            gcs_path = gcs_uri.replace("gs://", "")
            fs.get(gcs_path, local_path, recursive=True)
        except Exception as e:
            raise RuntimeError(f"All download methods failed: {e}")

    def _decode_audio_input(self, audio_input: Any, request_id: str = "") -> Optional[str]:
        """Decode base64 audio input to a temporary file path."""
        if audio_input is None:
            return None
        if isinstance(audio_input, str) and os.path.isfile(audio_input):
            return audio_input

        try:
            if isinstance(audio_input, str):
                # Check for data URI
                data_uri_match = re.match(r"^data:[^;]+;base64,(.+)$", audio_input, re.DOTALL)
                if data_uri_match:
                    audio_input = data_uri_match.group(1)

                audio_bytes = base64.b64decode(audio_input)
            elif isinstance(audio_input, bytes):
                audio_bytes = audio_input
            else:
                return None

            with tempfile.NamedTemporaryFile(
                suffix=".wav", delete=False, prefix=f"audio_{request_id}_"
            ) as f:
                f.write(audio_bytes)
                return f.name
        except Exception as e:
            logger.error(f"Failed to decode audio: {e}")
            return None

    def load(self):
        """Initialize the model and processor."""
        if self._loaded:
            return

        if MOCK_MODE:
            logger.info("Running in MOCK mode")
            if not self.template:
                self.template = get_template_for_model(self.model_path)
            self._loaded = True
            return

        # Handle GCS
        if self.model_path.startswith("gs://"):
            local_path = "/tmp/model"
            if not os.path.exists(local_path) or not os.listdir(local_path):
                self._download_from_gcs(self.model_path, local_path)
            self.model_path = local_path
        elif snapshot_download and not os.path.isdir(self.model_path):
            # If repo ID, download/get from cache to have a local path for patching
            logger.info(f"Getting local path for repo ID: {self.model_path}")
            try:
                self.model_path = snapshot_download(
                    repo_id=self.model_path, token=self.hf_token, local_files_only=False
                )
                logger.info(f"Local path confirmed: {self.model_path}")
            except Exception as e:
                logger.warning(f"Failed to snapshot_download {self.model_path}: {e}")
                logger.info("Proceeding with repo ID, but config patching will likely fail.")

        # Patch config if needed
        self._patch_model_config(self.model_path)

        # Initialize Processor
        try:
            self.processor = QwenPromptProcessor(self.model_path)
        except Exception as e:
            logger.error(f"Failed to init QwenPromptProcessor: {e}")
            raise

        # Initialize distributed process group for single-process setup
        # This satisfies Transformers' distributed checks even for single-GPU deployments
        # Initialize distributed process group for single-process setup
        if not dist.is_initialized():
            logger.info("Initializing distributed process group")
            # Set defaults if not provided by environment
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("MASTER_ADDR", "localhost")
            os.environ.setdefault("MASTER_PORT", "29500")

            backend = "nccl" if torch.cuda.is_available() else "gloo"
            logger.info(f"Using distributed backend: {backend}")

            try:
                # Use env:// initialization for standard compliance
                dist.init_process_group(backend=backend, init_method="env://")
                logger.info(
                    f"Distributed process group initialized "
                    f"(rank={dist.get_rank()}, world_size={dist.get_world_size()})"
                )
            except Exception as e:
                logger.error(f"Failed to initialize distributed group: {e}")
                # We do not catch and continue here as it will likely lead to subsequent failures
                raise

        # Initialize Model with Qwen3OmniMoeForConditionalGeneration for audio generation
        logger.info(f"Loading Qwen3OmniMoeForConditionalGeneration from {self.model_path}")

        # Check for Flash Attention 2 support
        config = get_config()
        attn_implementation = getattr(config, "transformers", None)
        if attn_implementation and hasattr(attn_implementation, "attn_implementation"):
            attn_impl = attn_implementation.attn_implementation
        else:
            attn_impl = os.getenv("ATTN_IMPLEMENTATION", "flash_attention_2")

        logger.info(f"Using attention implementation: {attn_impl}")
        logger.info(f"Using torch_dtype: {self.torch_dtype}")

        try:
            # First, load the config to patch it before model initialization
            from transformers import AutoConfig

            # Get quantization settings
            app_config = get_config()
            quant_method = getattr(app_config.transformers, "quantization", "none")
            quant_model_id = getattr(app_config.transformers, "quantized_model_id", None)
            quant_bits = getattr(app_config.transformers, "quantization_bits", 4)

            # Determine which model to load
            model_to_load = quant_model_id if quant_model_id else self.model_path

            # Configure quantization if enabled
            quantization_config = None
            if quant_method and quant_method.lower() != "none":
                logger.info(f"Quantization enabled: method={quant_method}, bits={quant_bits}")

                if quant_method.lower() == "awq":
                    try:
                        from transformers import AwqConfig

                        quantization_config = AwqConfig(
                            bits=quant_bits,
                            fuse_max_seq_len=None,  # Auto-detect from model config
                            do_fuse=True,  # Enable fused kernels for speedup
                        )
                        logger.info(f"AWQ {quant_bits}-bit quantization configured")
                        # Use quantized model if available
                        if not quant_model_id:
                            logger.warning(
                                "AWQ enabled but QUANTIZED_MODEL_ID not set. Using default model."
                            )
                    except ImportError:
                        logger.error(
                            "AWQ quantization requested but transformers AWQ support not available"
                        )
                        logger.error("Install with: pip install autoawq")
                        quant_method = "none"

                elif quant_method.lower() == "gptq":
                    try:
                        from transformers import GPTQConfig

                        quantization_config = GPTQConfig(
                            bits=quant_bits,
                            dataset=None,  # Pre-quantized model
                            use_exllama=True,  # Use fast CUDA kernels
                        )
                        logger.info(f"GPTQ {quant_bits}-bit quantization configured")
                        if not quant_model_id:
                            logger.warning(
                                "GPTQ enabled but QUANTIZED_MODEL_ID not set. Using default model."
                            )
                    except ImportError:
                        logger.error(
                            "GPTQ quantization requested but transformers GPTQ support not available"
                        )
                        logger.error("Install with: pip install auto-gptq optimum")
                        quant_method = "none"

                elif quant_method.lower() == "bitsandbytes":
                    try:
                        from transformers import BitsAndBytesConfig

                        quantization_config = BitsAndBytesConfig(
                            load_in_4bit=(quant_bits == 4),
                            load_in_8bit=(quant_bits == 8),
                            bnb_4bit_compute_dtype=self.torch_dtype,
                            bnb_4bit_quant_type="nf4",  # NormalFloat4 for better accuracy
                            bnb_4bit_use_double_quant=True,  # Double quantization for extra memory savings
                        )
                        logger.info(f"BitsAndBytes {quant_bits}-bit quantization configured")
                    except ImportError:
                        logger.error("BitsAndBytes quantization requested but not available")
                        logger.error("Install with: pip install bitsandbytes")
                        quant_method = "none"

            model_config = AutoConfig.from_pretrained(model_to_load, trust_remote_code=True)

            # Set torch_dtype on config BEFORE patching/loading
            # This ensures Flash Attention 2 knows the dtype during initialization
            model_config.torch_dtype = self.torch_dtype
            logger.info(
                f"Set config.torch_dtype to {self.torch_dtype} for Flash Attention compatibility"
            )

            # Comprehensive patching of ALL sub-configs in Qwen3-Omni
            # The model has multiple components that need these attributes:
            # - talker_config: Audio generation decoder
            # - code2wav_config: Codec to waveform converter
            # - Potentially others

            def patch_subconfig(cfg, name):
                """Recursively patch a config object with missing Flash Attention attributes.

                Patches both the instance AND the class to ensure persistence across
                re-instantiation (which transformers sometimes does internally).
                """
                if cfg is None:
                    return

                patched = False

                # Add missing attributes to BOTH instance and class
                # This ensures persistence even if config is copied/re-instantiated
                if not hasattr(cfg, "initializer_range"):
                    logger.info(f"Adding missing {name}.initializer_range=0.02")
                    cfg.initializer_range = 0.02
                    # Also set on class to survive re-instantiation
                    if not hasattr(cfg.__class__, "initializer_range"):
                        setattr(cfg.__class__, "initializer_range", 0.02)
                    patched = True

                if not hasattr(cfg, "layer_norm_eps"):
                    logger.info(f"Adding missing {name}.layer_norm_eps=1e-6")
                    cfg.layer_norm_eps = 1e-6
                    if not hasattr(cfg.__class__, "layer_norm_eps"):
                        setattr(cfg.__class__, "layer_norm_eps", 1e-6)
                    patched = True

                if not hasattr(cfg, "rms_norm_eps"):
                    logger.info(f"Adding missing {name}.rms_norm_eps=1e-6")
                    cfg.rms_norm_eps = 1e-6
                    if not hasattr(cfg.__class__, "rms_norm_eps"):
                        setattr(cfg.__class__, "rms_norm_eps", 1e-6)
                    patched = True

                # Set torch_dtype on sub-config (instance only, not class)
                if not hasattr(cfg, "torch_dtype") or cfg.torch_dtype is None:
                    logger.info(f"Setting {name}.torch_dtype={self.torch_dtype}")
                    cfg.torch_dtype = self.torch_dtype
                    patched = True

                if patched:
                    logger.info(
                        f"✓ Patched {name} for Flash Attention compatibility (instance + class)"
                    )

            # Patch the main model config itself
            patch_subconfig(model_config, "main_config")

            # Patch all known sub-configs
            if hasattr(model_config, "talker_config"):
                patch_subconfig(model_config.talker_config, "talker_config")
                # CRITICAL: code2wav_config is usually nested inside talker_config
                if hasattr(model_config.talker_config, "code2wav_config"):
                    patch_subconfig(
                        model_config.talker_config.code2wav_config, "talker_config.code2wav_config"
                    )

            if hasattr(model_config, "code2wav_config"):
                patch_subconfig(model_config.code2wav_config, "code2wav_config")

            # Dynamically find and patch any other sub-configs ending with '_config'
            for attr_name in dir(model_config):
                if attr_name.endswith("_config") and attr_name not in [
                    "talker_config",
                    "code2wav_config",
                ]:
                    try:
                        sub_cfg = getattr(model_config, attr_name)
                        if (
                            sub_cfg is not None
                            and hasattr(sub_cfg, "__class__")
                            and "Config" in sub_cfg.__class__.__name__
                        ):
                            patch_subconfig(sub_cfg, attr_name)
                    except Exception:
                        pass  # Skip if not a config object

            # Build model loading kwargs
            model_kwargs = {
                "config": model_config,
                "torch_dtype": self.torch_dtype,
                "device_map": "auto",
                "trust_remote_code": True,
                "attn_implementation": attn_impl,
            }

            # Add quantization config if enabled
            if quantization_config is not None:
                model_kwargs["quantization_config"] = quantization_config
                logger.info(f"Loading quantized model from {model_to_load}")
            else:
                logger.info(f"Loading full precision model from {model_to_load}")

            # Now load the model with the patched config
            self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                model_to_load, **model_kwargs
            )
            logger.info(f"Model loaded successfully with {attn_impl} attention")
            if quantization_config:
                logger.info(
                    f"Quantization active: {quant_method} {quant_bits}-bit (VRAM savings: ~70%)"
                )

        except Exception as e:
            # Fallback to eager attention if flash-attn not available
            logger.warning(f"Failed to load with {attn_impl}, falling back to eager attention: {e}")
            self.model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=self.torch_dtype,
                device_map="auto",
                trust_remote_code=True,
                attn_implementation="eager",
            )

        self.model.eval()
        self._loaded = True

        # Log talker component status
        if hasattr(self.model, "talker") and self.model.talker is not None:
            logger.info("Model loaded successfully with talker component for audio generation")
        else:
            logger.warning(
                "Model loaded but talker component not found - audio generation may not work"
            )

        logger.info("Model loaded successfully")

    async def stream_generate(
        self,
        prompt: str,
        config: Optional[GenerationConfig] = None,
        request_id: Optional[str] = None,
        audio_input: Optional[Any] = None,
        multi_modal_data: Optional[dict[str, Any]] = None,
        cancellation_event: Optional[asyncio.Event] = None,
        messages_list: Optional[list[dict[str, Any]]] = None,
    ) -> AsyncIterator[Union[str, dict[str, Any]]]:
        """
        Generate tokens in a streaming fashion using transformers.
        """
        if config is None:
            config = GenerationConfig()
        if not self._loaded:
            self.load()

        request_id = request_id or str(uuid.uuid4())

        if MOCK_MODE:
            # Mock generation with audio to test the full flow
            import numpy as np

            # Yield text chunks
            mock_text = "This is a mock audio response. Testing the complete flow!"
            for word in mock_text.split():
                yield {"type": "text", "content": word + " "}
                await asyncio.sleep(0.05)  # Simulate streaming delay

            # Generate mock audio (1 second of sine wave at 440Hz)
            if config.return_audio:
                logger.info("🔧 MOCK: Generating fake audio")
                sample_rate = 24000
                duration = 1.0
                t = np.linspace(0, duration, int(sample_rate * duration))
                # Simple sine wave
                audio_np = np.sin(2 * np.pi * 440 * t) * 0.3

                # Convert to WAV
                import io

                import soundfile as sf

                buffer = io.BytesIO()
                sf.write(buffer, audio_np, sample_rate, format="WAV")
                audio_bytes = buffer.getvalue()
                audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

                logger.info(f"🔧 MOCK: Yielding audio chunk ({len(audio_bytes)} bytes)")
                yield {
                    "type": "audio",
                    "content": audio_b64,
                    "format": "wav",
                    "sample_rate": sample_rate,
                    "final": True,
                }

            return

        # Prepare multimodal data
        temp_audio_file = None

        # CRITICAL: Add system message to instruct model to output BOTH text and audio
        # Qwen3-Omni can choose to output text-only, audio-only, or both
        # We want both for full multimodal experience
        system_message = {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a helpful English-speaking voice assistant. "
                        "IMPORTANT: Always respond in English only. "
                        "Never use Chinese characters (中文) in your response. "
                        'Never include text descriptions of audio like "(🔊 *Audio playback*)" or "[播放声音]". '
                        "Provide your response as natural spoken English text that will be converted to speech."
                    ),
                }
            ],
        }

        if messages_list:
            # Prepend system message if not already present
            if not messages_list or messages_list[0].get("role") != "system":
                messages = [system_message] + messages_list
            else:
                messages = messages_list
        elif audio_input:
            decoded_path = self._decode_audio_input(audio_input, request_id)
            if decoded_path:
                if decoded_path.startswith("/tmp/"):
                    temp_audio_file = decoded_path
                # Construct message for processor with system message
                messages = [
                    system_message,
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": decoded_path},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
            else:
                messages = [
                    system_message,
                    {"role": "user", "content": [{"type": "text", "text": prompt}]},
                ]
        else:
            messages = [
                system_message,
                {"role": "user", "content": [{"type": "text", "text": prompt}]},
            ]

        try:
            # use_audio_in_video default to True as per qwen utils
            text, mm_data = self.processor.process_messages(messages, add_generation_prompt=True)

            # Log the formatted prompt to understand what's being sent to the model
            logger.info(f"📝 Formatted prompt (first 500 chars): {text[:500]}")
            logger.info(f"📝 Multimodal data keys: {list(mm_data.keys())}")

            # Prepare HF inputs
            # Access underlying HF processor
            hf_processor = self.processor.processor

            # Construct kwargs for processor
            # CRITICAL: use_audio_in_video=False is required for audio-only inputs
            # See: https://github.com/QwenLM/Qwen3-Omni official examples
            processor_kwargs = {
                "text": [text],
                "return_tensors": "pt",
                "padding": True,
                "use_audio_in_video": False,  # Required for audio processing
            }

            if "audio" in mm_data:
                # Use 'audio' (singular) as the key
                # Pass raw list of numpy arrays (process_mm_info output)
                processor_kwargs["audio"] = mm_data["audio"]

                # Explicitly set sampling rate for audio processing
                # This is critical for the processor to calculate audio lengths
                processor_kwargs["sampling_rate"] = 16000

                # Debug logging
                logger.info(f"🎤 Passing {len(mm_data['audio'])} audio(s) to processor")
                for i, aud in enumerate(mm_data["audio"]):
                    if hasattr(aud, "shape"):
                        logger.info(f"   Audio[{i}]: shape={aud.shape}, dtype={aud.dtype}")
                        if aud.size > 0:
                            logger.info(
                                f"   Audio[{i}] stats: min={aud.min():.4f}, max={aud.max():.4f}, mean={aud.mean():.4f}"
                            )
                    else:
                        logger.info(f"   Audio[{i}]: type={type(aud).__name__}")

            if "image" in mm_data:
                processor_kwargs["images"] = mm_data["image"]
            if "video" in mm_data:
                processor_kwargs["videos"] = mm_data["video"]

            # Debug: Log processor kwargs keys
            logger.info(f"🔧 Processor kwargs keys: {list(processor_kwargs.keys())}")

            # Process inputs
            try:
                inputs = hf_processor(**processor_kwargs)
            except StopIteration:
                # Catch StopIteration from transformers processing (mismatch between placeholders and inputs)
                raise RuntimeError(
                    "Failed to process multimodal inputs: Audio placeholder mismatch. Ensure audio file is valid."
                )
            except Exception as e:
                raise RuntimeError(f"Input processing failed: {e}")

            # Move inputs to device and cast to correct dtype
            inputs = inputs.to(self.model.device)

            # CRITICAL FIX: Explicitly cast float tensors to model's dtype (e.g. bfloat16)
            # This prevents "Input type (float) and bias type (c10::BFloat16) should be the same" errors
            # in the audio tower (Convolution layers).
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor) and torch.is_floating_point(v):
                    inputs[k] = v.to(self.torch_dtype)

            # ===== NEW: Full-sequence generation with audio output support =====

            # Determine if we should generate audio based on request
            # Audio generation only works with batch_size=1
            # Also check runtime audio_enabled flag (can be toggled via HTTP API)
            # CRITICAL: Explicitly convert to Python bool to avoid "Boolean value of Tensor is ambiguous" error
            #
            # INVESTIGATION: Re-enabling audio to debug token generation behavior
            # Previous observation: When enabled, only audio codes were received (no text)
            # Now with detailed token logging, we can see if text tokens are generated but misrouted
            should_generate_audio = bool(
                self.audio_enabled  # Runtime flag (HTTP API toggle)
                and config.return_audio  # Per-request flag
                and inputs["input_ids"].shape[0] == 1  # Technical constraint
            )

            logger.info(
                f"Audio generation decision: should_generate_audio={should_generate_audio} "
                f"(audio_enabled={self.audio_enabled}, "
                f"return_audio={config.return_audio}, "
                f"batch_size={inputs['input_ids'].shape[0]})"
            )

            # Setup generation parameters
            generation_kwargs = {
                "max_new_tokens": config.max_tokens,
                "temperature": config.temperature,
                "top_k": config.top_k,
                "top_p": config.top_p,
                "repetition_penalty": config.repetition_penalty,
                "do_sample": True if config.temperature > 0 else False,
                # CRITICAL FIX: Use should_generate_audio to control audio generation
                # return_audio=False completely disables audio output
                "return_audio": should_generate_audio,
                "return_dict_in_generate": True,  # Standard HF flag for structured output
                # SAFETY: Stop on audio placeholder patterns (use full patterns to avoid truncating valid text)
                "stop_strings": [
                    "(🔊 *Audio",
                    "[播放声音",
                    "[Audio playback",
                ],  # Proactively stop audio description text
                "tokenizer": hf_processor.tokenizer,  # Required when using stop_strings
            }

            # CRITICAL: Set EOS token IDs to ensure proper stopping at chat template markers
            # Qwen3 uses ChatML format with <|im_end|> as the primary EOS token
            audio_start_id, audio_end_id = self.processor.get_audio_special_token_ids()
            if (
                hasattr(hf_processor, "tokenizer")
                and hf_processor.tokenizer.eos_token_id is not None
            ):
                # Ensure it is a list
                eos_id = hf_processor.tokenizer.eos_token_id
                if isinstance(eos_id, int):
                    eos_id = [eos_id]
                else:
                    eos_id = list(eos_id)

                # Also add standard Qwen <|im_end|> (151645) if not present
                if 151645 not in eos_id:
                    eos_id.append(151645)

                # CRITICAL: Ensure audio delimiters are NOT in eos_token_id
                # otherwise generation stops before audio starts
                if audio_start_id in eos_id:
                    logger.warning(f"Removing audio_start_id ({audio_start_id}) from eos_token_id")
                    eos_id.remove(audio_start_id)
                if audio_end_id in eos_id:
                    logger.warning(f"Removing audio_end_id ({audio_end_id}) from eos_token_id")
                    eos_id.remove(audio_end_id)

                generation_kwargs["eos_token_id"] = eos_id
                logger.info(f"Set generation eos_token_id to {eos_id}")

            # DEBUG: Log inputs to verify ChatTemplate
            if "input_ids" in inputs:
                input_ids = inputs["input_ids"]
                logger.info(f"Input IDs shape: {input_ids.shape}")
                if input_ids.shape[1] < 100:  # Only log short prompts
                    decoded_prompt = hf_processor.tokenizer.decode(
                        input_ids[0], skip_special_tokens=False
                    )
                    logger.info(f"Full Decoded Prompt: {repr(decoded_prompt)}")
            # Add speaker persona if audio is enabled and speaker is specified
            if should_generate_audio:
                if config.speaker:
                    # Validate speaker (Qwen3-Omni supports: Ethan, Chelsie, Aiden)
                    valid_speakers = ["Ethan", "Chelsie", "Aiden"]
                    if config.speaker in valid_speakers:
                        generation_kwargs["speaker"] = config.speaker
                        logger.info(f"Using voice persona: {config.speaker}")
                    else:
                        logger.warning(
                            f"Invalid speaker '{config.speaker}'. Valid options: {valid_speakers}. "
                            f"Using default voice (Ethan)."
                        )
                        generation_kwargs["speaker"] = "Ethan"
                else:
                    # Default to Ethan if not specified
                    logger.info("No speaker specified, defaulting to 'Ethan' for audio generation")
                    generation_kwargs["speaker"] = "Ethan"

            # Add inputs to generation kwargs
            for key, value in inputs.items():
                if key not in generation_kwargs:
                    generation_kwargs[key] = value

            # CRITICAL: Calculate input token count BEFORE creating streamer
            # This is needed to skip echoing the prompt back to the user
            input_token_count = inputs["input_ids"].shape[1]
            logger.info(f"Input token count: {input_token_count} (will skip these when streaming)")

            # Setup streamer
            streamer = TokenIteratorStreamer(
                timeout=30.0,
                cancellation_event=cancellation_event,
                processor=self.processor,
                input_token_count=input_token_count,
            )
            generation_kwargs["streamer"] = streamer

            # Run generation in executor to avoid blocking event loop
            loop = asyncio.get_event_loop()

            def _generate():
                """Run model.generate() in a thread."""
                with torch.no_grad():
                    return self.model.generate(**generation_kwargs)

            # Check for cancellation before starting
            if cancellation_event and cancellation_event.is_set():
                logger.info("Generation cancelled before starting")
                return

            # Start generation in a background thread
            gen_future = loop.run_in_executor(None, _generate)

            # Consume tokens from streamer
            generated_ids_list = []
            text_token_buffer = []
            yielded_text = ""

            # NOTE: input_token_count already calculated above before streamer creation
            # Streamer will skip the first N tokens at source (in put() method)
            # We also check here as defense-in-depth

            # Use audio IDs to filter delimiters from response
            audio_start_id, audio_end_id = self.processor.get_audio_special_token_ids()

            # Debug counters
            text_chunks_yielded = 0
            audio_codes_yielded = 0

            # Better approach for async environment:
            stop_text = False
            stop_audio = False

            # ===== AUDIO STREAMING OPTIMIZATION =====
            # This section implements incremental audio decoding to minimize latency.
            # Key improvements:
            # 1. Small chunk size (30 tokens) = ~0.2s of audio per chunk
            # 2. Async decoding in thread pool (prevents blocking text streaming)
            # 3. Immediate yield after each chunk decodes
            # Expected latency: First audio chunk arrives 0.2-0.5s after generation starts
            # (vs 5-30s delay if we waited for full response completion)
            audio_token_buffer = []
            audio_chunk_size = 30  # Tokens per chunk (lower = faster start, more overhead)

            # Get talker for decoding
            talker = getattr(self.model, "talker", None)
            if should_generate_audio and talker is None:
                logger.warning("⚠️ Audio generation requested but model has no talker component!")
            elif should_generate_audio:
                logger.info(
                    f"✅ Talker available for incremental audio decoding (chunk_size={audio_chunk_size})"
                )

            while not (stop_text and stop_audio):
                # Check for cancellation
                if cancellation_event and cancellation_event.is_set():
                    logger.info("Streaming cancelled by client")
                    streamer.end()
                    break

                try:
                    # Non-blocking check for TEXT tokens
                    got_text = False
                    if not stop_text:
                        try:
                            # 0.05s timeout for better responsiveness? No, nowait is better to not block audio
                            res = streamer.token_queue.get_nowait()
                            if res == streamer.stop_signal:
                                logger.debug("Received stop signal from text queue")
                                stop_text = True
                            else:
                                token_id, global_count = res
                                got_text = True

                                # CRITICAL FIX: Skip input tokens to avoid echoing the prompt
                                if global_count <= input_token_count:
                                    continue

                                if token_id in (audio_start_id, audio_end_id):
                                    pass
                                else:
                                    generated_ids_list.append(token_id)
                                    text_token_buffer.append(token_id)
                                    new_text = hf_processor.tokenizer.decode(
                                        text_token_buffer, skip_special_tokens=True
                                    )

                                    # FILTER: Remove unwanted audio placeholder text (English and Chinese)
                                    # The model sometimes generates this text description despite instructions
                                    new_text = re.sub(r"\(🔊.*?\)", "", new_text)  # (🔊 ...)
                                    new_text = re.sub(
                                        r"\*\*Audio:\*\*\s*\[.*?\]", "", new_text
                                    )  # **Audio:** [...]
                                    new_text = re.sub(
                                        r"\[(播放|音频|Audio).*?\]",
                                        "",
                                        new_text,
                                        flags=re.IGNORECASE,
                                    )  # [播放...] or [Audio...]
                                    new_text = re.sub(
                                        r"（.*?播放.*?）", "", new_text
                                    )  # Chinese parentheses
                                    new_text = (
                                        new_text.strip()
                                    )  # Clean up any leading/trailing whitespace

                                    if len(new_text) > len(yielded_text):
                                        delta = new_text[len(yielded_text) :]
                                        if delta:
                                            text_chunks_yielded += 1
                                            logger.info(
                                                f"✅ Yielding TEXT chunk #{text_chunks_yielded}: {repr(delta[:50])}"
                                            )
                                            yield {"type": "text", "content": delta}
                                            yielded_text = new_text
                        except queue.Empty:
                            pass

                    # Non-blocking check for AUDIO tokens
                    got_audio = False
                    if not stop_audio:
                        try:
                            res = streamer.audio_queue.get_nowait()
                            if res == streamer.stop_signal:
                                logger.debug("Received stop signal from audio queue")
                                stop_audio = True
                            else:
                                audio_token_id, global_count = res
                                got_audio = True

                                # CRITICAL FIX: Skip input tokens to avoid echoing input audio
                                if global_count <= input_token_count:
                                    continue

                                audio_token_buffer.append(audio_token_id)
                                audio_codes_yielded += 1

                                # Incremental Audio Decoding
                                # OPTIMIZATION: Decode and yield immediately when chunk is ready
                                if talker and len(audio_token_buffer) >= audio_chunk_size:
                                    chunk_num = audio_codes_yielded // audio_chunk_size
                                    logger.info(
                                        f"🎵 Decoding audio chunk #{chunk_num} ({len(audio_token_buffer)} tokens)"
                                    )

                                    try:
                                        # Run decoding in executor to prevent blocking
                                        # This allows text tokens to continue streaming while audio decodes
                                        loop = asyncio.get_event_loop()

                                        def _decode_audio_sync():
                                            """Synchronous audio decode in thread pool"""
                                            codes_tensor = torch.tensor(
                                                [audio_token_buffer], device=self.model.device
                                            )
                                            return talker.decode(codes_tensor)

                                        # Decode in background thread
                                        decoded_output = await loop.run_in_executor(
                                            None, _decode_audio_sync
                                        )

                                        decoded_audio = None
                                        if isinstance(decoded_output, torch.Tensor):
                                            decoded_audio = decoded_output
                                        elif isinstance(decoded_output, dict):
                                            decoded_audio = decoded_output.get(
                                                "audio_values", decoded_output.get("audio")
                                            )

                                        if decoded_audio is not None:
                                            # Convert to WAV/Base64 (also in executor to avoid blocking)
                                            def _encode_wav_sync():
                                                audio_np = decoded_audio.detach().cpu().numpy()
                                                if audio_np.ndim == 2:
                                                    audio_np = audio_np[0]

                                                import io

                                                import soundfile as sf

                                                buffer = io.BytesIO()
                                                sample_rate = (
                                                    get_config().transformers.audio_sample_rate
                                                )
                                                sf.write(
                                                    buffer, audio_np, sample_rate, format="WAV"
                                                )
                                                return (
                                                    base64.b64encode(buffer.getvalue()).decode(
                                                        "ascii"
                                                    ),
                                                    sample_rate,
                                                    len(audio_np) / sample_rate,
                                                )

                                            (
                                                audio_b64,
                                                sample_rate,
                                                duration,
                                            ) = await loop.run_in_executor(None, _encode_wav_sync)

                                            logger.info(
                                                f"   ✅ Chunk #{chunk_num} encoded: {duration:.2f}s audio, yielding immediately"
                                            )

                                            yield {
                                                "type": "audio",
                                                "content": audio_b64,
                                                "format": "wav",
                                                "sample_rate": sample_rate,
                                                "final": False,
                                            }
                                        else:
                                            logger.warning(
                                                f"   ⚠️ Chunk #{chunk_num} decode returned no audio"
                                            )

                                        # Clear buffer after successful decode
                                        audio_token_buffer = []

                                    except Exception as e:
                                        logger.error(
                                            f"❌ Failed to decode audio chunk #{chunk_num}: {e}"
                                        )
                                        import traceback

                                        logger.error(traceback.format_exc())
                                        # Clear buffer to avoid getting stuck
                                        audio_token_buffer = []

                                # yield {"type": "audio_code", "content": audio_token_id}
                        except queue.Empty:
                            pass

                    # Exit condition: future is done and both queues empty
                    if not got_text and not got_audio:
                        if gen_future.done():
                            # Final drain
                            if streamer.token_queue.empty() and streamer.audio_queue.empty():
                                break

                        await asyncio.sleep(0.01)

                except Exception as e:
                    logger.error(f"Error during streaming loop: {e}")
                    break

            # Flush remaining audio buffer
            if talker and audio_token_buffer:
                logger.info(f"🎵 Flushing final audio chunk of {len(audio_token_buffer)} tokens")
                try:
                    loop = asyncio.get_event_loop()

                    def _decode_final_sync():
                        codes_tensor = torch.tensor([audio_token_buffer], device=self.model.device)
                        return talker.decode(codes_tensor)

                    decoded_output = await loop.run_in_executor(None, _decode_final_sync)

                    decoded_audio = None
                    if isinstance(decoded_output, torch.Tensor):
                        decoded_audio = decoded_output
                    elif isinstance(decoded_output, dict):
                        decoded_audio = decoded_output.get(
                            "audio_values", decoded_output.get("audio")
                        )

                    if decoded_audio is not None:

                        def _encode_final_wav():
                            audio_np = decoded_audio.detach().cpu().numpy()
                            if audio_np.ndim == 2:
                                audio_np = audio_np[0]
                            import io

                            import soundfile as sf

                            buffer = io.BytesIO()
                            sample_rate = get_config().transformers.audio_sample_rate
                            sf.write(buffer, audio_np, sample_rate, format="WAV")
                            return base64.b64encode(buffer.getvalue()).decode("ascii"), sample_rate

                        audio_b64, sample_rate = await loop.run_in_executor(None, _encode_final_wav)

                        logger.info("   ✅ Final audio chunk encoded and yielded")

                        yield {
                            "type": "audio",
                            "content": audio_b64,
                            "format": "wav",
                            "sample_rate": sample_rate,
                            "final": True,
                        }
                except Exception as e:
                    logger.error(f"Failed to flush audio buffer: {e}")

            # Log generation summary
            logger.info(
                f"📊 Generation complete: "
                f"{text_chunks_yielded} text chunks, "
                f"{audio_codes_yielded} audio codes, "
                f"total_tokens={len(generated_ids_list)}"
            )

            # Flush any remaining text in buffer
            if text_token_buffer:
                new_text = hf_processor.tokenizer.decode(
                    text_token_buffer, skip_special_tokens=True
                )
                if len(new_text) > len(yielded_text):
                    delta = new_text[len(yielded_text) :]
                    if delta:
                        yield {"type": "text", "content": delta}

            # Wait for generation to finish to get full outputs (especially audio)
            if not cancellation_event or not cancellation_event.is_set():
                outputs = await gen_future

                # ===== Process Outputs (Audio) =====
                # ARCHITECTURE NOTE: Sentence-level audio generation
                # Qwen3-Omni's current Transformers implementation generates audio for the
                # entire response in one batch. True streaming audio would require:
                # 1. Parallel TTS calls per sentence (loses model's voice), OR
                # 2. Model architecture changes to support incremental audio generation
                #
                # Current approach: Generate audio sentence-by-sentence sequentially.
                # This provides better UX than single large chunk but doesn't achieve
                # true parallel text+audio streaming. Future improvement: parallel TTS.

                # DEBUG: Log outputs structure
                logger.info(f"🔍 DEBUG outputs type: {type(outputs)}")
                logger.info(f"🔍 DEBUG outputs attributes: {dir(outputs)}")
                if hasattr(outputs, "__dict__"):
                    logger.info(f"🔍 DEBUG outputs.__dict__ keys: {list(outputs.__dict__.keys())}")

                # Qwen3-Omni's model.generate with return_audio=True may return a tuple (text_ids, audios)
                # or a ModelOutput object depending on transformers version and settings.
                # Handle both formats robustly.
                if isinstance(outputs, (tuple, list)):
                    full_sequences = outputs[0]
                    audios_list = outputs[1] if len(outputs) > 1 else []
                    # Safely compute length to avoid tensor boolean check
                    try:
                        aud_len_tuple = len(audios_list) if audios_list is not None else 0
                    except (TypeError, RuntimeError):
                        aud_len_tuple = (
                            1 if hasattr(audios_list, "numel") and audios_list.numel() > 0 else 0
                        )
                    logger.info(
                        f"🔍 DEBUG tuple format: sequences shape={full_sequences.shape}, audios_list len={aud_len_tuple}"
                    )
                else:
                    # Handle ModelOutput/dict-like objects
                    full_sequences = getattr(outputs, "sequences", None)
                    audios_list = getattr(outputs, "audios", [])
                    # Safely compute length to avoid tensor boolean check
                    try:
                        aud_len = len(audios_list) if audios_list is not None else 0
                    except (TypeError, RuntimeError):
                        aud_len = (
                            1 if hasattr(audios_list, "numel") and audios_list.numel() > 0 else 0
                        )
                    logger.info(
                        f"🔍 DEBUG ModelOutput format: sequences={full_sequences.shape if full_sequences is not None else None}, audios_list len={aud_len}"
                    )

                # CRITICAL FIX: Check if we have audio even if audios_list is empty
                # The talker component might not be returning decoded audio in audios_list
                # We need to manually decode audio codes from the generated sequence
                # FIX: Compute length safely to avoid tensor boolean evaluation error
                audios_list_len = 0
                if audios_list is not None:
                    try:
                        audios_list_len = len(audios_list)
                    except (TypeError, RuntimeError):
                        # Handle scalar tensors or tensors where len() is ambiguous
                        if hasattr(audios_list, "numel") and audios_list.numel() > 0:
                            # If it's a single tensor representing one audio, treat as 1 item
                            audios_list_len = 1
                        else:
                            audios_list_len = 0

                logger.info(
                    f"🔍 Audio check: should_generate_audio={should_generate_audio}, audios_list len={audios_list_len}"
                )

                # CRITICAL: Only process post-generation audio if we DID NOT stream it incrementally
                # If audio_codes_yielded > 0, we already decoded and yielded audio in the streaming loop
                if (
                    full_sequences is not None
                    and should_generate_audio
                    and audio_codes_yielded == 0
                ):
                    # Extract generated tokens (skip input tokens)
                    input_len = inputs["input_ids"].shape[1]
                    generated_ids = full_sequences[0, input_len:]

                    # Get audio special token IDs
                    audio_start_id, audio_end_id = self.processor.get_audio_special_token_ids()

                    # Find audio segments in generated tokens
                    audio_segments = []
                    current_pos = 0
                    while current_pos < len(generated_ids):
                        token_id = generated_ids[current_pos].item()
                        if token_id == audio_start_id:
                            audio_end_pos = current_pos + 1
                            while audio_end_pos < len(generated_ids):
                                if generated_ids[audio_end_pos].item() == audio_end_id:
                                    audio_segments.append((current_pos, audio_end_pos + 1))
                                    current_pos = audio_end_pos + 1
                                    break
                                audio_end_pos += 1
                            else:
                                current_pos += 1
                        else:
                            current_pos += 1

                    logger.info(
                        f"🔍 Found {len(audio_segments)} audio segments in generated tokens"
                    )

                    # If we have audio segments but no decoded audio, manually decode
                    if len(audio_segments) > 0 and audios_list_len == 0:
                        logger.warning(
                            f"⚠️ {len(audio_segments)} Audio segments found but audios_list is empty - Attempting manual decoding"
                        )

                        talker = getattr(self.model, "talker", None)
                        logger.info(f"   Talker component available: {talker is not None}")

                        # Try to manually decode audio codes using the talker
                        if talker is not None and hasattr(talker, "decode"):
                            logger.info("🔧 Starting manual audio decoding loop...")
                            try:
                                # Extract audio codes from segments
                                for seg_idx, (seg_start, seg_end) in enumerate(audio_segments):
                                    # Get audio codes (tokens between start and end, excluding delimiters)
                                    # seg_start points to audio_start_id, seg_end points to NEXT token after audio_end_id
                                    # so the block is [seg_start:seg_end]
                                    # We want content inside: [seg_start+1 : seg_end-1]

                                    audio_codes = generated_ids[seg_start + 1 : seg_end - 1]
                                    logger.info(
                                        f"   Segment {seg_idx}: {len(audio_codes)} audio codes"
                                    )

                                    if len(audio_codes) == 0:
                                        logger.warning(f"   Segment {seg_idx} is empty, skipping")
                                        continue

                                    # Codes need to be [batch, seq_len] -> [1, len]
                                    codes_tensor = audio_codes.unsqueeze(0).to(self.model.device)

                                    logger.info(
                                        f"   Invoking talker.decode on shape {codes_tensor.shape}"
                                    )
                                    # talker.decode returns a dict in recent versions, or tensor
                                    decoded_output = talker.decode(codes_tensor)

                                    decoded_audio = None
                                    if isinstance(decoded_output, torch.Tensor):
                                        decoded_audio = decoded_output
                                    elif isinstance(decoded_output, dict):
                                        if "audio_values" in decoded_output:
                                            decoded_audio = decoded_output["audio_values"]
                                        elif "audio" in decoded_output:
                                            decoded_audio = decoded_output["audio"]

                                    if decoded_audio is not None:
                                        if audios_list is None:
                                            audios_list = []
                                        elif isinstance(audios_list, torch.Tensor):
                                            # If it was a tensor (e.g. empty or previous failure), reset to list
                                            audios_list = []

                                        audios_list.append(decoded_audio)
                                        audios_list_len += 1  # Update length tracker
                                        logger.info(
                                            f"   ✅ Decoded segment {seg_idx}: shape {decoded_audio.shape}"
                                        )
                                    else:
                                        logger.warning(
                                            f"   ❌ Talker decode returned unknown format: {type(decoded_output)}"
                                        )
                                        logger.warning(
                                            f"   Output keys: {decoded_output.keys() if isinstance(decoded_output, dict) else 'N/A'}"
                                        )
                            except Exception as e:
                                logger.error(f"   ❌ Manual audio decoding failed: {e}")
                                import traceback

                                logger.error(traceback.format_exc())
                        else:
                            logger.error(
                                "   ❌ Cannot manually decode: Model has no 'talker' or talker has no 'decode' method"
                            )

                    # Yield audio chunks if we have decoded audio
                    # FIX: Use the pre-computed length to avoid tensor boolean checks
                    if audios_list_len > 0:
                        logger.info(f"🎵 Yielding {audios_list_len} decoded audio chunks")

                        import io

                        import soundfile as sf

                        # Iterate over available audio chunks directly
                        # We use audio_segments only for logging if available
                        for i in range(audios_list_len):
                            # Try to match with text segment if possible for logging
                            seg_info = ""
                            if i < len(audio_segments):
                                seg_start, seg_end = audio_segments[i]
                                seg_info = f" (matched text segment {seg_start}-{seg_end})"

                            # Handle list vs tensor access if needed, but audios_list should be iterable
                            # If it's a tensor, indexing works too
                            audio_tensor = audios_list[i]

                            # Convert tensor to WAV bytes and base64 encode
                            try:
                                audio_np = audio_tensor.detach().cpu().numpy()  # Ensure detach
                                if audio_np.ndim == 2:
                                    audio_np = audio_np[0]

                                buffer = io.BytesIO()
                                sample_rate = get_config().transformers.audio_sample_rate
                                sf.write(buffer, audio_np, sample_rate, format="WAV")
                                audio_bytes = buffer.getvalue()
                                audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

                                logger.info(
                                    f"   Audio chunk {i}: {len(audio_bytes)} bytes, {audio_np.shape[0] / sample_rate:.2f}s duration{seg_info}"
                                )

                                yield {
                                    "type": "audio",
                                    "content": audio_b64,
                                    "format": "wav",
                                    "sample_rate": sample_rate,
                                    "final": True,
                                }
                            except Exception as e:
                                logger.error(f"   ❌ Failed to encode audio chunk {i}: {e}")
                    else:
                        if should_generate_audio:
                            logger.warning("⚠️ Should generate audio but no audio chunks produced")

        finally:
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.unlink(temp_audio_file)

    async def stream_generate_with_session(
        self,
        prompt: str,
        session_id: str,
        config: Optional[GenerationConfig] = None,
        cancellation_event: Optional[asyncio.Event] = None,
        audio_input: Optional[Any] = None,
    ) -> AsyncIterator[Union[str, dict[str, Any]]]:
        """
        Generate tokens with session history.
        """
        if not self.session_manager:
            logger.warning("Session manager not initialized, falling back to stateless generation")
            async for x in self.stream_generate(
                prompt, config, None, audio_input, None, cancellation_event
            ):
                yield x
            return

        session = self.session_manager.get_or_create_session(session_id)

        async with session.lock:
            # Prepare current user message
            temp_files_to_cleanup = []
            if audio_input:
                request_id = str(uuid.uuid4())
                decoded_path = self._decode_audio_input(audio_input, request_id)
                if decoded_path:
                    if decoded_path.startswith("/tmp/"):
                        temp_files_to_cleanup.append(decoded_path)
                    current_user_message = {
                        "role": "user",
                        "content": [
                            {"type": "audio", "audio": decoded_path},
                            {"type": "text", "text": prompt},
                        ],
                    }
                else:
                    current_user_message = {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}],
                    }
            else:
                current_user_message = {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }

            # Build message list from history + current message
            # Note: We append to session.messages AFTER generation to ensure
            # we only store successful turns or at least have the full content.
            messages_list = session.messages + [current_user_message]

            # Accumulators for history
            response_text_parts = []

            try:
                async for chunk in self.stream_generate(
                    prompt=prompt,
                    config=config,
                    request_id=None,
                    audio_input=None,  # Already handled in messages_list
                    multi_modal_data=None,
                    cancellation_event=cancellation_event,
                    messages_list=messages_list,
                ):
                    yield chunk

                    # Accumulate for history
                    if isinstance(chunk, dict):
                        if chunk.get("type") == "text":
                            response_text_parts.append(chunk.get("content", ""))

                # Update session history ONLY if not cancelled
                if cancellation_event and cancellation_event.is_set():
                    logger.info(
                        f"[{session_id}] Interrupted: Not saving partial response to history"
                    )
                else:
                    response_text = "".join(response_text_parts).strip()
                    if response_text:
                        # 1. Add user message to history
                        user_content_for_history = [{"type": "text", "text": prompt}]
                        if audio_input:
                            user_content_for_history.insert(
                                0, {"type": "text", "text": "[Audio input]"}
                            )

                        self.session_manager.add_message(
                            session_id, "user", user_content_for_history
                        )

                        # 2. Add assistant message to history
                        # Use simple string for text-only assistant responses to avoid template confusion
                        logger.info(
                            f"[{session_id}] Saving assistant response to history ({len(response_text)} chars): {repr(response_text[:100])}"
                        )
                        self.session_manager.add_message(session_id, "assistant", response_text)
                    else:
                        logger.warning(f"[{session_id}] Empty response, not saving to history")

            finally:
                # Cleanup temporary audio files to prevent disk leaks
                for temp_file in temp_files_to_cleanup:
                    try:
                        if os.path.exists(temp_file):
                            os.unlink(temp_file)
                            logger.debug(f"Cleaned up temporary audio file: {temp_file}")
                    except Exception as e:
                        logger.warning(f"Failed to cleanup temp file {temp_file}: {e}")
