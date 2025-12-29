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
Async gRPC Server implementing StreamDirectRawPredict for Vertex AI with Hugging Face Transformers.

This module provides the gRPC servicer that implements the Vertex AI
PredictionService interface using Hugging Face Transformers for Qwen3-Omni inference.

Key features:
- Bi-directional streaming support via grpc.aio
- Integration with Qwen3OmniMoeForConditionalGeneration for multimodal generation
- Native audio output support via talker component
- Custom method routing
- JSON-over-bytes protocol
"""

import asyncio
import json
import logging
import multiprocessing
import signal
import threading
from collections.abc import AsyncIterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable, Optional

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

# Set start method to spawn BEFORE any CUDA/torch imports to avoid
# "Cannot re-initialize CUDA in forked subprocess" error with PyTorch tensor parallelism.
# This must be done before any module imports torch or transformers.
try:
    current_method = multiprocessing.get_start_method(allow_none=True)
    if current_method != "spawn":
        multiprocessing.set_start_method("spawn", force=True)
except RuntimeError as e:
    # Log at import time - will appear early in container logs
    import sys

    print(f"WARNING: Failed to set multiprocessing start method to 'spawn': {e}", file=sys.stderr)
    print(f"Current method: {multiprocessing.get_start_method(allow_none=True)}", file=sys.stderr)

from ..config import get_config
from ..proto import prediction_service_pb2, prediction_service_pb2_grpc
from .inference_engine import GenerationConfig, StreamingInferenceEngine
from .session_manager import SessionManager

logger = logging.getLogger(__name__)


# Error codes for structured error responses
class ErrorCode:
    """Standardized error codes for client handling."""

    INVALID_JSON = "INVALID_JSON"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    INVALID_AUDIO = "INVALID_AUDIO"
    AUDIO_TOO_LARGE = "AUDIO_TOO_LARGE"
    MISSING_PROMPT = "MISSING_PROMPT"
    GENERATION_FAILED = "GENERATION_FAILED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


def create_error_response(code: str, message: str, details: dict = None) -> dict:
    """Create a structured error response.

    Args:
        code: Error code from ErrorCode class
        message: Human-readable error message
        details: Optional additional details

    Returns:
        Structured error dict for JSON serialization
    """
    error = {
        "error": {
            "code": code,
            "message": message,
        }
    }
    if details:
        error["error"]["details"] = details
    return error


def validate_base64(data: str, max_size: int = None) -> tuple[bool, str]:
    """Validate base64 encoded data.

    Args:
        data: Base64 encoded string
        max_size: Maximum decoded size in bytes (optional)

    Returns:
        Tuple of (is_valid, error_message)
    """
    import base64

    if not data:
        return False, "Empty data"

    try:
        # Check for valid base64 characters
        decoded = base64.b64decode(data, validate=True)

        if max_size and len(decoded) > max_size:
            return False, f"Decoded size ({len(decoded)} bytes) exceeds limit ({max_size} bytes)"

        return True, ""
    except Exception as e:
        return False, f"Invalid base64 encoding: {str(e)}"


def _deserialize_noop(data):
    """No-op deserializer to pass raw bytes to the handler."""
    return data


def _serialize_response(response_obj):
    """Serialize response for Vertex AI StreamDirectRawPredict."""
    if isinstance(response_obj, bytes):
        wrapped = prediction_service_pb2.StreamDirectRawPredictResponse(output=response_obj)
        return wrapped.SerializeToString()
    return response_obj.SerializeToString()


def _serialize_response_with_type(response_obj):
    """Serialize response for Vertex AI StreamDirectRawPredict, handling dicts."""
    if isinstance(response_obj, bytes):
        wrapped = prediction_service_pb2.StreamDirectRawPredictResponse(output=response_obj)
        return wrapped.SerializeToString()
    elif isinstance(response_obj, dict):
        # JSON-over-bytes for structured text/audio
        # Ensure 'content' is base64 encoded if it's bytes?
        # Actually, for "bytes" output in JSON, we usually base64 encode it.
        # But if we just dump it, json.dumps fails on bytes.
        import base64

        if "content" in response_obj and isinstance(response_obj["content"], bytes):
            # Encode audio bytes to base64 string for JSON transport
            response_obj["content"] = base64.b64encode(response_obj["content"]).decode("ascii")

        json_bytes = json.dumps(response_obj).encode("utf-8")
        wrapped = prediction_service_pb2.StreamDirectRawPredictResponse(output=json_bytes)
        return wrapped.SerializeToString()

    return response_obj.SerializeToString()


def _add_PredictionServiceServicer_to_server_debug(servicer, server):
    """Custom registration with proper serialization for Vertex AI.

    IMPORTANT: Vertex AI custom containers must use the service name:
    - google.cloud.aiplatform.container.v1.PredictionService (for streaming)
    We also register the standard v1 service for compatibility.
    """
    rpc_method_handlers = {
        "StreamDirectRawPredict": grpc.stream_stream_rpc_method_handler(
            servicer.StreamDirectRawPredict,
            request_deserializer=_deserialize_noop,
            response_serializer=_serialize_response_with_type,
        ),
        "StreamPredict": grpc.stream_stream_rpc_method_handler(
            servicer.StreamPredict,
            request_deserializer=prediction_service_pb2.RawPredictRequest.FromString,
            response_serializer=prediction_service_pb2.RawPredictResponse.SerializeToString,
        ),
    }
    # Register under the container-specific service name (required by Vertex AI)
    container_handler = grpc.method_handlers_generic_handler(
        "google.cloud.aiplatform.container.v1.PredictionService", rpc_method_handlers
    )
    # Also register under standard v1 name for SDK compatibility
    standard_handler = grpc.method_handlers_generic_handler(
        "google.cloud.aiplatform.v1.PredictionService", rpc_method_handlers
    )
    server.add_generic_rpc_handlers((container_handler, standard_handler))


class QwenPredictionServicer(prediction_service_pb2_grpc.PredictionServiceServicer):
    """
    Async gRPC Servicer implementing StreamDirectRawPredict.
    """

    def __init__(
        self,
        engine: StreamingInferenceEngine,
        default_max_tokens: int = 1024,
        default_temperature: float = 0.7,
        session_manager: Optional[SessionManager] = None,
    ):
        self.engine = engine
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.session_manager = session_manager

        self._method_handlers: dict[str, Callable] = {
            # Default streaming handler (recommended)
            "StreamDirectRawPredict": self._handle_default,
            # Legacy/custom handlers
            "/qwen.QwenService/Generate": self._handle_qwen_generate,
            "/custom.CustomPredictor/CustomPredict": self._handle_custom_predict,
        }

    async def StreamDirectRawPredict(
        self,
        request_iterator: AsyncIterator[prediction_service_pb2.StreamDirectRawPredictRequest],
        context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[prediction_service_pb2.StreamDirectRawPredictResponse]:
        """Handle bidirectional streaming prediction requests asynchronously."""
        try:
            # Track active cancellation events
            current_cancel_event = None

            # Callback for cancellation not strictly needed with async iterator handling
            # but good for explicit signalling if we had background tasks.

            async for request_item in request_iterator:
                # Parse request
                if isinstance(request_item, bytes):
                    try:
                        request = prediction_service_pb2.StreamDirectRawPredictRequest()
                        request.ParseFromString(request_item)
                    except Exception as e:
                        logger.debug(
                            f"Failed to parse as protobuf message: {e}, treating as raw bytes"
                        )
                        request = prediction_service_pb2.StreamDirectRawPredictRequest(
                            endpoint="", method_name="", input=request_item
                        )
                else:
                    request = request_item

                if not request.input:
                    continue

                # Validate input size using centralized config
                from ..config import get_config

                app_config = get_config()
                max_input_size = app_config.inference.max_input_size
                if len(request.input) > max_input_size:
                    logger.error(f"Input payload too large: {len(request.input)} bytes")
                    error_resp = create_error_response(
                        ErrorCode.PAYLOAD_TOO_LARGE,
                        f"Input payload too large: {len(request.input)} bytes",
                        {"max_size": max_input_size, "actual_size": len(request.input)},
                    )
                    # Yield error response before aborting
                    yield error_resp
                    await context.abort(
                        grpc.StatusCode.INVALID_ARGUMENT,
                        f"Input payload too large: {len(request.input)} bytes (max: {max_input_size})",
                    )
                    break  # Exit the async for loop after abort

                # Cancel any ongoing generation from previous request
                # In true bidi streaming, new user input interrupts previous generation
                if current_cancel_event is not None and not current_cancel_event.is_set():
                    logger.info("New request received - cancelling previous generation")
                    current_cancel_event.set()

                # Create new cancellation event for this request
                current_cancel_event = asyncio.Event()

                # Log routing decision
                logger.info(
                    f"Received request: method_name='{request.method_name}', input_size={len(request.input)} bytes"
                )

                if request.method_name and request.method_name in self._method_handlers:
                    logger.info(f"Routing to custom handler: {request.method_name}")
                    handler = self._method_handlers[request.method_name]
                    async for response in handler(request.input, context, current_cancel_event):
                        yield response
                else:
                    logger.info("Using default handler")
                    async for response in self._handle_default(
                        request.input, context, current_cancel_event
                    ):
                        yield response

        except asyncio.CancelledError:
            logger.info("Stream cancelled by client")
            if current_cancel_event is not None:
                current_cancel_event.set()
        except Exception as e:
            logger.exception(f"Error during streaming: {e}")
            await context.abort(grpc.StatusCode.INTERNAL, f"Internal error: {str(e)}")

    async def _handle_default(
        self,
        input_bytes: bytes,
        context: grpc.aio.ServicerContext,
        cancellation_event: asyncio.Event,
    ) -> AsyncIterator[bytes]:  # Yields bytes which are wrapped by serializer
        """Default handler: JSON-based text generation."""
        from ..config import get_config

        config = get_config()

        # Parse JSON payload
        try:
            payload = json.loads(input_bytes.decode("utf-8"))
        except json.JSONDecodeError as e:
            error_resp = create_error_response(
                ErrorCode.INVALID_JSON,
                f"Invalid JSON payload: {str(e)}",
                {"position": e.pos, "line": e.lineno},
            )
            yield error_resp
            return
        except UnicodeDecodeError as e:
            error_resp = create_error_response(
                ErrorCode.INVALID_JSON, f"Invalid UTF-8 encoding: {str(e)}"
            )
            yield error_resp
            return

        prompt = payload.get("prompt", "")
        # Fallback to 'text' field if 'prompt' is missing
        if not prompt:
            prompt = payload.get("text", "")

        # Validate prompt is present
        if not prompt:
            error_resp = create_error_response(
                ErrorCode.MISSING_PROMPT, "Missing required field: 'prompt' or 'text'"
            )
            yield error_resp
            return

        session_id = payload.get("session_id", "default")
        parameters = payload.get("parameters", {})
        audio_input = payload.get("audio")

        # NEW: Allow client to control audio generation
        # Defaults to True if not specified to enable rich multimodal output (Text + Audio)
        return_audio = payload.get("return_audio", parameters.get("return_audio", True))

        # Validate audio input if present
        if audio_input and isinstance(audio_input, str):
            is_valid, error_msg = validate_base64(
                audio_input, max_size=config.inference.max_audio_size
            )
            if not is_valid:
                error_resp = create_error_response(
                    ErrorCode.INVALID_AUDIO
                    if "Invalid base64" in error_msg
                    else ErrorCode.AUDIO_TOO_LARGE,
                    f"Audio validation failed: {error_msg}",
                    {"max_audio_size": config.inference.max_audio_size},
                )
                yield error_resp
                return

        # Validate and cap max_tokens using centralized config
        max_tokens_limit = config.inference.max_tokens_limit
        requested_max_tokens = parameters.get("max_tokens", self.default_max_tokens)
        max_tokens = min(requested_max_tokens, max_tokens_limit)

        if requested_max_tokens > max_tokens_limit:
            logger.warning(
                f"Requested max_tokens ({requested_max_tokens}) exceeds limit, "
                f"capping to {max_tokens_limit}"
            )

        # Get default speaker from configuration
        from src.config import get_config

        app_config = get_config()
        default_speaker = getattr(app_config.transformers, "default_speaker", None)

        gen_config = GenerationConfig(
            max_tokens=max_tokens,
            temperature=parameters.get("temperature", self.default_temperature),
            top_k=parameters.get("top_k", 40),
            top_p=parameters.get("top_p", 0.95),
            repetition_penalty=parameters.get("repetition_penalty", 1.0),
            return_audio=return_audio,  # NEW: Enable/disable audio generation
            speaker=parameters.get(
                "speaker", default_speaker
            ),  # Voice persona (Ethan, Chelsie, Aiden)
        )

        token_count = 0
        generation_success = False
        try:
            if self.session_manager:
                stream = self.engine.stream_generate_with_session(
                    prompt, session_id, gen_config, cancellation_event, audio_input=audio_input
                )
            else:
                stream = self.engine.stream_generate(
                    prompt,
                    gen_config,
                    audio_input=audio_input,
                    cancellation_event=cancellation_event,
                )

            async for chunk in stream:
                # Chunk is now expected to be a dict or string
                if isinstance(chunk, str):
                    # Legacy fallback
                    yield {"type": "text", "content": chunk}
                    token_count += 1
                else:
                    yield chunk
                    token_count += 1

            # Only mark as successful if we completed the stream without errors
            generation_success = True

        except Exception as e:
            logger.error(f"Generation error: {e}")
            raise

        # Only send [DONE] marker on successful completion (not on error)
        if generation_success:
            logger.info(f"Generated {token_count} tokens for session {session_id}")
            yield b"\n[DONE]\n"

    async def _handle_qwen_generate(self, input_bytes, context, cancellation_event):
        async for x in self._handle_default(input_bytes, context, cancellation_event):
            yield x

    async def _handle_custom_predict(self, input_bytes, context, cancellation_event):
        yield b"Custom response\n"
        async for x in self._handle_default(input_bytes, context, cancellation_event):
            yield x


class HealthCheckHandler(BaseHTTPRequestHandler):
    """HTTP handler for health check endpoints.

    Endpoints:
    - GET /health or /: Liveness check - container is running
    - GET /ready: Readiness check - model is loaded and ready for inference
    - GET /status: Detailed status including model info
    - GET /audio/status: Audio generation status
    - POST /audio/enable: Enable audio generation globally
    - POST /audio/disable: Disable audio generation globally
    """

    # Class-level reference to server for readiness checks
    _server_ref = None

    def do_GET(self):
        if self.path == "/health" or self.path == "/":
            # Liveness: container is alive
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "healthy", "check": "liveness"}')

        elif self.path == "/ready":
            # Readiness: model is loaded and ready
            is_ready = self._check_model_ready()
            if is_ready:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ready", "check": "readiness"}')
            else:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"status": "not_ready", "check": "readiness", "reason": "model_loading"}'
                )

        elif self.path == "/status":
            # Detailed status
            status = self._get_detailed_status()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(status).encode("utf-8"))

        elif self.path == "/audio/status":
            # Audio generation status
            audio_status = self._get_audio_status()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(audio_status).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        """Handle POST requests for audio control."""
        if self.path == "/audio/enable":
            success = self._set_audio_enabled(True)
            if success:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"status": "success", "audio_enabled": true, "message": "Audio generation enabled"}'
                )
            else:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "error", "message": "Failed to enable audio"}')

        elif self.path == "/audio/disable":
            success = self._set_audio_enabled(False)
            if success:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    b'{"status": "success", "audio_enabled": false, "message": "Audio generation disabled"}'
                )
            else:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "error", "message": "Failed to disable audio"}')

        else:
            self.send_response(404)
            self.end_headers()

    def _check_model_ready(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        if self._server_ref is None:
            return False
        if self._server_ref.engine is None:
            return False
        return self._server_ref.engine._loaded

    def _get_detailed_status(self) -> dict:
        """Get detailed server status."""
        status = {
            "status": "healthy",
            "model": {
                "loaded": False,
                "path": None,
            },
            "sessions": {
                "active": 0,
                "max": 0,
            },
        }

        if self._server_ref:
            if self._server_ref.engine:
                status["model"]["loaded"] = self._server_ref.engine._loaded
                status["model"]["path"] = self._server_ref.engine.model_path

            if self._server_ref.session_manager:
                status["sessions"]["active"] = len(self._server_ref.session_manager._sessions)
                status["sessions"]["max"] = self._server_ref.session_manager.max_sessions

        return status

    def _get_audio_status(self) -> dict:
        """Get current audio generation status."""
        status = {
            "audio_enabled": False,
            "model_supports_audio": False,
        }

        if self._server_ref and self._server_ref.engine:
            # Check if engine has audio_enabled attribute (runtime toggle)
            status["audio_enabled"] = getattr(self._server_ref.engine, "audio_enabled", True)

            # Check if model has talker component
            if hasattr(self._server_ref.engine, "model") and self._server_ref.engine.model:
                has_talker = (
                    hasattr(self._server_ref.engine.model, "talker")
                    and self._server_ref.engine.model.talker is not None
                )
                status["model_supports_audio"] = has_talker

        return status

    def _set_audio_enabled(self, enabled: bool) -> bool:
        """Enable or disable audio generation at runtime."""
        if not self._server_ref or not self._server_ref.engine:
            return False

        try:
            # Set the runtime flag
            self._server_ref.engine.audio_enabled = enabled
            logger.info(f"Audio generation {'enabled' if enabled else 'disabled'} via HTTP API")
            return True
        except Exception as e:
            logger.error(f"Failed to set audio enabled state: {e}")
            return False

    def log_message(self, format, *args):
        pass  # Suppress default logging


class QwenGRPCServer:
    def __init__(
        self,
        model_path: Optional[str] = None,
        grpc_port: Optional[int] = None,
        health_port: Optional[int] = None,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        max_sessions: int = 100,
    ):
        config = get_config()
        self.model_path = model_path or config.model.get_model_path()
        self.grpc_port = grpc_port or config.server.grpc_port
        self.health_port = health_port or config.server.health_port
        self.device = device or config.server.device
        self.dtype = dtype or config.server.dtype
        self.max_sessions = max_sessions

        self.engine = None
        self.session_manager = None
        self.server = None

    async def start(self):
        # IMPORTANT: Start HTTP health check server FIRST before loading model
        # This allows Vertex AI to see the container is alive during long model loading
        # (Model loading can take 15-30 minutes for large models like Qwen3-Omni)
        if self.health_port:
            self._start_http_health_server()
            logger.info(
                "HTTP Health check started BEFORE model loading - container will respond to health checks"
            )

        self.session_manager = SessionManager(max_sessions=self.max_sessions)
        self.engine = StreamingInferenceEngine(
            model_path=self.model_path,
            device=self.device,
            dtype=self.dtype,
            session_manager=self.session_manager,
        )
        # Load engine (downloads model and initializes Transformers components)
        # Transformers model initialization loads weights and sets up the talker component.
        self.engine.load()

        self.server = grpc.aio.server()

        servicer = QwenPredictionServicer(self.engine, session_manager=self.session_manager)
        _add_PredictionServiceServicer_to_server_debug(servicer, self.server)

        # Health check (standard gRPC health)
        health_servicer = health.HealthServicer()
        health_pb2_grpc.add_HealthServicer_to_server(health_servicer, self.server)
        health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
        health_servicer.set(
            "google.cloud.aiplatform.container.prediction.v1.PredictionService",
            health_pb2.HealthCheckResponse.SERVING,
        )

        self.server.add_insecure_port(f"[::]:{self.grpc_port}")
        await self.server.start()
        logger.info(f"Async gRPC server started on port {self.grpc_port}")

        # Note: HTTP health server was already started before model loading

        await self.server.wait_for_termination()

    def _start_http_health_server(self):
        # Set server reference for health check handler to access engine state
        HealthCheckHandler._server_ref = self

        server = HTTPServer(("", self.health_port), HealthCheckHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        logger.info(f"HTTP Health check started on port {self.health_port}")
        logger.info("  Endpoints: /health (liveness), /ready (readiness), /status (detailed)")


async def main_async():
    import argparse

    config = get_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=config.model.get_model_path())
    parser.add_argument("--grpc-port", type=int, default=config.server.grpc_port)
    parser.add_argument("--health-port", type=int, default=config.server.health_port)
    parser.add_argument("--device", default=config.server.device)
    parser.add_argument("--dtype", default=config.server.dtype)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Log critical environment variables for debugging
    import os

    logger.info("=== Environment Variable Verification ===")
    for key in sorted(os.environ.keys()):
        if any(x in key for x in ("NCCL", "VLLM", "CUDA", "OMP", "HSA", "ROCR")):
            logger.info(f"  {key}={os.environ[key]}")
    logger.info("=========================================")

    server = QwenGRPCServer(
        model_path=args.model_path,
        grpc_port=args.grpc_port,
        health_port=args.health_port,
        device=args.device,
        dtype=args.dtype,
    )

    # Handle signals
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def signal_handler():
        logger.info("Shutdown signal received")
        stop_event.set()

    # Add signal handlers
    # Note: signals only work in main thread
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)

    # Run server task
    asyncio.create_task(server.start())

    # Start periodic session cleanup task
    async def cleanup_sessions_periodically():
        """Periodically clean up stale sessions to prevent memory leaks."""
        while not stop_event.is_set():
            try:
                await asyncio.sleep(300)  # Run every 5 minutes
                if server.session_manager:
                    server.session_manager.cleanup_stale_sessions()
                    logger.debug("Ran periodic session cleanup")
            except Exception as e:
                logger.error(f"Error in session cleanup task: {e}")

    cleanup_task = asyncio.create_task(cleanup_sessions_periodically())

    await stop_event.wait()
    logger.info("Stopping server...")

    # Cancel cleanup task
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass

    if server.server:
        await server.server.stop(5)


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
