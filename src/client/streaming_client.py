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
Streaming gRPC Client for Vertex AI StreamDirectRawPredict.

This module provides a client implementation for consuming the Qwen3-Omni
streaming inference endpoint deployed on Vertex AI.

Key features:
- Google Cloud authentication integration
- Bi-directional streaming support
- Configuration from environment variables via .env
- Token-by-token streaming consumption
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Callable, Optional

import grpc

# Note: Local protobuf imports are deferred to LocalStreamingClient to avoid
# conflicts with the official Google SDK (duplicate symbol error).
# StreamingPredictionClient uses the official google.cloud.aiplatform_v1 SDK.
from ..config import get_config

logger = logging.getLogger(__name__)


def safe_decode_utf8(data: bytes, fallback: str = "") -> str:
    """
    Safely decode bytes to UTF-8 string with error handling.

    Args:
        data: Bytes to decode
        fallback: Fallback string if decode fails

    Returns:
        Decoded string or fallback on error
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        logger.warning(f"UTF-8 decode error: {e}. Returning fallback.")
        return fallback
    except Exception as e:
        logger.error(f"Unexpected error decoding bytes: {e}")
        return fallback


def unwrap_if_double_wrapped(output_bytes: bytes) -> bytes:
    """
    Detect and unwrap double-wrapped protobuf responses.

    When Vertex AI double-wraps responses, the output field contains
    a serialized StreamDirectRawPredictResponse instead of raw token bytes.

    Wire format of double-wrapped:
    - Field 1 tag: 0x0A ('\\n')
    - Length: varint
    - Data: the actual token

    Returns:
        The unwrapped token bytes
    """
    if not output_bytes:
        return output_bytes

    # Check for protobuf field 1 tag (0x0A = '\\n')
    if output_bytes[0] == 0x0A and len(output_bytes) > 1:
        # Read the length (assuming simple 1-byte length for now)
        length = output_bytes[1]

        # Validate: if length matches remaining bytes, it's likely double-wrapped
        if len(output_bytes) == length + 2:
            unwrapped = output_bytes[2 : 2 + length]
            logger.debug(f"Unwrapped double-wrapped response: {output_bytes!r} -> {unwrapped!r}")
            return unwrapped

        # Handle varint length encoding for larger messages
        if output_bytes[1] & 0x80:
            # Multi-byte varint - parse it
            # Protobuf spec: max 10 bytes for 64-bit varint
            MAX_VARINT_BYTES = 10
            length = 0
            shift = 0
            idx = 1
            bytes_read = 0

            while idx < len(output_bytes) and output_bytes[idx] & 0x80:
                if bytes_read >= MAX_VARINT_BYTES:
                    # Prevent infinite loop on corrupted data
                    logger.warning(f"Varint exceeded max length ({MAX_VARINT_BYTES} bytes)")
                    break
                length |= (output_bytes[idx] & 0x7F) << shift
                shift += 7
                idx += 1
                bytes_read += 1

            if idx < len(output_bytes) and bytes_read < MAX_VARINT_BYTES:
                length |= (output_bytes[idx] & 0x7F) << shift
                idx += 1

            if len(output_bytes) == idx + length:
                unwrapped = output_bytes[idx : idx + length]
                logger.debug(f"Unwrapped varint-length response: {output_bytes!r} -> {unwrapped!r}")
                return unwrapped

    # Not double-wrapped, return as-is
    return output_bytes


@dataclass
class GenerationParameters:
    """Client-side parameters for text generation.

    Note: The server uses GenerationConfig which includes additional
    server-side options like stop_tokens. These classes are intentionally
    separate - clients specify parameters, server adds implementation details.
    """

    temperature: float = 0.7
    max_tokens: int = 1024
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0


class StreamingPredictionClient:
    """
    Client for Vertex AI StreamDirectRawPredict endpoints.

    This client uses the official Google Cloud AI Platform SDK for
    authenticated streaming prediction requests.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        credentials: Optional[object] = None,
        timeout: float = 300.0,
    ):
        """
        Initialize the streaming client.

        Args are loaded from environment/.env if not specified.

        Args:
            endpoint: Vertex AI endpoint ID or full resource name
            project: Google Cloud project ID
            location: Google Cloud region
            credentials: Optional Google Cloud credentials object
            timeout: Request timeout in seconds
        """
        config = get_config()

        self.project = project or config.gcloud.project_id
        self.location = location or config.gcloud.region
        self.timeout = timeout
        self._credentials = credentials

        # Use endpoint from env or parameter
        _endpoint = endpoint or config.deployment.endpoint_name

        # Build endpoint resource name
        if "/" in _endpoint:
            self.endpoint_name = _endpoint
        else:
            self.endpoint_name = (
                f"projects/{self.project}/locations/{self.location}/endpoints/{_endpoint}"
            )

        # Build API endpoint URL
        self.api_endpoint = f"{self.location}-aiplatform.googleapis.com"

        # Initialize client lazily
        self._client = None

    def _get_client(self):
        """Get or create the PredictionServiceClient."""
        if self._client is not None:
            return self._client

        from google.api_core.client_options import ClientOptions
        from google.cloud.aiplatform_v1 import PredictionServiceClient

        client_options = ClientOptions(
            api_endpoint=self.api_endpoint,
        )

        self._client = PredictionServiceClient(
            credentials=self._credentials,
            client_options=client_options,
        )
        return self._client

    def _create_request_generator(
        self,
        prompt: str,
        parameters: GenerationParameters,
        method_name: Optional[str] = None,
    ):
        """Create a generator that yields StreamDirectRawPredictRequest messages."""
        from google.cloud.aiplatform_v1.types import prediction_service

        payload = {
            "text": prompt,
            "parameters": {
                "temperature": parameters.temperature,
                "max_tokens": parameters.max_tokens,
                "top_k": parameters.top_k,
                "top_p": parameters.top_p,
                "repetition_penalty": parameters.repetition_penalty,
            },
        }

        # Vertex AI forwards this request to the container's gRPC method specified by method_name.
        # We route to StreamDirectRawPredict which expects StreamDirectRawPredictRequest messages
        # with endpoint, method_name, and input fields.
        _method_name = (
            method_name or "/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict"
        )
        request = prediction_service.StreamDirectRawPredictRequest(
            endpoint=self.endpoint_name,
            method_name=_method_name,
            input=json.dumps(payload).encode("utf-8"),
        )

        yield request

    def stream_generate(
        self,
        prompt: str,
        parameters: Optional[GenerationParameters] = None,
        on_token: Optional[Callable[[str], None]] = None,
        method_name: Optional[str] = None,
    ) -> Iterator[str]:
        """
        Stream tokens from the Qwen3-Omni model.

        Args:
            prompt: The input prompt text
            parameters: Generation parameters (uses defaults if None)
            on_token: Optional callback called for each token
            method_name: Optional custom method name for routing

        Yields:
            Generated tokens as strings
        """
        if parameters is None:
            parameters = GenerationParameters()

        client = self._get_client()
        request_generator = self._create_request_generator(prompt, parameters, method_name)

        try:
            response_iterator = client.stream_direct_raw_predict(
                requests=request_generator,
                timeout=self.timeout,
            )

            for response in response_iterator:
                if response.output:
                    # Unwrap if double-wrapped (fix for Vertex AI bidi streaming)
                    output_bytes = unwrap_if_double_wrapped(response.output)

                    try:
                        resp_json = json.loads(output_bytes)
                        if isinstance(resp_json, dict):
                            # Skip audio_code messages (intermediate tokens for Phase 2 vocoder)
                            if resp_json.get("type") == "audio_code":
                                continue
                            token = resp_json.get("content", "")
                            # If finished is true, we might want to stop?
                            # But standard iterator loop will finish when server closes stream.
                        else:
                            token = safe_decode_utf8(output_bytes)
                    except json.JSONDecodeError:
                        token = safe_decode_utf8(output_bytes)

                    if token and token != "[DONE]":
                        if on_token:
                            on_token(token)
                        yield token

        except grpc.RpcError as e:
            status_code = e.code()
            details = e.details()

            if status_code == grpc.StatusCode.RESOURCE_EXHAUSTED:
                logger.error(f"Resource exhausted (possibly OOM): {details}")
                raise RuntimeError(f"Model resource exhausted: {details}") from e
            elif status_code == grpc.StatusCode.UNAVAILABLE:
                logger.error(f"Service unavailable: {details}")
                raise ConnectionError(f"Service unavailable: {details}") from e
            elif status_code == grpc.StatusCode.DEADLINE_EXCEEDED:
                logger.error(f"Request timed out: {details}")
                raise TimeoutError(f"Request timed out: {details}") from e
            else:
                logger.error(f"gRPC error: {status_code} - {details}")
                raise
        except Exception as e:
            logger.error(f"Error during streaming: {e}")
            raise

    def stream_generate_cancellable(
        self,
        prompt: str,
        session_id: str,
        parameters: Optional[GenerationParameters] = None,
        on_token: Optional[Callable[[str], None]] = None,
        method_name: Optional[str] = None,
    ) -> tuple[Iterator[str], Callable[[], None]]:
        """
        Stream tokens with cancellation support for Vertex AI endpoints.

        This method enables bidirectional streaming by allowing the client
        to cancel ongoing generation by calling the returned cancel function.

        Args:
            prompt: The input prompt text
            session_id: Session identifier for KV cache persistence
            parameters: Generation parameters (uses defaults if None)
            on_token: Optional callback called for each token
            method_name: Optional custom method name for routing

        Returns:
            Tuple of (token_iterator, cancel_function)
            - token_iterator: Iterator that yields generated tokens
            - cancel_function: Callable that cancels the stream

        Example:
            >>> tokens, cancel = client.stream_generate_cancellable(
            ...     prompt="Hello",
            ...     session_id="my-session"
            ... )
            >>> for token in tokens:
            ...     print(token, end="", flush=True)
            ...     if user_interrupted:
            ...         cancel()
            ...         break
        """
        if parameters is None:
            parameters = GenerationParameters()

        client = self._get_client()

        # Create request with session_id
        from google.cloud.aiplatform_v1.types import prediction_service

        payload = {
            "text": prompt,
            "session_id": session_id,
            "parameters": {
                "temperature": parameters.temperature,
                "max_tokens": parameters.max_tokens,
                "top_k": parameters.top_k,
                "top_p": parameters.top_p,
                "repetition_penalty": parameters.repetition_penalty,
            },
        }

        _method_name = (
            method_name or "/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict"
        )

        def request_generator():
            request = prediction_service.StreamDirectRawPredictRequest(
                endpoint=self.endpoint_name,
                method_name=_method_name,
                input=json.dumps(payload).encode("utf-8"),
            )
            yield request

        # Create the RPC call
        response_iterator = client.stream_direct_raw_predict(
            requests=request_generator(),
            timeout=self.timeout,
        )

        # Cancel function
        def cancel():
            response_iterator.cancel()
            logger.info(f"Cancelled stream for session {session_id}")

        # Token generator
        def token_generator():
            try:
                for response in response_iterator:
                    if response.output:
                        output_bytes = unwrap_if_double_wrapped(response.output)
                        try:
                            resp_json = json.loads(output_bytes)
                            if isinstance(resp_json, dict):
                                # Skip audio_code messages (intermediate tokens)
                                if resp_json.get("type") == "audio_code":
                                    continue
                                token = resp_json.get("content", "")
                            else:
                                token = safe_decode_utf8(output_bytes)
                        except json.JSONDecodeError:
                            token = safe_decode_utf8(output_bytes)

                        if token and token != "[DONE]":
                            if on_token:
                                on_token(token)
                            yield token
            except grpc.RpcError as e:
                status_code = e.code()
                if status_code == grpc.StatusCode.CANCELLED:
                    logger.info("Stream was cancelled")
                elif status_code == grpc.StatusCode.RESOURCE_EXHAUSTED:
                    logger.error(f"Resource exhausted: {e.details()}")
                    raise RuntimeError(f"Model resource exhausted: {e.details()}") from e
                elif status_code == grpc.StatusCode.UNAVAILABLE:
                    logger.error(f"Service unavailable: {e.details()}")
                    raise ConnectionError(f"Service unavailable: {e.details()}") from e
                elif status_code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    logger.error(f"Request timed out: {e.details()}")
                    raise TimeoutError(f"Request timed out: {e.details()}") from e
                else:
                    logger.error(f"gRPC error: {status_code} - {e.details()}")
                    raise
            except Exception as e:
                logger.error(f"Error during streaming: {e}")
                raise

        return token_generator(), cancel

    def generate(
        self,
        prompt: str,
        parameters: Optional[GenerationParameters] = None,
    ) -> str:
        """Generate a complete response (non-streaming)."""
        tokens = list(self.stream_generate(prompt, parameters))
        return "".join(tokens)

    def close(self):
        """Close the client."""
        if self._client is not None:
            # PredictionServiceClient doesn't have a close method
            self._client = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class LocalStreamingClient:
    """
    Client for local gRPC server (testing/development).

    This simplified client connects directly to a local gRPC server
    without Google Cloud authentication.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: Optional[int] = None,
        timeout: float = 300.0,
    ):
        """
        Initialize the local client.

        Port is loaded from environment/.env if not specified.

        Args:
            host: Server hostname
            port: Server port
            timeout: Request timeout in seconds
        """
        config = get_config()

        self.host = host
        self.port = port or config.server.grpc_port
        self.timeout = timeout
        self._channel: Optional[grpc.Channel] = None
        self._stub = None
        self._pb2 = None
        self._pb2_grpc = None

    def _load_local_proto(self):
        """Lazily load local protobuf modules to avoid SDK conflicts."""
        if self._pb2 is None:
            from ..proto import prediction_service_pb2, prediction_service_pb2_grpc

            self._pb2 = prediction_service_pb2
            self._pb2_grpc = prediction_service_pb2_grpc

    def _get_stub(self):
        """Get or create the gRPC stub."""
        if self._stub is not None:
            return self._stub

        self._load_local_proto()

        self._channel = grpc.insecure_channel(
            f"{self.host}:{self.port}",
            options=[
                ("grpc.max_receive_message_length", 100 * 1024 * 1024),
                ("grpc.max_send_message_length", 100 * 1024 * 1024),
            ],
        )
        self._stub = self._pb2_grpc.PredictionServiceStub(self._channel)
        return self._stub

    def stream_generate(
        self,
        prompt: str,
        parameters: Optional[GenerationParameters] = None,
        on_token: Optional[Callable[[str], None]] = None,
        method_name: Optional[str] = None,
    ) -> Iterator[str]:
        """
        Stream tokens from the local Qwen3-Omni server.

        Args:
            prompt: The input prompt text
            parameters: Generation parameters
            on_token: Optional callback for each token
            method_name: Optional custom method name for routing

        Yields:
            Generated tokens as strings
        """
        if parameters is None:
            parameters = GenerationParameters()

        stub = self._get_stub()

        payload = {
            "text": prompt,
            "parameters": {
                "temperature": parameters.temperature,
                "max_tokens": parameters.max_tokens,
                "top_k": parameters.top_k,
                "top_p": parameters.top_p,
                "repetition_penalty": parameters.repetition_penalty,
            },
        }

        _method_name = method_name or "StreamDirectRawPredict"

        def request_generator():
            request = self._pb2.StreamDirectRawPredictRequest(
                endpoint="local",
                method_name=_method_name,
                input=json.dumps(payload).encode("utf-8"),
            )
            yield request

        try:
            response_iterator = stub.StreamDirectRawPredict(
                request_generator(),
                timeout=self.timeout,
            )

            for response in response_iterator:
                if response.output:
                    try:
                        resp_json = json.loads(response.output)
                        if isinstance(resp_json, dict):
                            # Skip audio_code messages (intermediate tokens)
                            if resp_json.get("type") == "audio_code":
                                continue
                            token = resp_json.get("content", "")
                        else:
                            token = safe_decode_utf8(response.output)
                    except json.JSONDecodeError:
                        token = safe_decode_utf8(response.output)

                    if token and token != "[DONE]":
                        if on_token:
                            on_token(token)
                        yield token

        except grpc.RpcError as e:
            logger.error(f"gRPC error: {e.code()} - {e.details()}")
            raise

    def stream_generate_cancellable(
        self,
        prompt: str,
        session_id: str,
        parameters: Optional[GenerationParameters] = None,
        on_token: Optional[Callable[[str], None]] = None,
        method_name: Optional[str] = None,
    ) -> tuple[Iterator[str], Callable[[], None]]:
        """
        Stream tokens with cancellation support.

        This method enables bidirectional streaming by allowing the client
        to cancel ongoing generation by calling the returned cancel function.

        Args:
            prompt: The input prompt text
            session_id: Session identifier for KV cache persistence
            parameters: Generation parameters
            on_token: Optional callback for each token
            method_name: Optional custom method name for routing

        Returns:
            Tuple of (token_iterator, cancel_function)
            - token_iterator: Iterator that yields generated tokens
            - cancel_function: Callable that cancels the stream

        Example:
            >>> tokens, cancel = client.stream_generate_cancellable(
            ...     prompt="Hello",
            ...     session_id="my-session"
            ... )
            >>> for token in tokens:
            ...     print(token, end="", flush=True)
            ...     if user_interrupted:
            ...         cancel()
            ...         break
        """
        if parameters is None:
            parameters = GenerationParameters()

        stub = self._get_stub()

        # Build payload with session_id
        payload = {
            "text": prompt,
            "session_id": session_id,
            "parameters": {
                "temperature": parameters.temperature,
                "max_tokens": parameters.max_tokens,
                "top_k": parameters.top_k,
                "top_p": parameters.top_p,
                "repetition_penalty": parameters.repetition_penalty,
            },
        }

        _method_name = method_name or "StreamDirectRawPredict"

        def request_generator():
            request = self._pb2.StreamDirectRawPredictRequest(
                endpoint="local",
                method_name=_method_name,
                input=json.dumps(payload).encode("utf-8"),
            )
            yield request

        # Create the RPC call
        response_iterator = stub.StreamDirectRawPredict(
            request_generator(),
            timeout=self.timeout,
        )

        # Cancel function
        def cancel():
            response_iterator.cancel()
            logger.info(f"Cancelled stream for session {session_id}")

        # Token generator
        def token_generator():
            try:
                for response in response_iterator:
                    if response.output:
                        try:
                            resp_json = json.loads(response.output)
                            if isinstance(resp_json, dict):
                                # Skip audio_code messages (intermediate tokens)
                                if resp_json.get("type") == "audio_code":
                                    continue
                                token = resp_json.get("content", "")
                            else:
                                token = safe_decode_utf8(response.output)
                        except json.JSONDecodeError:
                            token = safe_decode_utf8(response.output)

                        if token and token != "[DONE]":
                            if on_token:
                                on_token(token)
                            yield token
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.CANCELLED:
                    logger.info("Stream was cancelled")
                else:
                    logger.error(f"gRPC error: {e.code()} - {e.details()}")
                    raise

        return token_generator(), cancel

    def generate(
        self,
        prompt: str,
        parameters: Optional[GenerationParameters] = None,
    ) -> str:
        """Generate complete response (non-streaming)."""
        return "".join(self.stream_generate(prompt, parameters))

    def close(self):
        """Close the gRPC channel."""
        if self._channel is not None:
            self._channel.close()
            self._channel = None
            self._stub = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def main():
    """Example usage of the streaming client."""
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO)

    config = get_config()

    parser = argparse.ArgumentParser(description="Qwen3-Omni Streaming Client")
    parser.add_argument("--local", action="store_true", help="Use local server")
    parser.add_argument("--host", default="localhost", help="Local server host")
    parser.add_argument(
        "--port",
        type=int,
        default=config.server.grpc_port,
        help=f"Local server port (default: {config.server.grpc_port})",
    )
    parser.add_argument(
        "--endpoint",
        default=config.deployment.endpoint_name,
        help=f"Vertex AI endpoint ID (default: {config.deployment.endpoint_name})",
    )
    parser.add_argument(
        "--project",
        default=config.gcloud.project_id,
        help=f"Google Cloud project (default: {config.gcloud.project_id})",
    )
    parser.add_argument(
        "--location",
        default=config.gcloud.region,
        help=f"Google Cloud region (default: {config.gcloud.region})",
    )
    parser.add_argument("--prompt", default="Hello, how are you?", help="Input prompt")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max tokens")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    parser.add_argument("--method-name", default=None, help="Custom method name for routing")

    args = parser.parse_args()

    parameters = GenerationParameters(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    if args.local:
        client = LocalStreamingClient(host=args.host, port=args.port)
    else:
        if not args.project:
            print("Error: --project required for Vertex AI (or set PROJECT_ID in .env)")
            sys.exit(1)
        client = StreamingPredictionClient(
            endpoint=args.endpoint,
            project=args.project,
            location=args.location,
        )

    print(f"Prompt: {args.prompt}\n")
    print("Response: ", end="", flush=True)

    try:
        with client:
            for token in client.stream_generate(
                args.prompt,
                parameters,
                on_token=lambda t: print(t, end="", flush=True),
                method_name=args.method_name,
            ):
                pass
        print()

    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
