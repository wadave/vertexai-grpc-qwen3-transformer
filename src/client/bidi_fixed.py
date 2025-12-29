#!/usr/bin/env python3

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
"""
Fixed Bidirectional Streaming Client for Vertex AI.

Key fixes:
1. First message contains endpoint + method_name + input
2. Subsequent messages contain ONLY input (per SDK documentation)
3. Client-side detection and unwrapping of double-wrapped protobuf responses
"""

import json
import logging
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

import google.auth
import grpc
from google.auth.transport import requests as google_requests

from ..config import get_config
from ..proto import prediction_service_pb2, prediction_service_pb2_grpc

logger = logging.getLogger(__name__)


@dataclass
class GenerationParameters:
    """Parameters for text generation."""

    temperature: float = 0.7
    max_tokens: int = 1024
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0


def unwrap_if_double_wrapped(output_bytes: bytes) -> bytes:
    """
    Detect and unwrap double-wrapped protobuf responses.

    When Vertex AI double-wraps responses, the output field contains
    a serialized StreamDirectRawPredictResponse instead of raw token bytes.

    Wire format of double-wrapped:
    - Field 1 tag: 0x0A ('\n')
    - Length: varint
    - Data: the actual token

    Returns:
        The unwrapped token bytes
    """
    if not output_bytes:
        return output_bytes

    # Check for protobuf field 1 tag (0x0A = '\n')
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
            length = 0
            shift = 0
            idx = 1
            while idx < len(output_bytes) and output_bytes[idx] & 0x80:
                length |= (output_bytes[idx] & 0x7F) << shift
                shift += 7
                idx += 1
            if idx < len(output_bytes):
                length |= (output_bytes[idx] & 0x7F) << shift
                idx += 1

            if len(output_bytes) == idx + length:
                unwrapped = output_bytes[idx : idx + length]
                logger.debug(f"Unwrapped varint-length response: {output_bytes!r} -> {unwrapped!r}")
                return unwrapped

    # Not double-wrapped, return as-is
    return output_bytes


class BidiFixedClient:
    """
    Fixed bidirectional streaming client for Vertex AI.

    Fixes:
    1. Proper message format (first vs subsequent messages)
    2. Client-side unwrapping of double-wrapped responses
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        credentials: Optional[object] = None,
        timeout: float = 3600.0,
    ):
        """Initialize the fixed bidirectional streaming client."""
        config = get_config()

        self.project = project or config.gcloud.project_id
        self.location = location or config.gcloud.region
        self.timeout = timeout
        self._credentials = credentials

        _endpoint = endpoint or config.deployment.endpoint_name

        if "/" in _endpoint:
            self.endpoint_name = _endpoint
            self.endpoint_id = _endpoint.split("/")[-1]
        else:
            self.endpoint_id = _endpoint
            self.endpoint_name = (
                f"projects/{self.project}/locations/{self.location}/endpoints/{_endpoint}"
            )

        self.api_endpoint = f"{self.location}-aiplatform.googleapis.com"

        # Bidirectional streaming state
        self._channel = None
        self._stub = None
        self._request_queue = queue.Queue()
        self._stream_active = False
        self._stream_lock = threading.Lock()
        self._current_call = None
        self._first_message_sent = False

    def _get_access_token(self):
        """Get access token using Google Auth."""
        if self._credentials is None:
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        else:
            creds = self._credentials

        request = google_requests.Request()
        if not creds.valid:
            creds.refresh(request)

        return creds.token

    def _create_channel(self):
        """Create authenticated gRPC channel using composite credentials."""
        ssl_credentials = grpc.ssl_channel_credentials()
        token = self._get_access_token()
        logger.debug(f"Got access token: {token[:20]}...")

        call_credentials = grpc.access_token_call_credentials(token)
        composite_credentials = grpc.composite_channel_credentials(
            ssl_credentials,
            call_credentials,
        )

        channel = grpc.secure_channel(
            target=f"{self.api_endpoint}:443",
            credentials=composite_credentials,
            options=[
                ("grpc.max_receive_message_length", 100 * 1024 * 1024),
                ("grpc.max_send_message_length", 100 * 1024 * 1024),
            ],
        )

        return channel

    def _get_stub(self):
        """Get or create the gRPC stub with proper authentication."""
        if self._stub is not None:
            return self._stub

        self._channel = self._create_channel()
        self._stub = prediction_service_pb2_grpc.PredictionServiceStub(self._channel)

        logger.info(f"Created gRPC stub for {self.api_endpoint}")
        return self._stub

    def _request_generator(self):
        """Generator that yields requests from the queue."""
        while self._stream_active:
            try:
                request = self._request_queue.get(timeout=0.1)
                logger.debug(f"Yielding request to server (first={not self._first_message_sent})")
                yield request
                self._first_message_sent = True
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in request generator: {e}")
                break

    def start_stream(self, session_id: str = "default") -> Iterator[str]:
        """
        Start a bidirectional streaming session.

        Args:
            session_id: Session ID for conversation context

        Yields:
            Tokens as they are generated by the server
        """
        with self._stream_lock:
            if self._stream_active:
                raise RuntimeError("Stream already active. Close current stream first.")

            self._stream_active = True
            self._request_queue = queue.Queue()
            self._first_message_sent = False

        stub = self._get_stub()

        # Create metadata with endpoint ID header
        metadata = [
            ("x-vertex-ai-endpoint-id", self.endpoint_id),
        ]

        try:
            self._current_call = stub.StreamDirectRawPredict(
                self._request_generator(),
                timeout=self.timeout,
                metadata=metadata,
            )

            logger.info(f"Started bidirectional stream for session: {session_id}")
            logger.info(f"Using endpoint ID header: {self.endpoint_id}")

            # Yield responses as they come
            for response in self._current_call:
                logger.debug(f"Response type: {type(response)}")
                logger.debug(f"Raw response.output: {response.output!r}")

                if response.output:
                    # Try to unwrap if double-wrapped
                    output_bytes = unwrap_if_double_wrapped(response.output)
                    token = output_bytes.decode("utf-8")
                    logger.debug(f"Decoded token: {repr(token)}")
                    yield token

        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.CANCELLED:
                logger.info("Stream was cancelled")
            else:
                logger.error(f"gRPC error: {e.code()} - {e.details()}")
                raise
        finally:
            with self._stream_lock:
                self._stream_active = False
                self._current_call = None
                self._first_message_sent = False
            logger.info("Bidirectional stream closed")

    def send_message(
        self,
        prompt: str,
        session_id: str = "default",
        parameters: Optional[GenerationParameters] = None,
    ):
        """
        Send a message on the active stream.

        Per SDK documentation:
        - First message: endpoint + method_name + input
        - Subsequent messages: input only

        NOTE: On Vertex AI, the stream may be closed after the first response.
        If the stream is closed, this will raise RuntimeError.
        For multi-turn conversations on Vertex AI, use session-based streaming
        (one stream per request) with session_id for context persistence.
        """
        if not self._stream_active:
            raise RuntimeError(
                "No active stream. Call start_stream() first. "
                "NOTE: On Vertex AI, streams are closed after the first response. "
                "Use session-based streaming for multi-turn conversations."
            )

        if parameters is None:
            parameters = GenerationParameters()

        payload = {
            "prompt": prompt,
            "session_id": session_id,
            "parameters": {
                "temperature": parameters.temperature,
                "max_tokens": parameters.max_tokens,
                "top_k": parameters.top_k,
                "top_p": parameters.top_p,
                "repetition_penalty": parameters.repetition_penalty,
            },
        }

        input_bytes = json.dumps(payload).encode("utf-8")

        if not self._first_message_sent:
            # First message: include endpoint + method_name + input
            request = prediction_service_pb2.StreamDirectRawPredictRequest(
                endpoint=self.endpoint_name,
                method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
                input=input_bytes,
            )
            logger.info(f"Sending FIRST message with endpoint+method_name for session {session_id}")
        else:
            # Subsequent messages: input only
            request = prediction_service_pb2.StreamDirectRawPredictRequest(
                input=input_bytes,
            )
            logger.info(f"Sending subsequent message (input only) for session {session_id}")

        self._request_queue.put(request)
        logger.info(f"Queued message for session {session_id}: {prompt[:50]}...")

    def close_stream(self):
        """Close the active bidirectional stream."""
        with self._stream_lock:
            if self._current_call:
                self._current_call.cancel()
            self._stream_active = False
            self._first_message_sent = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_stream()
        if self._channel:
            self._channel.close()


def main():
    """Demo of fixed bidirectional streaming."""
    import argparse
    import sys
    import time

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

    config = get_config()

    parser = argparse.ArgumentParser(
        description="Fixed Bidirectional Streaming Client for Vertex AI"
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

    args = parser.parse_args()

    if not args.project:
        print("Error: --project required (or set PROJECT_ID in .env)")
        sys.exit(1)

    client = BidiFixedClient(
        endpoint=args.endpoint,
        project=args.project,
        location=args.location,
    )

    print("\n" + "=" * 70)
    print("Fixed Bidirectional Streaming Demo")
    print("=" * 70)
    print("Starting persistent stream...")
    print("Type your messages. Type 'quit' to exit.")
    print("=" * 70 + "\n")

    session_id = "demo-session"
    generation_active = threading.Event()

    def stream_receiver():
        """Background thread to receive and print tokens."""
        try:
            for token in client.start_stream(session_id):
                if "[DONE]" in token:
                    logger.debug("Detected [DONE] marker")
                    generation_active.clear()
                    print()
                    continue

                generation_active.set()
                print(token, end="", flush=True)
        except Exception as e:
            print(f"\nStream error: {e}")
        finally:
            generation_active.clear()

    receiver_thread = threading.Thread(target=stream_receiver, daemon=True)
    receiver_thread.start()

    time.sleep(1)

    try:
        while True:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit"):
                break

            print("Qwen:  ", end="", flush=True)
            client.send_message(user_input, session_id)

            time.sleep(0.1)
            if generation_active.wait(timeout=0.5):
                while generation_active.is_set():
                    time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        client.close_stream()
        receiver_thread.join(timeout=2)
        print("\n\nStream closed.")


if __name__ == "__main__":
    main()
