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
Bidirectional streaming client with proper Vertex AI authentication.

Based on Google's recommended authentication pattern using composite credentials.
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


class BidiProperAuthClient:
    """
    Bidirectional streaming client with proper Vertex AI authentication.

    Uses composite credentials (SSL + access token) as recommended by Google.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        credentials: Optional[object] = None,
        timeout: float = 3600.0,
    ):
        """Initialize the bidirectional streaming client."""
        config = get_config()

        self.project = project or config.gcloud.project_id
        self.location = location or config.gcloud.region
        self.timeout = timeout
        self._credentials = credentials

        _endpoint = endpoint or config.deployment.endpoint_name

        if "/" in _endpoint:
            self.endpoint_name = _endpoint
            # Extract endpoint ID from resource name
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

    def _get_access_token(self):
        """Get access token using Google Auth."""
        if self._credentials is None:
            creds, _ = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        else:
            creds = self._credentials

        # Refresh token if needed
        request = google_requests.Request()
        if not creds.valid:
            creds.refresh(request)

        return creds.token

    def _create_channel(self):
        """Create authenticated gRPC channel using composite credentials."""
        # Get SSL credentials
        ssl_credentials = grpc.ssl_channel_credentials()

        # Get access token
        token = self._get_access_token()
        logger.debug(f"Got access token: {token[:20]}...")

        # Create call credentials from access token
        call_credentials = grpc.access_token_call_credentials(token)

        # Combine SSL and call credentials
        composite_credentials = grpc.composite_channel_credentials(
            ssl_credentials,
            call_credentials,
        )

        # Create secure channel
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
                logger.debug("Yielding request to server")
                yield request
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

        stub = self._get_stub()

        # Create metadata with endpoint ID header (critical for routing!)
        metadata = [
            ("x-vertex-ai-endpoint-id", self.endpoint_id),
        ]

        try:
            # Create bidirectional stream with metadata
            self._current_call = stub.StreamDirectRawPredict(
                self._request_generator(),
                timeout=self.timeout,
                metadata=metadata,  # Important for proper routing!
            )

            logger.info(f"Started bidirectional stream for session: {session_id}")
            logger.info(f"Using endpoint ID header: {self.endpoint_id}")

            # Yield responses as they come
            for response in self._current_call:
                logger.debug(f"Response type: {type(response)}")
                logger.debug(f"Response.output: {response.output!r}")

                if response.output:
                    token = response.output.decode("utf-8")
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
            logger.info("Bidirectional stream closed")

    def send_message(
        self,
        prompt: str,
        session_id: str = "default",
        parameters: Optional[GenerationParameters] = None,
    ):
        """Send a message on the active stream."""
        if not self._stream_active:
            raise RuntimeError("No active stream. Call start_stream() first.")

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

        request = prediction_service_pb2.StreamDirectRawPredictRequest(
            endpoint=self.endpoint_name,
            method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
            input=json.dumps(payload).encode("utf-8"),
        )

        self._request_queue.put(request)
        logger.info(f"Queued message for session {session_id}: {prompt[:50]}...")

    def close_stream(self):
        """Close the active bidirectional stream."""
        with self._stream_lock:
            if self._current_call:
                self._current_call.cancel()
            self._stream_active = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close_stream()
        if self._channel:
            self._channel.close()


def main():
    """Demo of bidirectional streaming with proper auth."""
    import argparse
    import sys

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

    config = get_config()

    parser = argparse.ArgumentParser(
        description="Bidirectional Streaming with Proper Vertex AI Auth"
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

    client = BidiProperAuthClient(
        endpoint=args.endpoint,
        project=args.project,
        location=args.location,
    )

    print("\n" + "=" * 70)
    print("Bidirectional Streaming with Proper Auth")
    print("=" * 70)
    print("Starting persistent stream...")
    print("Type your messages. Type 'quit' to exit.")
    print("=" * 70 + "\n")

    session_id = "demo-session"

    # Shared state for tracking generation
    generation_active = threading.Event()

    # Start stream in background thread
    def stream_receiver():
        """Background thread to receive and print tokens."""
        try:
            for token in client.start_stream(session_id):
                # Check for end-of-generation marker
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

    # Give stream time to establish
    import time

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

            # Wait for generation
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
