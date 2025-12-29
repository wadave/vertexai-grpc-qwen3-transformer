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

#!/usr/bin/env python3
"""
True Bidirectional Streaming Client for Vertex AI.

This client maintains a single persistent gRPC stream and allows:
- Sending multiple messages on the same stream
- Interrupting ongoing generation by sending a new message
- Receiving responses while being able to send new requests
"""

import base64
import codecs
import json
import logging
import os
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Optional

import grpc

from ..config import get_config

logger = logging.getLogger(__name__)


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
            # logger.debug(f"Unwrapped double-wrapped response: {output_bytes!r} -> {unwrapped!r}")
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
                # logger.debug(f"Unwrapped varint-length response: {output_bytes!r} -> {unwrapped!r}")
                return unwrapped

    # Not double-wrapped, return as-is
    return output_bytes


@dataclass
class GenerationParameters:
    """Parameters for text generation."""

    temperature: float = 0.7
    max_tokens: int = 1024
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.0


class BidirectionalStreamingClient:
    """
    True bidirectional streaming client for Vertex AI.

    Maintains one persistent gRPC stream for the entire conversation.
    Multiple messages can be sent while receiving responses.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        credentials: Optional[object] = None,
        timeout: float = 3600.0,  # 1 hour for long conversations
    ):
        """
        Initialize the bidirectional streaming client.

        Args:
            endpoint: Vertex AI endpoint ID or full resource name
            project: Google Cloud project ID
            location: Google Cloud region
            credentials: Optional Google Cloud credentials
            timeout: Stream timeout in seconds
        """
        config = get_config()

        self.project = project or config.gcloud.project_id
        self.location = location or config.gcloud.region
        self.timeout = timeout
        self._credentials = credentials

        _endpoint = endpoint or config.deployment.endpoint_name

        if "/" in _endpoint:
            self.endpoint_name = _endpoint
        else:
            self.endpoint_name = (
                f"projects/{self.project}/locations/{self.location}/endpoints/{_endpoint}"
            )

        self.api_endpoint = f"{self.location}-aiplatform.googleapis.com"

        # Bidirectional streaming state
        self._client = None
        self._request_queue = queue.Queue()
        self._stream_active = False
        self._stream_lock = threading.Lock()
        self._current_call = None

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

    def _request_generator(self):
        """
        Generator that yields requests from the queue.

        This keeps the request stream open and allows sending multiple messages.
        """

        while self._stream_active:
            try:
                # Wait for next request (timeout allows checking stream_active)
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

        This creates a persistent stream that stays open for the entire conversation.
        Call send_message() to send new messages on the stream.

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

        client = self._get_client()

        # Initialize incremental decoder for robust UTF-8 streaming
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        try:
            # Create bidirectional stream using Google Cloud client
            self._current_call = client.stream_direct_raw_predict(
                requests=self._request_generator(),
                timeout=self.timeout,
            )

            logger.info(f"Started bidirectional stream for session: {session_id}")

            audio_chunk_count = 0
            # Yield responses as they come
            import sys

            for response in self._current_call:
                # Extreme Debugging: Print to stderr immediately
                if logger.isEnabledFor(logging.DEBUG):
                    sys.stderr.write(f"[DEBUG] Raw Response Object: {response}\n")
                    if response.output:
                        sys.stderr.write(f"[DEBUG] Raw Bytes: {response.output!r}\n")
                    else:
                        sys.stderr.write("[DEBUG] Empty output in response\n")
                    sys.stderr.flush()

                if response.output:
                    # Unwrap if double-wrapped (fix for Vertex AI bidi streaming)
                    output_bytes = unwrap_if_double_wrapped(response.output)

                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"Unwrapped bytes: {output_bytes!r}")

                    try:
                        # Try parsing as JSON first (new protocol)
                        # NOTE: Parsing partial JSON chunks is hard.
                        # For now, we assume JSON chunks are complete objects or we use raw text fallback.
                        # If output_bytes is part of a JSON string, loads() will fail.
                        resp_json = json.loads(output_bytes)
                        if isinstance(resp_json, dict):
                            # Check for structured error
                            if "error" in resp_json:
                                error_info = resp_json["error"]
                                error_msg = f"Server Error [{error_info.get('code', 'UNKNOWN')}]: {error_info.get('message', 'No message')}"
                                logger.error(error_msg)
                                yield f"\n[ERROR: {error_msg}]\n"
                                continue

                            content = resp_json.get("content", "")
                            msg_type = resp_json.get("type", "text")

                            if msg_type == "text" and content:
                                yield content
                            elif msg_type == "audio_code":
                                # For now, just indicate audio is being generated
                                yield "♪"
                            elif msg_type == "audio" and content:
                                try:
                                    # Decode and save audio
                                    audio_bytes = base64.b64decode(content)
                                    import time

                                    audio_chunk_count += 1
                                    filename = (
                                        f"output_audio_{int(time.time())}_{audio_chunk_count}.wav"
                                    )
                                    with open(filename, "wb") as f:
                                        f.write(audio_bytes)
                                    yield f"\n[Audio received: {filename}]\n"
                                except Exception as e:
                                    logger.error(f"Failed to save audio: {e}")
                                    yield "\n[Error processing audio chunk]\n"
                            elif msg_type == "audio_code":
                                # Audio codes are intermediate tokens for Phase 2 (streaming vocoder)
                                # Skip them - they're not final user-facing output
                                logger.debug(f"Received audio_code token: {content}")
                                # Don't yield anything - these will be processed by vocoder in future
                                pass

                            if resp_json.get("finished", False):
                                # handle finished if needed
                                pass
                        else:
                            # Should not happen if server follows protocol, but fallback
                            # Use decoder to handle partial UTF-8 bytes
                            token = decoder.decode(output_bytes, final=False)
                            if token:
                                yield token
                    except json.JSONDecodeError:
                        # Fallback to raw text (or [DONE] marker)
                        # Use decoder to handle partial UTF-8 bytes
                        token = decoder.decode(output_bytes, final=False)
                        if token:
                            logger.debug(f"Decoded token (raw): {repr(token)}")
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
        audio_path: Optional[str] = None,
    ):
        """
        Send a message on the active stream.

        If the server is currently generating a response, sending a new message
        will interrupt it.

        Args:
            prompt: User message
            session_id: Session ID for conversation context
            parameters: Generation parameters
            audio_path: Optional path to audio file to send
        """
        if not self._stream_active:
            raise RuntimeError("No active stream. Call start_stream() first.")

        if parameters is None:
            parameters = GenerationParameters()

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

        if audio_path:
            try:
                with open(audio_path, "rb") as f:
                    audio_bytes = f.read()
                    encoded = base64.b64encode(audio_bytes).decode("utf-8")
                    payload["audio"] = encoded
            except Exception as e:
                logger.error(f"Failed to load audio file {audio_path}: {e}")
                # Proceed without audio? Or raise?
                # Raising is safer
                raise

        request = prediction_service.StreamDirectRawPredictRequest(
            endpoint=self.endpoint_name,
            method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
            input=json.dumps(payload).encode("utf-8"),
        )

        self._request_queue.put(request)
        logger.debug(f"Queued message for session {session_id}: {prompt[:50]}...")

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


def main():
    """Demo of true bidirectional streaming."""
    import argparse
    import sys

    config = get_config()

    parser = argparse.ArgumentParser(description="Bidirectional Streaming Client for Qwen3-Omni")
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
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")

    args = parser.parse_args()

    # Configure logging based on debug flag
    log_level = logging.DEBUG if args.debug else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )

    if not args.project:
        print("Error: --project required (or set PROJECT_ID in .env)")
        sys.exit(1)

    client = BidirectionalStreamingClient(
        endpoint=args.endpoint,
        project=args.project,
        location=args.location,
    )

    print("\n" + "=" * 70)
    print("True Bidirectional Streaming Demo")
    print("=" * 70)
    print("Starting persistent stream...")
    print("Type your messages. Send a new message to interrupt generation.")
    print("Type 'quit' to exit.")
    print("=" * 70 + "\n")

    import uuid

    session_id = f"demo-session-{uuid.uuid4().hex[:8]}"
    print(f"Using Session ID: {session_id}")

    # Queue for passing tokens from background thread to main thread
    response_queue = queue.Queue()

    # Start stream in background thread
    def stream_receiver():
        """Background thread to receive tokens and put them in queue."""
        try:
            for token in client.start_stream(session_id):
                response_queue.put(token)
        except Exception as e:
            response_queue.put(f"\n[STREAM ERROR: {e}]\n")
            response_queue.put("[DONE]")

    receiver_thread = threading.Thread(target=stream_receiver, daemon=True)
    receiver_thread.start()

    # Give stream time to establish
    import time

    time.sleep(1)

    print("Ready! Type your message (or 'quit' to exit).")

    try:
        while True:
            sys.stdout.write("\nYou: ")
            sys.stdout.flush()

            user_input = sys.stdin.readline().strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit"):
                break

            print("Qwen: ", end="", flush=True)
            formatted_prompt = user_input

            # Check if user input is an audio file
            audio_path = None
            if user_input.endswith(".wav") and os.path.exists(user_input):
                print(f"(Sending audio: {user_input})")
                audio_path = user_input
                formatted_prompt = "Process this audio."

            client.send_message(formatted_prompt, session_id, audio_path=audio_path)

            # Process responses until [DONE]
            while True:
                try:
                    # Wait for token
                    # We use a loop with timeout to allow checking for KeyboardInterrupt if needed,
                    # though simpler blocking get() is usually fine.
                    token = response_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if "[DONE]" in token:
                    # logger.debug("Detected [DONE] marker")
                    print()  # Newline after response
                    break

                print(token, end="", flush=True)

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        client.close_stream()
        # receiver_thread.join(timeout=2) # Don't wait strictly
        print("\n\nStream closed.")


if __name__ == "__main__":
    main()
