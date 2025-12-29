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
Qwen3-Omni Bidirectional Streaming Chatbot Server

This FastAPI server bridges WebSocket connections from the browser to
gRPC bidirectional streaming with the Vertex AI Qwen3-Omni endpoint.

Key features:
- WebSocket to gRPC bridge
- True bidirectional streaming
- Interrupt/cancellation support
- Session-based conversation tracking
"""

import asyncio
import json
import logging
import os
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import google.auth
import google.auth.transport.requests
import socketio
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google.cloud.aiplatform_v1 import PredictionServiceClient
from google.cloud.aiplatform_v1.types import StreamDirectRawPredictRequest
from starlette.requests import Request

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Configuration from environment
PROJECT_ID = os.getenv("PROJECT_ID", "dw-genai-dev")
REGION = os.getenv("REGION", "us-central1")
ENDPOINT_ID = os.getenv("ENDPOINT_ID", "716062445147258880")


# Get endpoint path
def get_endpoint_path() -> str:
    return f"projects/{PROJECT_ID}/locations/{REGION}/endpoints/{ENDPOINT_ID}"


# Initialize gRPC client
_grpc_client = None
_credentials = None


def get_grpc_client() -> PredictionServiceClient:
    """Get or create the gRPC client with fresh credentials."""
    global _grpc_client, _credentials

    if _credentials is None:
        _credentials, _ = google.auth.default()

    # Refresh credentials if needed
    _credentials.refresh(google.auth.transport.requests.Request())

    if _grpc_client is None:
        client_options = {"api_endpoint": f"{REGION}-aiplatform.googleapis.com"}
        _grpc_client = PredictionServiceClient(
            credentials=_credentials, client_options=client_options
        )
        logger.info(f"Created gRPC client for {REGION}-aiplatform.googleapis.com")

    return _grpc_client


# Session management for active streams
class StreamSession:
    """Manages a single streaming session with interrupt support."""

    def __init__(self, session_id: str, sid: str):
        self.session_id = session_id
        self.sid = sid  # Socket.IO session ID
        self.request_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.current_stream = None
        self.is_streaming = False
        self.lock = asyncio.Lock()  # CRITICAL FIX: Use asyncio.Lock, not threading.Lock
        # Audio buffering
        self.audio_chunks: list[bytes] = []
        self.is_recording = False

    async def interrupt(self):
        """Signal to interrupt the current stream."""
        async with self.lock:
            logger.info(f"[{self.session_id}] Interrupting stream")
            self.stop_event.set()

    async def reset(self):
        """Reset for a new query."""
        async with self.lock:
            self.stop_event.clear()

    async def clear_audio(self):
        """Clear audio buffer."""
        async with self.lock:
            self.audio_chunks = []

    def close(self):
        """Close the session."""
        self.stop_event.set()
        self.request_queue.put(None)  # Poison pill


# Global session registry
active_sessions: dict[str, StreamSession] = {}


def unwrap_if_double_wrapped(output_bytes: bytes) -> bytes:
    """
    Detect and unwrap double-wrapped protobuf responses.
    Vertex AI often wraps the inner response in an outer StreamDirectRawPredictResponse.
    """
    if not output_bytes:
        return output_bytes

    # Check for protobuf field 1 tag (0x0A = '\\n')
    if output_bytes[0] == 0x0A and len(output_bytes) > 1:
        # Read the length varint
        idx = 1
        length = 0
        shift = 0
        bytes_read = 0
        MAX_VARINT_BYTES = 10

        while idx < len(output_bytes):
            byte = output_bytes[idx]
            length |= (byte & 0x7F) << shift
            idx += 1
            if not (byte & 0x80):
                break
            shift += 7
            bytes_read += 1
            if bytes_read >= MAX_VARINT_BYTES:
                break

        # SUCCESS: If we have enough bytes, return the data of field 1
        # We don't require exact length match to handle trailing fields or padding
        if idx + length <= len(output_bytes):
            return output_bytes[idx : idx + length]

    # Not double-wrapped or malformed, return as-is
    return output_bytes


def parse_response(data: str) -> list[tuple[str, str]]:
    """Parse streaming response and extract all content chunks.

    Uses a robust JSON decoder that properly handles nested objects and
    strings containing special characters.

    Returns: list of (content_type, content) tuples
    """
    results = []
    data = data.strip()

    if not data:
        return [("done", "")]

    # Check for [DONE] marker
    if "[DONE]" in data:
        # Remove [DONE] and process remaining data
        data = data.replace("[DONE]", "").strip()
        if not data:
            return [("done", "")]

    # Use JSONDecoder with incremental parsing to handle malformed streams
    decoder = json.JSONDecoder()
    idx = 0

    while idx < len(data):
        # Skip whitespace
        while idx < len(data) and data[idx].isspace():
            idx += 1

        if idx >= len(data):
            break

        # Look for opening brace
        if data[idx] != "{":
            idx += 1
            continue

        try:
            # Attempt to decode JSON starting at this position
            obj, end_idx = decoder.raw_decode(data, idx)

            if isinstance(obj, dict):
                content_type = obj.get("type", "text")
                content = obj.get("content", "")
                if content:  # Only add if there's content
                    results.append((content_type, content))

            idx = end_idx

        except json.JSONDecodeError as e:
            # If decode fails, skip this character and continue
            logger.debug(f"JSON decode error at position {idx}: {e}")
            idx += 1
            continue

    if not results:
        # No valid JSON found, check if it's plain text
        clean = data.strip()
        if clean and not clean.startswith("{"):
            results.append(("text", clean))

    return results if results else [("done", "")]


# Socket.IO setup
sio = socketio.AsyncServer(
    async_mode="asgi", cors_allowed_origins="*", logger=True, engineio_logger=False
)


@sio.event
async def connect(sid, environ):
    """Handle new WebSocket connection."""
    logger.info(f"[SOCKET] Client connected: {sid}")
    await sio.emit("message", {"type": "status", "message": "Connected to server"}, to=sid)


@sio.event
async def disconnect(sid):
    """Handle WebSocket disconnection."""
    logger.info(f"[SOCKET] Client disconnected: {sid}")
    # Clean up any active sessions for this client
    sessions_to_remove = [
        session_id for session_id, session in active_sessions.items() if session.sid == sid
    ]
    for session_id in sessions_to_remove:
        session = active_sessions.pop(session_id)
        session.close()
        logger.info(f"[SOCKET] Cleaned up session: {session_id}")


@sio.event
async def query(sid, data):
    """Handle incoming query from client."""
    query_text = data.get("query", "")
    session_id = data.get("session_id", f"session-{sid}")

    logger.info(f"[QUERY] Session {session_id}: {query_text[:50]}...")

    # Get or create session
    if session_id not in active_sessions:
        active_sessions[session_id] = StreamSession(session_id, sid)
        logger.info(f"[QUERY] Created new session: {session_id}")

    session = active_sessions[session_id]

    # CRITICAL FIX: Update sid in case the client reconnected
    if session.sid != sid:
        logger.info(f"[QUERY] Updating sid for session {session_id}: {session.sid} -> {sid}")
        session.sid = sid

    # Prevent concurrent streams for the same session
    async with session.lock:
        if session.is_streaming:
            logger.warning(
                f"[QUERY] Session {session_id} already streaming, interrupting previous stream"
            )
            # Directly set flags since we already hold the lock (avoid re-acquiring)
            logger.info(f"[{session.session_id}] Interrupting stream")
            session.stop_event.set()
            # Wait briefly for cleanup
            await asyncio.sleep(0.1)

        # Directly clear stop event since we already hold the lock
        session.stop_event.clear()
        # CRITICAL FIX: Set streaming flag immediately under lock to prevent race conditions
        session.is_streaming = True

    # Run streaming in background task
    asyncio.create_task(stream_response(sid, session, query_text))


@sio.event
async def interrupt(sid, data):
    """Handle interrupt request from client."""
    session_id = data.get("session_id", f"session-{sid}")
    logger.info(f"[INTERRUPT] Session {session_id}")

    if session_id in active_sessions:
        session = active_sessions[session_id]
        await session.interrupt()
        await sio.emit("stream_interrupted", {"session_id": session_id}, to=sid)


async def stream_response(sid: str, session: StreamSession, prompt: str):
    """Stream response from Vertex AI endpoint to client."""
    session_id = session.session_id

    try:
        # session.is_streaming = True  # Set by caller (query) under lock

        # Prepare request payload
        payload = {
            "prompt": prompt,
            "session_id": session_id,
            "parameters": {"max_new_tokens": 512, "temperature": 0.7, "return_audio": True},
        }

        # Create request generator (yields single request for now)
        def request_generator():
            yield StreamDirectRawPredictRequest(
                endpoint=get_endpoint_path(),
                method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
                input=json.dumps(payload).encode("utf-8"),
            )

        # Get client and start streaming
        client = get_grpc_client()

        logger.info(f"[STREAM] Starting stream for session {session_id}")

        # Use queue for real-time streaming between sync gRPC and async socket
        result_queue = asyncio.Queue()
        loop = asyncio.get_running_loop()  # Get loop BEFORE starting thread

        def sync_producer():
            """Sync thread: reads from gRPC and puts items in queue."""
            try:
                for response in client.stream_direct_raw_predict(request_generator()):
                    if session.stop_event.is_set():
                        logger.info(f"[STREAM] Session {session_id} interrupted")
                        break

                    # Handle decode errors gracefully
                    try:
                        raw = unwrap_if_double_wrapped(response.output).decode("utf-8")
                    except UnicodeDecodeError as decode_err:
                        # This is likely protobuf-serialized data or other non-text response
                        # NOT audio - actual audio comes wrapped in JSON {"type": "audio", "content": "..."}
                        logger.warning(
                            f"[STREAM] Skipping non-UTF-8 response ({len(response.output)} bytes): {decode_err}"
                        )
                        logger.debug(f"[STREAM] First 20 bytes (hex): {response.output[:20].hex()}")
                        # Check if it looks like a WAV file (starts with "RIFF")
                        if response.output[:4] == b"RIFF":
                            logger.info(
                                "[STREAM] Detected WAV signature but skipping (audio should come in JSON)"
                            )
                        continue  # Skip this response and wait for next one

                    parsed_chunks = parse_response(raw)

                    for content_type, content in parsed_chunks:
                        if content_type == "done":
                            continue
                        elif content_type == "text" and content:
                            asyncio.run_coroutine_threadsafe(
                                result_queue.put(("token", content)), loop
                            )
                        elif content_type == "audio" and content:
                            asyncio.run_coroutine_threadsafe(
                                result_queue.put(("audio", content)), loop
                            )
                        elif content_type == "audio_code":
                            # Skip audio codes - they're intermediate tokens for Phase 2 vocoder
                            continue

            except Exception as e:
                logger.error(f"[STREAM] Error: {e}")
                asyncio.run_coroutine_threadsafe(result_queue.put(("error", str(e))), loop)
            finally:
                # Signal end of stream
                asyncio.run_coroutine_threadsafe(result_queue.put(None), loop)

        # Start producer in thread
        import concurrent.futures

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        executor.submit(sync_producer)

        # Async consumer: emit tokens as they arrive
        while True:
            if session.stop_event.is_set():
                break

            try:
                # Wait for next item with timeout
                result = await asyncio.wait_for(result_queue.get(), timeout=60.0)
            except asyncio.TimeoutError:
                logger.warning("[STREAM] Timeout waiting for response")
                break

            if result is None:  # End of stream
                break

            result_type, content = result

            if result_type == "token":
                await sio.emit("stream_token", {"token": content}, to=sid)
            elif result_type == "audio":
                await sio.emit("agent_audio_chunk", {"audio": content}, to=sid)
            elif result_type == "error":
                await sio.emit("message", {"type": "error", "message": content}, to=sid)

        executor.shutdown(wait=False)

        # Send completion
        if not session.stop_event.is_set():
            await sio.emit("stream_complete", {"session_id": session_id}, to=sid)
            await sio.emit("agent_audio_end", {}, to=sid)

    except Exception as e:
        logger.error(f"[STREAM] Error in stream_response: {e}")
        await sio.emit("message", {"type": "error", "message": str(e)}, to=sid)

    finally:
        session.is_streaming = False


@sio.event
async def start_live_session(sid, data):
    """Handle start of live audio session."""
    session_id = data.get("session_id", f"session-{sid}")
    logger.info(f"[LIVE] Starting live session: {session_id} for sid: {sid}")

    # Get or create session
    if session_id not in active_sessions:
        active_sessions[session_id] = StreamSession(session_id, sid)
        logger.info(f"[LIVE] Created new session: {session_id}")
    else:
        logger.info(f"[LIVE] Reusing existing session: {session_id}")

    session = active_sessions[session_id]

    # CRITICAL FIX: Update sid in case the client reconnected
    if session.sid != sid:
        logger.info(f"[LIVE] Updating sid for session {session_id}: {session.sid} -> {sid}")
        session.sid = sid

    await session.clear_audio()
    session.is_recording = True

    logger.info(
        f"[LIVE] Session {session_id} ready: sid={session.sid}, is_recording={session.is_recording}"
    )

    # Signal that we're ready to receive audio
    await sio.emit("live_session_ready", {}, to=sid)


def create_wav_header(
    pcm_data: bytes, sample_rate: int = 16000, channels: int = 1, bits_per_sample: int = 16
) -> bytes:
    """Create WAV file header for PCM audio data."""
    import struct

    data_size = len(pcm_data)
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,  # File size - 8
        b"WAVE",
        b"fmt ",
        16,  # Subchunk1 size (16 for PCM)
        1,  # Audio format (1 = PCM)
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header


@sio.event
async def stop_live_session(sid, data):
    """Handle end of live audio session."""
    import base64

    logger.info(f"[LIVE] stop_live_session event received from {sid}")
    logger.info(f"[LIVE] Data: {data}")

    session_id = data.get("session_id", f"session-{sid}")
    logger.info(f"[LIVE] Stopping live session: {session_id}")
    logger.info(f"[LIVE] Active sessions: {list(active_sessions.keys())}")

    if session_id not in active_sessions:
        logger.warning(f"[LIVE] Session not found: {session_id}")
        return

    session = active_sessions[session_id]
    session.is_recording = False

    # CRITICAL FIX: Atomic audio processing under lock to prevent race conditions
    # Multiple concurrent calls (VAD auto-stop + manual button) could both process
    # the same audio_chunks if not properly serialized
    async with session.lock:
        # Check if we have audio to process (inside lock to prevent TOCTOU race)
        if not session.audio_chunks:
            if session.is_streaming:
                logger.info("[LIVE] Ignoring duplicate stop (stream already active)")
                return
            logger.info("[LIVE] No audio chunks to process")
            await sio.emit("message", {"type": "status", "message": "No audio received"}, to=sid)
            return

        # Combine all audio chunks
        logger.info(f"[LIVE] Processing {len(session.audio_chunks)} audio chunks")

        try:
            # Combine base64-decoded chunks into single audio buffer (raw PCM Int16)
            pcm_data = b"".join(session.audio_chunks)
            logger.info(f"[LIVE] Total PCM audio size: {len(pcm_data)} bytes")

            # CRITICAL: Clear buffer immediately after reading (still inside lock)
            # This ensures subsequent concurrent calls find an empty buffer
            session.audio_chunks = []

            # Check for silence/content
            if len(pcm_data) > 0:
                import numpy as np

                # Check a sample of bytes to be fast
                sample_size = min(len(pcm_data), 1000)
                has_content = any(b != 0 for b in pcm_data[:sample_size])
                logger.info(
                    f"[LIVE] Audio content check (first {sample_size} bytes): {'Has signal' if has_content else 'SILENCE'}"
                )
                logger.info(f"[LIVE] First 20 bytes: {list(pcm_data[:20])}")

                # Additional statistics if possible
                try:
                    # Convert to numpy for quick stats if available, otherwise skip
                    arr = np.frombuffer(pcm_data, dtype=np.int16)
                    logger.info(
                        f"[LIVE] PCM Stats: min={arr.min()}, max={arr.max()}, mean={arr.mean():.2f}"
                    )
                except Exception as e:
                    logger.debug(f"[LIVE] Could not compute detailed stats: {e}")

            # Add WAV header to make it a proper audio file
            wav_header = create_wav_header(
                pcm_data, sample_rate=16000, channels=1, bits_per_sample=16
            )
            wav_data = wav_header + pcm_data

            audio_base64 = base64.b64encode(wav_data).decode("utf-8")
            logger.info(f"[LIVE] WAV audio size: {len(wav_data)} bytes")

            # Send transcription status
            await sio.emit(
                "live_transcription", {"text": "Processing audio...", "is_partial": True}, to=sid
            )

            # Set streaming flag inside lock to prevent query race conditions
            # Do not use session.reset() here as it would deadlock (we hold the lock)
            session.stop_event.clear()
            session.is_streaming = True

            # Create streaming task (can be outside lock now that state is set)
            task = asyncio.create_task(stream_audio_response(sid, session, audio_base64))
            # Add exception handler to catch silent failures
            task.add_done_callback(
                lambda t: logger.error(f"[LIVE] Task exception: {t.exception()}")
                if t.exception()
                else None
            )

        except Exception as e:
            logger.error(f"[LIVE] Error processing audio: {e}")
            import traceback

            logger.error(traceback.format_exc())
            await sio.emit(
                "message", {"type": "error", "message": f"Audio processing error: {e}"}, to=sid
            )
            # Clear audio on error too
            session.audio_chunks = []


async def stream_audio_response(sid: str, session: StreamSession, audio_base64: str):
    """Stream response from audio input."""
    session_id = session.session_id
    logger.info(f"[AUDIO STREAM] Task started for session {session_id}")

    try:
        # session.is_streaming = True # Set by caller

        # Prepare request payload with audio
        # Note: The grpc_server expects "audio" field, not "audio_input"
        # Audio output is supported via Transformers' talker component
        payload = {
            "prompt": "Listen to this audio message and respond helpfully.",
            "audio": audio_base64,
            "session_id": session_id,
            "parameters": {
                "max_new_tokens": 512,
                "temperature": 0.7,
                "return_audio": True,
            },
        }

        def request_generator():
            yield StreamDirectRawPredictRequest(
                endpoint=get_endpoint_path(),
                method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
                input=json.dumps(payload).encode("utf-8"),
            )

        logger.info(f"[AUDIO STREAM] Getting gRPC client for session {session_id}")
        client = get_grpc_client()
        logger.info(f"[AUDIO STREAM] Starting audio stream for session {session_id}")

        # Use queue for real-time streaming between sync gRPC and async socket
        result_queue = asyncio.Queue()
        loop = asyncio.get_running_loop()  # Get loop BEFORE starting thread

        def sync_producer():
            """Sync thread: reads from gRPC and puts items in queue."""
            try:
                for response in client.stream_direct_raw_predict(request_generator()):
                    if session.stop_event.is_set():
                        break

                    # Handle decode errors gracefully
                    try:
                        raw = unwrap_if_double_wrapped(response.output).decode("utf-8")
                    except UnicodeDecodeError as decode_err:
                        # This is likely protobuf-serialized data or other non-text response
                        # NOT audio - actual audio comes wrapped in JSON {"type": "audio", "content": "..."}
                        logger.warning(
                            f"[AUDIO STREAM] Skipping non-UTF-8 response ({len(response.output)} bytes): {decode_err}"
                        )
                        logger.debug(
                            f"[AUDIO STREAM] First 20 bytes (hex): {response.output[:20].hex()}"
                        )
                        # Check if it looks like a WAV file (starts with "RIFF")
                        if response.output[:4] == b"RIFF":
                            logger.info(
                                "[AUDIO STREAM] Detected WAV signature but skipping (audio should come in JSON)"
                            )
                        continue  # Skip this response and wait for next one

                    parsed_chunks = parse_response(raw)

                    for content_type, content in parsed_chunks:
                        if content_type == "done":
                            continue
                        elif content_type == "text" and content:
                            asyncio.run_coroutine_threadsafe(
                                result_queue.put(("token", content)), loop
                            )
                        elif content_type == "audio" and content:
                            asyncio.run_coroutine_threadsafe(
                                result_queue.put(("audio", content)), loop
                            )
                        elif content_type == "audio_code":
                            # Skip audio codes - they're intermediate tokens for Phase 2 vocoder
                            continue

            except Exception as e:
                logger.error(f"[AUDIO STREAM] Error: {e}")
                asyncio.run_coroutine_threadsafe(result_queue.put(("error", str(e))), loop)
            finally:
                # Signal end of stream
                asyncio.run_coroutine_threadsafe(result_queue.put(None), loop)

        # Start producer in thread
        import concurrent.futures

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        executor.submit(sync_producer)

        # Async consumer: emit tokens as they arrive
        transcription_sent = False
        while True:
            if session.stop_event.is_set():
                break

            try:
                # Wait for next item with timeout
                result = await asyncio.wait_for(result_queue.get(), timeout=60.0)
            except asyncio.TimeoutError:
                logger.warning("[AUDIO STREAM] Timeout waiting for response")
                break

            if result is None:  # End of stream
                break

            result_type, content = result

            if result_type == "token":
                if not transcription_sent:
                    await sio.emit(
                        "live_transcription", {"text": content, "is_partial": False}, to=sid
                    )
                    transcription_sent = True
                await sio.emit("stream_token", {"token": content}, to=sid)
            elif result_type == "audio":
                await sio.emit("agent_audio_chunk", {"audio": content}, to=sid)
            elif result_type == "error":
                await sio.emit("message", {"type": "error", "message": content}, to=sid)

        executor.shutdown(wait=False)

        if not session.stop_event.is_set():
            await sio.emit("stream_complete", {"session_id": session_id}, to=sid)
            await sio.emit("agent_audio_end", {}, to=sid)

    except Exception as e:
        logger.error(f"[AUDIO STREAM] Error: {e}")
        await sio.emit("message", {"type": "error", "message": str(e)}, to=sid)

    finally:
        session.is_streaming = False


@sio.event
async def audio_stream_chunk(sid, data):
    """Handle incoming audio chunk from client."""
    import base64

    # Find session for this client
    session = None
    for session_id, s in active_sessions.items():
        if s.sid == sid and s.is_recording:
            session = s
            break

    if not session:
        # CRITICAL FIX: Use INFO level so we can see the problem in logs
        logger.warning(f"[AUDIO] No active recording session for sid {sid}")
        logger.warning(
            f"[AUDIO] Active sessions: {[(k, v.sid, v.is_recording) for k, v in active_sessions.items()]}"
        )
        logger.warning(f"[AUDIO] Looking for: sid={sid}, is_recording=True")
        return

    try:
        # Decode base64 audio and store
        audio_b64 = data.get("audio", "")
        if audio_b64:
            audio_bytes = base64.b64decode(audio_b64)
            session.audio_chunks.append(audio_bytes)
            # Log chunk count periodically
            if len(session.audio_chunks) % 20 == 0:
                logger.info(
                    f"[AUDIO] Session {session.session_id}: {len(session.audio_chunks)} chunks received"
                )
    except Exception as e:
        logger.error(f"[AUDIO] Error decoding chunk: {e}")


# FastAPI app
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Starting Qwen3-Omni Chatbot Server")
    logger.info(f"Endpoint: {ENDPOINT_ID}")
    logger.info(f"Region: {REGION}")
    logger.info(f"Project: {PROJECT_ID}")

    # Pre-initialize gRPC client
    try:
        get_grpc_client()
        logger.info("gRPC client initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize gRPC client: {e}")

    yield

    # Cleanup
    logger.info("Shutting down server")
    for session in active_sessions.values():
        session.close()


app = FastAPI(
    title="Qwen3-Omni Chatbot",
    description="Bidirectional streaming chatbot with Vertex AI",
    lifespan=lifespan,
)

# Mount static files
static_path = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Templates
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the chatbot UI."""
    return templates.TemplateResponse("chatbot.html", {"request": request})


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "endpoint_id": ENDPOINT_ID,
        "region": REGION,
        "active_sessions": len(active_sessions),
    }


# Create ASGI app combining FastAPI and Socket.IO
socket_app = socketio.ASGIApp(sio, app)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    logger.info(f"Starting server on port {port}")

    uvicorn.run(socket_app, host="0.0.0.0", port=port, log_level="info")
