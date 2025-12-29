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
"""Test script for Qwen3-Omni gRPC streaming endpoint with audio input."""

import base64
import json
import os
import sys

import google.auth
import google.auth.transport.requests
from dotenv import load_dotenv
from google.cloud.aiplatform_v1 import PredictionServiceClient
from google.cloud.aiplatform_v1.types import StreamDirectRawPredictRequest

load_dotenv()

# Configuration
PROJECT_ID = os.getenv("PROJECT_ID", "dw-genai-dev")
REGION = os.getenv("REGION", "us-central1")
ENDPOINT_ID = os.getenv("ENDPOINT_ID", "716062445147258880")


def get_endpoint_path():
    return f"projects/{PROJECT_ID}/locations/{REGION}/endpoints/{ENDPOINT_ID}"


def load_audio_file(audio_path: str) -> str:
    """Load audio file and return base64-encoded string."""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    return base64.b64encode(audio_bytes).decode("utf-8")


def parse_response(data: str) -> tuple[str, str]:
    """Parse streaming response and extract content.

    Returns: (content_type, content)
    """
    data = data.strip()
    if not data or data == "[DONE]":
        return ("done", "")

    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict):
            content_type = parsed.get("type", "text")
            content = parsed.get("content", "")
            return (content_type, content)
        return ("text", data)
    except json.JSONDecodeError:
        return ("text", data)


def run_audio_streaming(audio_path: str, prompt: str = "What do you hear in this audio?"):
    """Test streaming with audio input."""
    # Get credentials
    credentials, _ = google.auth.default()
    credentials.refresh(google.auth.transport.requests.Request())

    # Create client
    client_options = {"api_endpoint": f"{REGION}-aiplatform.googleapis.com"}
    client = PredictionServiceClient(credentials=credentials, client_options=client_options)

    # Load and encode audio
    print(f"Loading audio from: {audio_path}")
    audio_base64 = load_audio_file(audio_path)
    print(f"Audio size: {len(audio_base64)} bytes (base64)")

    # Create request payload with audio
    # Qwen3-Omni expects audio in the payload
    payload = {
        "prompt": prompt,
        "audio_input": audio_base64,  # Base64-encoded audio
        "parameters": {
            "max_new_tokens": 256,
            "temperature": 0.7,
            "audio_sample_rate": 16000,  # Common sample rate for speech
        },
    }

    # Create streaming request generator
    def request_generator():
        yield StreamDirectRawPredictRequest(
            endpoint=get_endpoint_path(),
            method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
            input=json.dumps(payload).encode("utf-8"),
        )

    print(f"Endpoint: {ENDPOINT_ID}")
    print(f"Prompt: {prompt}")
    print("-" * 50)

    try:
        full_response = []
        audio_chunks = 0
        for response in client.stream_direct_raw_predict(request_generator()):
            raw = response.output.decode("utf-8")
            content_type, content = parse_response(raw)

            if content_type == "text" and content:
                print(content, end="", flush=True)
                full_response.append(content)
            elif content_type == "audio" and content:
                audio_chunks += 1
                print(f"[audio:{audio_chunks}]", end="", flush=True)

        print("\n" + "-" * 50)
        print(f"Text response: {''.join(full_response)}")
        if audio_chunks > 0:
            print(f"Audio chunks received: {audio_chunks}")
    except Exception as e:
        print(f"\nError: {e}")


def run_text_only():
    """Test text-only request (no audio)."""
    credentials, _ = google.auth.default()
    credentials.refresh(google.auth.transport.requests.Request())

    client_options = {"api_endpoint": f"{REGION}-aiplatform.googleapis.com"}
    client = PredictionServiceClient(credentials=credentials, client_options=client_options)

    payload = {
        "prompt": "What is 2+2? Answer briefly.",
        "parameters": {"max_new_tokens": 100, "temperature": 0.7},
    }

    def request_generator():
        yield StreamDirectRawPredictRequest(
            endpoint=get_endpoint_path(),
            method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
            input=json.dumps(payload).encode("utf-8"),
        )

    print(f"Endpoint: {ENDPOINT_ID}")
    print(f"Prompt: {payload['prompt']}")
    print("-" * 50)

    try:
        full_response = []
        for response in client.stream_direct_raw_predict(request_generator()):
            raw = response.output.decode("utf-8")
            content_type, content = parse_response(raw)
            if content_type == "text" and content:
                print(content, end="", flush=True)
                full_response.append(content)
        print("\n" + "-" * 50)
        print(f"Full response: {''.join(full_response)}")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Audio file provided
        audio_file = sys.argv[1]
        prompt = (
            sys.argv[2]
            if len(sys.argv) > 2
            else "What do you hear in this audio? Please transcribe it."
        )
        run_audio_streaming(audio_file, prompt)
    else:
        print("Usage:")
        print("  python test_audio_endpoint.py <audio_file.wav> [prompt]")
        print("  python test_audio_endpoint.py --text-only")
        print()
        print("Examples:")
        print("  python test_audio_endpoint.py speech.wav")
        print('  python test_audio_endpoint.py speech.wav "Transcribe this audio"')
        print()

        if len(sys.argv) > 1 and sys.argv[1] == "--text-only":
            run_text_only()
        else:
            print("Running text-only test...")
            run_text_only()
