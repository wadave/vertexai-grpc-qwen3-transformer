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
"""Simple test script for the Qwen3-Omni gRPC streaming endpoint."""

import json

# Configuration
import os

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


def parse_response(data: str) -> str:
    """Parse streaming response and extract content."""
    data = data.strip()
    if not data or data == "[DONE]":
        return ""

    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict):
            content_type = parsed.get("type", "text")
            content = parsed.get("content", "")
            if content_type == "text":
                return content
            elif content_type == "audio":
                return "[audio chunk]"
        return data
    except json.JSONDecodeError:
        # Raw text response
        return data


def run_streaming():
    # Get credentials
    credentials, _ = google.auth.default()
    credentials.refresh(google.auth.transport.requests.Request())

    # Create client
    client_options = {"api_endpoint": f"{REGION}-aiplatform.googleapis.com"}
    client = PredictionServiceClient(credentials=credentials, client_options=client_options)

    # Create request payload
    payload = {
        "prompt": "What is 2+2? Please answer briefly.",
        "parameters": {"max_new_tokens": 100, "temperature": 0.7},
    }

    # Create streaming request generator
    def request_generator():
        # method_name is for custom internal routing within the container
        # Use full path format like Gemma client (falls through to default handler)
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
            text = parse_response(raw)
            if text:
                print(text, end="", flush=True)
                full_response.append(text)
        print("\n" + "-" * 50)
        print(f"Full response: {''.join(full_response)}")
    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    run_streaming()
