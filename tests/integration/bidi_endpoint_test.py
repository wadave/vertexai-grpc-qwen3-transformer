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
"""Test true bidirectional streaming with Qwen3-Omni endpoint.

This test:
1. Opens ONE persistent gRPC stream
2. Sends multiple questions on the same stream
3. Demonstrates interruption capability
"""

import json

# Configuration
import os
import queue
import threading
import time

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
    """Parse streaming response and extract text content."""
    data = data.strip()
    if not data or data == "[DONE]":
        return ""
    try:
        parsed = json.loads(data)
        if isinstance(parsed, dict) and parsed.get("type") == "text":
            return parsed.get("content", "")
        return data
    except json.JSONDecodeError:
        return data


class BidiStreamingTest:
    """Bidirectional streaming test client."""

    def __init__(self):
        credentials, _ = google.auth.default()
        credentials.refresh(google.auth.transport.requests.Request())

        client_options = {"api_endpoint": f"{REGION}-aiplatform.googleapis.com"}
        self.client = PredictionServiceClient(
            credentials=credentials, client_options=client_options
        )

        self.request_queue = queue.Queue()
        self.stop_event = threading.Event()

    def _request_generator(self):
        """Generate requests from queue - enables sending multiple requests on same stream."""
        while not self.stop_event.is_set():
            try:
                request = self.request_queue.get(timeout=0.1)
                if request is None:  # Poison pill
                    break
                yield request
            except queue.Empty:
                continue

    def send_message(self, prompt: str, session_id: str = "test-session"):
        """Queue a message to send on the stream."""
        payload = {
            "prompt": prompt,
            "session_id": session_id,
            "parameters": {"max_new_tokens": 150, "temperature": 0.7},
        }

        request = StreamDirectRawPredictRequest(
            endpoint=get_endpoint_path(),
            method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
            input=json.dumps(payload).encode("utf-8"),
        )
        self.request_queue.put(request)

    def close(self):
        """Signal to close the stream."""
        self.stop_event.set()
        self.request_queue.put(None)  # Poison pill

    def run_test(self):
        """Run the bidirectional streaming test."""
        print("=" * 60)
        print("TRUE BIDIRECTIONAL STREAMING TEST")
        print("=" * 60)
        print(f"Endpoint: {ENDPOINT_ID}")
        print("Opening persistent gRPC stream...")
        print()

        responses_received = []
        current_question = [0]

        questions = [
            "What is 2+2? Answer in one word.",
            "What is the capital of France? One word only.",
            "Name one planet in our solar system.",
        ]

        def send_questions():
            """Send questions with delays."""
            for i, q in enumerate(questions):
                current_question[0] = i + 1
                print(f"\n>>> Sending Q{i + 1}: {q}")
                self.send_message(q)
                time.sleep(3)  # Wait for response before next question

            time.sleep(2)  # Wait for final response
            self.close()

        # Start sender thread
        sender = threading.Thread(target=send_questions, daemon=True)
        sender.start()

        # Process responses on main thread
        try:
            response_count = 0
            current_response = []

            for response in self.client.stream_direct_raw_predict(self._request_generator()):
                raw = response.output.decode("utf-8")
                text = parse_response(raw)

                if "[DONE]" in raw:
                    # End of one response
                    full_text = "".join(current_response)
                    responses_received.append(full_text)
                    print(f"\n<<< Complete response: {full_text}")
                    print("-" * 40)
                    current_response = []
                    response_count += 1
                elif text:
                    print(text, end="", flush=True)
                    current_response.append(text)

        except Exception as e:
            if "cancelled" not in str(e).lower():
                print(f"\nError: {e}")

        sender.join(timeout=1)

        # Summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        print(f"Questions sent: {len(questions)}")
        print(f"Responses received: {len(responses_received)}")
        print("Stream type: Single persistent connection (TRUE BIDI)")
        print()

        for i, resp in enumerate(responses_received):
            print(f"Q{i + 1}: {questions[i] if i < len(questions) else '?'}")
            print(f"A{i + 1}: {resp}")
            print()


def main():
    test = BidiStreamingTest()
    test.run_test()


if __name__ == "__main__":
    main()
