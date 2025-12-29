import argparse
import base64
import json
import logging
import os
import sys
import time

# Add src to path if needed (assuming running from project root)
sys.path.append(os.getcwd())

from src.client.bidi_streaming_client import BidirectionalStreamingClient, format_qwen_prompt
from src.config import get_config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def save_audio(b64_audio, filename="output.wav"):
    try:
        audio_bytes = base64.b64decode(b64_audio)
        with open(filename, "wb") as f:
            f.write(audio_bytes)
        logger.info(f"Saved audio to {filename} ({len(audio_bytes)} bytes)")
    except Exception as e:
        logger.error(f"Failed to save audio: {e}")


def main():
    parser = argparse.ArgumentParser(description="Verify Qwen3-Omni Deployment")
    parser.add_argument("--endpoint", required=True, help="Vertex AI Endpoint ID")
    parser.add_argument("--project", help="Google Cloud Project ID")
    parser.add_argument("--location", help="Google Cloud Region")
    parser.add_argument("--prompt", default="Hello! Can you speak to me?", help="Test prompt")
    parser.add_argument(
        "--speaker", default="Ethan", choices=["Ethan", "Chelsie", "Aiden"], help="Voice persona"
    )
    args = parser.parse_args()

    config = get_config()
    project = args.project or config.gcloud.project_id
    location = args.location or config.gcloud.region

    if not project or not location:
        logger.error("Project and Location must be set (via args or .env)")
        return

    logger.info(f"Connecting to Endpoint: {args.endpoint} in {project}/{location}")

    client = BidirectionalStreamingClient(
        endpoint=args.endpoint, project=project, location=location, timeout=300
    )

    session_id = f"verify-{int(time.time())}"

    # We need to monkey-patch or subclass send_message to include 'return_audio' and 'speaker' in payload
    # effectively override send_message or better yet, just modify the payload inside BidirectionalStreamingClient if it was flexible.
    # But looking at BidirectionalStreamingClient.send_message, it constructs payload inside.
    # It takes 'parameters' which is GenerationParameters object.
    # Let's see if GenerationParameters is flexible.
    # It is a dataclass. checking src/client/bidi_streaming_client.py again...

    # GenerationParameters only has specific fields.
    # We might need to manually construct the request using client._request_queue directly
    # OR rely on a temporary patch of send_message logic in this script.

    # Let's subclass to add audio support easily without modifying the original file
    class AudioEnabledClient(BidirectionalStreamingClient):
        def send_message_audio(self, prompt, session_id, speaker="Ethan"):
            from google.cloud.aiplatform_v1.types import prediction_service

            # Custom payload construction
            payload = {
                "text": prompt,
                "session_id": session_id,
                "parameters": {
                    "temperature": 0.7,
                    "max_tokens": 512,
                    "return_audio": True,  # Critical for Qwen Audio
                    "speaker": speaker,
                },
            }

            request = prediction_service.StreamDirectRawPredictRequest(
                endpoint=self.endpoint_name,
                method_name="/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict",
                input=json.dumps(payload).encode("utf-8"),
            )
            self._request_queue.put(request)
            logger.info(f"Sent request with audio enabled (Speaker: {speaker})")

    client = AudioEnabledClient(endpoint=args.endpoint, project=project, location=location)

    formatted_prompt = format_qwen_prompt(args.prompt)

    logger.info("Starting stream...")
    responses = client.start_stream(session_id)

    # Start thread to consume
    import threading

    # Create an event to track completion
    response_received = threading.Event()
    generation_done = threading.Event()

    def consumer():
        logger.info("Waiting for responses...")
        try:
            for token in responses:
                response_received.set()
                # Check for end markers specific to this app
                # The server might send [DONE] or just finish the stream.

                # If token is very long (Base64), it's likely audio
                if len(token) > 1000:
                    logger.info(f"Received large chunk ({len(token)} chars), likely audio")
                    save_audio(token, f"response-{args.speaker}.wav")
                else:
                    print(token, end="", flush=True)
                    if "Error" in token:
                        logger.error(f"Received error token: {token}")
        except Exception as e:
            logger.error(f"Consumer exception: {e}")
        finally:
            logger.info("\nStream finished.")
            generation_done.set()

    t = threading.Thread(target=consumer, daemon=True)
    t.start()

    # Send message
    client.send_message_audio(formatted_prompt, session_id, speaker=args.speaker)

    # Wait for completion or timeout
    # First wait for ANY response (longer timeout for cold start)
    logger.info("Waiting up to 300s for first response (cold start)...")
    if response_received.wait(timeout=300):
        logger.info("First response received. Waiting for generation to complete...")
        # Wait for stream to finish (or another timeout)
        generation_done.wait(timeout=60)
    else:
        logger.error("Timed out waiting for first response!")

    client.close_stream()
    logger.info("\nDone.")


if __name__ == "__main__":
    main()
