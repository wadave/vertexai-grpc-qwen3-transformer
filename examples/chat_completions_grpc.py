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
Example: Chat Completions using Qwen 3 Omni gRPC Streaming

This script demonstrates how to use the StreamDirectRawPredict client
for interactive chat completions with the Qwen 3 Omni model.

Configuration is loaded from .env file.

Usage:
    # Local server testing (run from project root)
    uv run python examples/chat_completions_grpc.py --local

    # Vertex AI endpoint (using .env config)
    uv run python examples/chat_completions_grpc.py --interactive
"""

import argparse
import logging
import sys
from typing import Optional

from src.client.streaming_client import (
    GenerationParameters,
    LocalStreamingClient,
    StreamingPredictionClient,
)
from src.config import get_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def format_qwen_prompt(user_message: str, system_prompt: Optional[str] = None) -> str:
    """
    Format a prompt for Qwen using ChatML format.
    """
    prompt_parts = []

    if system_prompt:
        prompt_parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")

    prompt_parts.append(f"<|im_start|>user\n{user_message}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")

    return "\n".join(prompt_parts)


def chat_loop(
    client,
    system_prompt: Optional[str] = None,
    max_tokens: int = 512,
    temperature: float = 0.7,
):
    """
    Interactive chat loop with interrupt support.

    Features:
    - Press Ctrl+C during generation to interrupt and start a new message
    - Session-based KV cache reuse for faster multi-turn conversations
    - Conversation history maintenance

    Args:
        client: Streaming client (local or Vertex AI)
        system_prompt: Optional system prompt
        max_tokens: Maximum tokens per response
        temperature: Sampling temperature
    """
    import uuid

    print("\n" + "=" * 60)
    print("Qwen 3 Omni Chat (gRPC Streaming with Interrupts)")
    print("=" * 60)
    print("Type your message and press ENTER.")
    print("Press Ctrl+C during generation to interrupt.")
    print("Type 'quit' or 'exit' to end.")
    print("Type 'clear' to reset conversation.")
    print("=" * 60 + "\n")

    parameters = GenerationParameters(
        temperature=temperature,
        max_tokens=max_tokens,
        top_k=40,
        top_p=0.95,
    )

    # Generate session ID for this conversation
    session_id = str(uuid.uuid4())
    logger.info(f"Started new chat session: {session_id}")

    conversation_history = []
    active_cancel_fn = None

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit"):
                print("\nGoodbye!")
                break

            if user_input.lower() == "clear":
                conversation_history.clear()
                # Generate new session ID
                session_id = str(uuid.uuid4())
                logger.info(f"Cleared conversation, new session: {session_id}")
                print("\n[Conversation cleared - new session started]\n")
                continue

            # Build full prompt with conversation history
            full_prompt = format_qwen_prompt(user_input, system_prompt)

            print("Qwen: ", end="", flush=True)

            # Start generation with cancellation support
            response_text = ""
            interrupted = False

            # Check if client supports cancellable streaming
            if hasattr(client, "stream_generate_cancellable"):
                tokens, cancel_fn = client.stream_generate_cancellable(
                    prompt=full_prompt,
                    session_id=session_id,
                    parameters=parameters,
                )
                active_cancel_fn = cancel_fn

                try:
                    for token in tokens:
                        print(token, end="", flush=True)
                        response_text += token

                except KeyboardInterrupt:
                    # User pressed Ctrl+C to interrupt
                    print("\n[Interrupted]", flush=True)
                    cancel_fn()
                    interrupted = True
                    # Don't break - continue to next iteration
                except Exception:
                    if active_cancel_fn:
                        active_cancel_fn()
                    raise
                finally:
                    active_cancel_fn = None

            else:
                # Fallback for clients without cancellation
                for token in client.stream_generate(full_prompt, parameters):
                    print(token, end="", flush=True)
                    response_text += token

            if not interrupted:
                print()  # Newline after response

            # Save to history (even if interrupted)
            conversation_history.append({"role": "user", "content": user_input})
            if response_text:  # Only save non-empty responses
                conversation_history.append(
                    {
                        "role": "model",
                        "content": response_text,
                        "interrupted": interrupted,
                    }
                )

        except KeyboardInterrupt:
            # Ctrl+C at the prompt (not during generation)
            print("\n\nUse 'quit' to exit or continue chatting.")
            if active_cancel_fn:
                active_cancel_fn()
            continue
        except Exception as e:
            logger.error(f"Error: {e}")
            print(f"\n[Error: {e}]")
            if active_cancel_fn:
                active_cancel_fn()
            continue


def single_prompt(
    client,
    prompt: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
):
    """
    Send a single prompt and stream the response.

    Args:
        client: Streaming client
        prompt: User prompt
        max_tokens: Maximum tokens
        temperature: Sampling temperature
    """
    parameters = GenerationParameters(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    formatted_prompt = format_qwen_prompt(prompt)

    print(f"Prompt: {prompt}\n")
    print("Response: ", end="", flush=True)

    token_count = 0
    for token in client.stream_generate(formatted_prompt, parameters):
        print(token, end="", flush=True)
        token_count += 1

    print(f"\n\n[Generated {token_count} tokens]")


def main():
    # Load config from .env
    config = get_config()

    parser = argparse.ArgumentParser(
        description="Qwen 3 Omni Chat Completions via gRPC Streaming",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Interactive chat with local server
    uv run python chat_completions_grpc.py --local --interactive

    # Single prompt to local server
    uv run python chat_completions_grpc.py --local --prompt "What is machine learning?"

    # Chat with Vertex AI endpoint (using .env config)
    uv run python chat_completions_grpc.py --interactive
        """,
    )

    # Connection options
    parser.add_argument(
        "--local",
        action="store_true",
        help="Connect to local gRPC server",
    )
    parser.add_argument("--host", default="localhost", help="Local server host")
    parser.add_argument(
        "--port",
        type=int,
        default=config.server.grpc_port,
        help=f"Local server port (default from .env: {config.server.grpc_port})",
    )

    # Vertex AI options (defaults from .env)
    parser.add_argument(
        "--endpoint",
        default=config.deployment.endpoint_name,
        help=f"Vertex AI endpoint ID (default from .env: {config.deployment.endpoint_name})",
    )
    parser.add_argument(
        "--project",
        default=config.gcloud.project_id,
        help=f"Google Cloud project ID (default from .env: {config.gcloud.project_id})",
    )
    parser.add_argument(
        "--location",
        default=config.gcloud.region,
        help=f"Google Cloud region (default from .env: {config.gcloud.region})",
    )

    # Mode options
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive chat mode",
    )
    mode_group.add_argument(
        "--prompt",
        help="Single prompt (non-interactive)",
    )

    # Generation options
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--system-prompt",
        help="Optional system prompt",
    )

    args = parser.parse_args()

    # Create client
    if args.local:
        client = LocalStreamingClient(host=args.host, port=args.port)
        logger.info(f"Connecting to local server at {args.host}:{args.port}")
    else:
        if not args.project:
            print("Error: --project required for Vertex AI (or set PROJECT_ID in .env)")
            sys.exit(1)
        client = StreamingPredictionClient(
            endpoint=args.endpoint,
            project=args.project,
            location=args.location,
        )
        logger.info(f"Connecting to Vertex AI endpoint: {args.endpoint}")

    try:
        with client:
            if args.interactive or (not args.prompt):
                chat_loop(
                    client,
                    system_prompt=args.system_prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
            else:
                single_prompt(
                    client,
                    prompt=args.prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                )
    except ConnectionError as e:
        logger.error(f"Connection failed: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
