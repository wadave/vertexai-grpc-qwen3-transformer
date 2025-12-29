# Qwen 3 Omni gRPC Bi-Directional Streaming Server for Vertex AI

A production-ready gRPC streaming inference server for Qwen 3 Omni models using Vertex AI's `StreamDirectRawPredict` interface with **true bidirectional streaming**, **Hugging Face Transformers-powered inference**, and **Audio+Text Multimodal Support with Audio Output Generation**.


## Table of Contents

- [System Overview](#system-overview)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Local Testing](#local-testing)
- [Deployment to Vertex AI](#deployment-to-vertex-ai)
- [Testing the Endpoint](#testing-the-endpoint)
- [Advanced Features](#advanced-features)
- [API Reference](#api-reference)
- [Development](#development)
- [Troubleshooting](#troubleshooting)

---

## System Overview

This project implements a production-ready gRPC streaming server for deploying Qwen3-Omni (or any open-source multimodal LLM) on Google Cloud Vertex AI. The system uses Vertex AI's `StreamDirectRawPredict` interface to enable **true bidirectional streaming** where clients can:

- **Send multiple requests** on the same gRPC stream
- **Interrupt ongoing generation** with new questions
- **Maintain conversation context** across turns via session-based KV cache
- **Receive real-time token-by-token streaming** responses

### Key Features

🚀 **True Bidirectional Streaming** (Verified Working)

- **Single persistent gRPC connection**: Send multiple messages without reconnecting
- **Multimodal Support**: Send Text and Audio (base64) in the same stream
- **JSON-over-Bytes Protocol**: Flexible payload format for complex inputs
- **Automatic double-wrap detection**: Handles Vertex AI's protobuf wrapping transparently
- **ChatML Support**: Native Qwen 3 prompt formatting (`<|im_start|>...`)
- **Real-time streaming**: Token-by-token text (~10ms) AND incremental audio streaming (<500ms latency)

🎯 **Production Ready**

- Custom method routing: Route requests to different handlers based on `method_name` field
- Thread-safe operations: Concurrent request handling with per-session locking
- Dual health checks: HTTP (port 8080) and gRPC Health Checking Protocol (port 9000)

⚡ **Performance (Transformers-Powered)**

- **Hugging Face Transformers**: Native Qwen3-Omni support with audio generation
- **Flash Attention 2**: 2-3x faster inference, 40-50% memory reduction
- **Audio Output**: Native text-to-speech and voice-to-voice via talker component
- Low latency: gRPC binary protocol with HTTP/2 multiplexing
- Multi-GPU support: Automatic device mapping across available GPUs

### Use Cases

- Interactive chatbots with natural interruption
- Multi-turn reasoning tasks with context preservation
- Real-time conversational AI applications
- Production LLM serving with cost optimization

---

## Architecture

### System Architecture

![architecture](assets/grpc-qw.jpeg)

### Component Workflow

```mermaid
graph TB
    subgraph "Client Layer"
        User[User Application]
        SC1[Session-Based Client<br/>streaming_client.py]
        SC2[Bidirectional Client<br/>bidi_streaming_client.py]
    end

    subgraph "Network Layer"
        LB[Vertex AI Load Balancer]
        GRPC[gRPC/HTTP2<br/>Bidirectional Stream]
    end

    subgraph "Vertex AI Endpoint"
        subgraph "Custom Container on H100 80GB GPU"
            direction TB
            GS[gRPC Server :9000<br/>StreamDirectRawPredict]
            HS[HTTP Health :8080<br/>/health /ready /status]

            subgraph "Request Processing"
                RI[Request Iterator<br/>Loops through messages]
                CE[Cancellation Event<br/>Interrupt support]
                VAL[Payload Validation<br/>JSON, Base64, Size]
            end

            subgraph "Session Layer"
                SM[Session Manager<br/>Conversation History]
                HIST[(History Store<br/>LRU per session_id)]
            end

            subgraph "Transformers Inference Layer"
                IE[Qwen3OmniMoeForConditionalGeneration<br/>Audio + Text generation]
                FA[Flash Attention 2<br/>Memory efficient]
                TALK[Talker Component<br/>Audio output]
                Model[Qwen3-Omni 30B<br/>bfloat16]
            end
        end
    end

    User -->|1. Send prompt| SC1
    User -->|1. Send prompt| SC2
    SC1 -->|2. New stream<br/>per request| GRPC
    SC2 -->|2. One persistent<br/>stream| GRPC
    GRPC --> LB
    LB --> GS

    GS --> VAL
    VAL --> RI
    RI -->|3. For each request| CE
    CE -->|4. Cancel if needed| IE

    GS --> SM
    SM <--> HIST

    SM -->|5. Build prompt<br/>with history| IE
    IE --> FA
    FA --> Model
    Model -->|6. Generate sequence| IE
    IE --> TALK
    TALK -->|7. Decode audio| IE
    IE -->|8. Stream token/audio| GS
    GS -->|9. JSON response| GRPC
    GRPC -->|10. Token stream| SC1
    GRPC -->|10. Token stream| SC2
    SC1 -->|11. Display| User
    SC2 -->|11. Display| User

    SM -.->|Update history| HIST

    style GS fill:#e1f5ff
    style Model fill:#fff4e1
    style TALK fill:#f0e1ff
    style CE fill:#ffe1e1
    style VAL fill:#e1ffe1
```

**Key Architecture Decisions:**

- **Audio Generation**: Uses Qwen3OmniMoeForConditionalGeneration's native talker component
- **Session Manager**: Stores conversation history text for prompt construction
- **Flash Attention 2**: Memory-efficient attention for 2-3x speedup
- **Validation**: Structured error responses for invalid payloads (JSON, base64, size limits)
- **Full-Sequence Generation**: Audio requires complete generation before output (not token-by-token)

### Request/Response Flow

```mermaid
sequenceDiagram
    participant C as Client
    participant G as gRPC Server
    participant V as Validation
    participant S as Session Manager
    participant E as Inference Engine
    participant M as Qwen3-Omni

    C->>G: StreamDirectRawPredictRequest (JSON bytes)
    G->>V: Validate payload
    alt Invalid Payload
        V-->>G: Structured Error
        G-->>C: {"error": {"code": "...", "message": "..."}}
    end
    V->>S: Get/Create Session
    S-->>V: Conversation History
    V->>E: stream_generate(prompt + history)
    E->>M: Qwen3OmniMoeForConditionalGeneration

    loop Token/Audio Generation
        M->>E: Flash Attention 2 → generate sequence
        alt Text Token
            E->>G: {"type": "text", "content": "..."}
        else Audio Output
            E->>G: {"type": "audio", "content": "base64_wav", "format": "wav", "sample_rate": 24000, "final": true}
        end
        G->>C: StreamDirectRawPredictResponse

        alt User Interrupts
            C->>G: New Request on same stream
            G->>E: cancellation_event.set()
            E->>E: Abort gracefully
        end
    end

    S->>S: Update conversation history
    G->>C: [DONE] marker
```

---

## Quick Start

### Prerequisites

- Python 3.10+ (container uses Python 3.10 from Qwen base image)
- [uv](https://docs.astral.sh/uv/) package manager
- Docker (for container deployment)
- Google Cloud SDK (for Vertex AI deployment)
- NVIDIA GPU with CUDA 12.1+ (optional for local GPU inference)

### Installation

```bash
# Clone and enter directory
cd vertexai-grpc-qwen3-transformer

# Install base dependencies
uv sync

# For local server with GPU inference
uv sync --extra inference

# For client to call Vertex AI endpoints
uv sync --extra client

# Full development setup
uv sync --all-extras
```

### Configuration

```bash
# Copy example configuration
cp .env.example .env

# Edit .env with your values
nano .env
```

**Required environment variables:**

| Variable        | Description                              | Example               |
| --------------- | ---------------------------------------- | --------------------- |
| `PROJECT_ID`    | Google Cloud project ID                  | `my-project-123`      |
| `REGION`        | Google Cloud region                      | `us-east1`            |
| `HF_TOKEN`      | HuggingFace token for model access       | `hf_xxxxx`            |
| `ENDPOINT_NAME` | Vertex AI endpoint ID (after deployment) | `7369896698610450432` |

**Inference configuration (optional):**

| Variable              | Default    | Description                             |
| --------------------- | ---------- | --------------------------------------- |
| `MAX_TOKENS_LIMIT`    | `4096`     | Maximum tokens per generation request   |
| `DEFAULT_MAX_TOKENS`  | `1024`     | Default max tokens if not specified     |
| `DEFAULT_TEMPERATURE` | `0.7`      | Default sampling temperature            |
| `MAX_INPUT_SIZE`      | `2000000`  | Maximum input payload size (bytes)      |
| `MAX_AUDIO_SIZE`      | `10000000` | Maximum audio data size (bytes)         |
| `AUDIO_CHUNK_SIZE`    | `0`        | Audio streaming chunk size (0=disabled) |

**Transformers configuration (optional):**

| Variable              | Default             | Description                                              |
| --------------------- | ------------------- | -------------------------------------------------------- |
| `ATTN_IMPLEMENTATION` | `flash_attention_2` | Attention implementation (flash_attention_2/sdpa/eager)  |
| `ENABLE_AUDIO_OUTPUT` | `true`              | Enable audio output generation                           |
| `DEFAULT_SAMPLE_RATE` | `24000`             | Audio sample rate (Hz) for generation                    |
| `TORCH_COMPILE`       | `false`             | Enable torch.compile for faster inference (PyTorch 2.0+) |
| `DEVICE_MAP`          | `auto`              | GPU distribution strategy (auto/balanced/sequential)     |

---

## Local Testing

### Option 1: Mock Mode (No GPU Required)

**Best for:** Testing gRPC streaming without model download.

**Terminal 1 - Start Server:**

```bash
./scripts/run_local.sh --mock
```

Expected output:

```
=== Qwen 3 Omni gRPC Server (Local) ===
Device: cpu
Running in MOCK mode (no model loading)
gRPC server started on port 9000
Health check server started on port 8080
Server is ready to accept requests
```

**Terminal 2 - Test Client:**

```bash
# Interactive chat
uv run python examples/chat_completions_grpc.py --local --interactive

# Single prompt
uv run python examples/chat_completions_grpc.py --local --prompt "What is gRPC?"
```

**Verify Health:**

```bash
# Liveness check (container is running)
curl http://localhost:8080/health

# Readiness check (model is loaded)
curl http://localhost:8080/ready

# Detailed status (model info, active sessions)
curl http://localhost:8080/status

# gRPC health check (requires grpcurl)
grpcurl -plaintext localhost:9000 grpc.health.v1.Health/Check
```

### Option 2: GPU Inference

**Requirements:**

- NVIDIA GPU (80GB+ VRAM)
- CUDA 12.1+
- HF_TOKEN set in `.env`

**Terminal 1 - Start Server:**

```bash
./scripts/run_local.sh  # GPU is default
```

**Terminal 2 - Test Client:**

```bash
uv run python examples/chat_completions_grpc.py --local --interactive
```

### Option 3: Docker Local Testing

```bash
# Build container
docker build -t qwen-omni-grpc-server --build-arg HF_TOKEN=$HF_TOKEN .

# Run with mock inference (no GPU)
docker run -p 9000:9000 -p 8080:8080 -e MOCK_INFERENCE=1 qwen-omni-grpc-server

# Run with GPU (requires nvidia-docker)
docker run --gpus all -p 9000:9000 -p 8080:8080 -e HF_TOKEN=$HF_TOKEN qwen-omni-grpc-server
```



**Features:**

- **Real-time token streaming** - See responses as they generate, not after completion
- **Voice input with VAD** - Voice Activity Detection auto-sends after 1.5s of silence
- **Continuous listening mode** - Mic stays active between turns for natural conversation
- **Echo prevention** - Waits for audio playback to finish before resuming listening
- **Session-based history** - Conversation context maintained across turns
- **Interrupt support** - Stop generation mid-stream with new input
- **Max 20 second recordings** - Automatic cutoff for long audio inputs

**Voice Input Controls:**

- Click mic button to start recording
- Speak your question - auto-sends after 1.5s of silence
- Click mic button again to fully stop continuous listening
- Grace period prevents false triggers from background noise

---

## Deployment to Vertex AI

### Prerequisites

1. **Authenticate with Google Cloud:**

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project <YOUR_PROJECT_ID>
```

2. **Enable required APIs:**

```bash
gcloud services enable aiplatform.googleapis.com
gcloud services enable cloudbuild.googleapis.com
gcloud services enable artifactregistry.googleapis.com
```

3. **Configure `.env` file:**

```bash
PROJECT_ID=<your-project-id>
REGION=us-central1
HF_TOKEN=hf_xxxxx

# HuggingFace model ID
HF_MODEL_ID="Qwen/Qwen3-Omni-30B-A3B-Instruct"

# Deployment settings
ENDPOINT_NAME="qwen-omni-grpc-bidi-endpoint"
MODEL_NAME="qwen-omni-grpc-bidi"

# GPU Configuration (Single A100 80GB recommended for 30B model)
MACHINE_TYPE="a2-ultragpu-1g"
ACCELERATOR_TYPE="NVIDIA_A100_80GB"
ACCELERATOR_COUNT=1

# Transformers settings (for audio output generation)
ATTN_IMPLEMENTATION=flash_attention_2
ENABLE_AUDIO_OUTPUT=true
DEFAULT_SAMPLE_RATE=24000
DEVICE_MAP=auto
```

_Note: Qwen 3 Omni 30B requires ~60GB VRAM (bfloat16). **Recommended: Single A100 80GB** (`a2-ultragpu-1g` in us-central1) or H100 80GB (`a3-highgpu-1g`). Multi-GPU support is available via device_map=auto. The model is downloaded from HuggingFace at container startup._

### Deploy to Vertex AI

**Architecture: PyTorch CUDA Base Image with Transformers**

This project uses the `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel` Docker image as the base, with:

- Hugging Face Transformers installed from GitHub (for Qwen3-Omni audio support)
- Flash Attention 2 for efficient inference
- Native audio output generation via Qwen3-Omni's talker component
- CUDA 12.4 and PyTorch 2.4.0 pre-configured

The model is downloaded from HuggingFace at container startup (~5-10 minutes for 65GB model).

**Step 1: Run Deployment Script**

```bash
# Full deployment (builds with Cloud Build, uploads, deploys)
./scripts/deploy.sh

# Fresh deployment (useful for updating source-based transformers)
./scripts/deploy.sh --no-cache

# Skip build (use existing container image)
./scripts/deploy.sh --skip-build

# Run in detached mode (for long deployments)
./scripts/deploy.sh --detach
tail -f deploy.log
```

Deployment takes **~30-45 minutes**:

- Cloud Build (container): ~10-15 min
- Upload model to Vertex AI: ~3 min
- Undeploy existing models: ~5 min (if any)
- Deploy to endpoint: ~15-20 min (includes model download + Transformers init)

**Step 2: Get Endpoint ID**

```bash
# List endpoints
gcloud ai endpoints list --region=us-central1 --project=<PROJECT_ID>

# Example output:
# ENDPOINT_ID              DISPLAY_NAME
# 7369896698610450432     qwen-omni-grpc-endpoint
```

**Step 3: Update `.env` with Endpoint ID**

```bash
echo "ENDPOINT_ID=7369896698610450432" >> .env
```


## Testing the Endpoint

### Interactive Chat

```bash
# Chat with interrupt support
uv run python examples/chat_completions_grpc.py \
    --interactive \
    --endpoint <YOUR_ENDPOINT_ID>

# Type messages, press Ctrl+C during generation to interrupt
# Type 'clear' to reset conversation
# Type 'quit' to exit
```

### Single Prompt Test

```bash
# Quick test
uv run python examples/chat_completions_grpc.py \
    --prompt "What is machine learning in one sentence?" \
    --endpoint <YOUR_ENDPOINT_ID>
```

### True Bidirectional Streaming Test

```bash
# Test true bidirectional streaming with persistent connection
uv run python -m src.client.bidi_streaming_client \
    --endpoint 8170249904166273024
     \
    --project dw-genai-dev \
    --location us-central1

# This maintains a single gRPC stream for all messages
# Send messages while previous response is still generating
# to test instant interruption!
```

**What happens:**

1. Single persistent gRPC stream opens
2. You send multiple questions on the same stream
3. Each response is correctly decoded (double-wrap unwrapping)
4. Model stops correctly at end of turn (proper prompt formatting)

### Test Scripts

Test scripts are in the `tests/` directory for quickly verifying the endpoint. These are **manual integration scripts**, not unit tests (they are ignored by `pytest` to avoid accidental execution during CI).

#### `tests/run_endpoint.py` - Simple Text Streaming

```bash
# Basic text streaming test
uv run python tests/run_endpoint.py
```

Tests basic text-to-text streaming with a simple prompt ("What is 2+2?"). Uses configuration from `.env` file.

#### `tests/run_audio_endpoint.py` - Audio Input Test

```bash
# Test with audio file input
uv run python tests/run_audio_endpoint.py <audio_file.wav> [prompt]

# Examples:
uv run python tests/run_audio_endpoint.py speech.wav
uv run python tests/run_audio_endpoint.py speech.wav "Transcribe this audio"

# Text-only fallback test
uv run python tests/run_audio_endpoint.py --text-only
```

Tests multimodal audio+text input. Accepts WAV files (16kHz mono recommended) and optional custom prompts. Displays both text and audio response chunks.

#### `tests/run_bidi_endpoint.py` - True Bidirectional Streaming

```bash
# Test true bidirectional streaming
uv run python tests/run_bidi_endpoint.py
```

Tests true bidirectional streaming via `BidiStreamingTest` by:

1. Opening a single persistent gRPC stream
2. Sending multiple questions on the same stream
3. Demonstrating interruption capability
4. Showing a summary of all Q&A pairs received


Output example:

```
TRUE BIDIRECTIONAL STREAMING TEST
Opening persistent gRPC stream...

>>> Sending Q1: What is 2+2? Answer in one word.
Four
<<< Complete response: Four
----------------------------------------

>>> Sending Q2: What is the capital of France? One word only.
Paris
<<< Complete response: Paris

TEST SUMMARY
Questions sent: 3
Responses received: 3
Stream type: Single persistent connection (TRUE BIDI)
```

### Web Chatbot Interface

![chatbot ui](assets/app.png)

A browser-based chat interface with voice input and real-time streaming support.

**Prerequisites:** Set `ENDPOINT_ID` in `.env` after deploying to Vertex AI.

```bash
# Install webapp dependencies
uv sync --extra webapp

# Start the web app
./scripts/run_chatbot.sh
```

Open **http://localhost:8000** in your browser.

### Programmatic Usage

#### True Bidirectional Streaming (Recommended)

```python
import threading
import time
from src.client.bidi_streaming_client import BidirectionalStreamingClient, format_qwen_prompt, GenerationParameters

# Initialize client with persistent connection
client = BidirectionalStreamingClient(endpoint="7369896698610450432", project="<PROJECT_ID>", location="us-central1")

# Collect tokens
tokens = []


def receive_tokens():
    for token in client.start_stream("my-session"):
        if "[DONE]" in token:
            break
        tokens.append(token)
        print(token, end="", flush=True)


# Start receiver in background
receiver = threading.Thread(target=receive_tokens, daemon=True)
receiver.start()
time.sleep(1)  # Let stream establish

# Send multiple messages on same stream
client.send_message(format_qwen_prompt("What is 2+2?"))
time.sleep(3)  # Wait for response

client.send_message(format_qwen_prompt("What is the capital of France?"))
time.sleep(3)

# Close when done
client.close_stream()
```

#### Session-Based Streaming

```python
from src.client.streaming_client import StreamingPredictionClient, GenerationParameters

# Initialize client
client = StreamingPredictionClient(endpoint="7369896698610450432", project="<PROJECT_ID>", location="us-central1")

# Stream with cancellation support
tokens, cancel_fn = client.stream_generate_cancellable(
    prompt="Tell me about gRPC", session_id="my-session", parameters=GenerationParameters(max_tokens=500, temperature=0.7)  # For KV cache reuse
)

# Stream tokens
for token in tokens:
    print(token, end="", flush=True)
    if user_wants_to_stop:
        cancel_fn()  # Gracefully cancel
        break
```

---

## Advanced Features

### Bidirectional Streaming Patterns

This project provides **two bidirectional streaming implementations**:

#### 1. Session-Based Streaming

**File:** `src/client/streaming_client.py`

- ✅ New stream per request
- ✅ Session ID maintains KV cache across streams
- ✅ Maximum reliability
- ✅ Simpler implementation

**Use when:** You want simpler code and can tolerate brief stream setup overhead per message.

#### 2. True Bidirectional Streaming (Recommended)

**File:** `src/client/bidi_streaming_client.py`

- ✅ **One persistent gRPC stream** for entire conversation
- ✅ Client sends multiple messages on same stream
- ✅ Instant interruption (<10ms latency)
- ✅ Real-time chat interface
- ✅ Automatic protobuf double-wrap detection and unwrapping
- ✅ Correct Qwen ChatML prompt formatting (`<|im_start|>/<|im_end|>`)

**Use when:** You need low-latency, multi-turn conversations without connection overhead.

**Verified Test Results (2025-12-12):**

```
Q: "Hello Qwen"          → "Hello! How can I help you today?"
Q: "What is 2+2?"        → "2 + 2 is 4."
```

All responses received on a single persistent gRPC stream.

### Custom Method Routing

The `method_name` field allows routing to different handlers within your container.

**How it works:**

1. Vertex AI calls: `/google.cloud.aiplatform.v1.PredictionService/StreamDirectRawPredict`
2. Your client specifies `method_name`: `/custom.MyService/MyMethod`
3. Your container routes to custom handler based on `method_name`

**Built-in custom methods:**

- `/custom.CustomPredictor/CustomPredict` - Demo custom handler
- `/qwen.QwenService/Generate` - Qwen-specific handler
- Default handler (no method_name)

**Add custom method:**

Edit `src/server/grpc_server.py`:

```python
self._method_handlers: Dict[str, Callable] = {
    "/my.Service/Method": self._handle_my_method,
}


def _handle_my_method(self, input_bytes, context, cancellation_event):
    # Your custom logic here
    yield response
```

Redeploy: `./scripts/deploy.sh`

### Session Management

**Conversation History Persistence:**

- Each conversation gets a unique `session_id`
- Conversation history is stored per session for multi-turn context
- LRU eviction when limit reached (default: 100 sessions)
- 1-hour timeout for inactive sessions

**Context Management:**

- Transformers model maintains conversation context via prompt construction
- Each turn includes conversation history in the formatted prompt
- Session manager handles history storage and retrieval

**Usage:**

```json
{
  "prompt": "Your message",
  "session_id": "unique-session-id",
  "parameters": {
    "temperature": 0.7,
    "max_tokens": 512
  }
}
```

---

## API Reference

### Request Format

**JSON payload** (sent as bytes in `input` field):

```json
{
  "prompt": "What is in this audio?",
  "audio": "<base64_encoded_wav_bytes>",
  "session_id": "optional-session-id",
  "parameters": {
    "temperature": 0.7,
    "max_tokens": 1024
  }
}
```

**Field descriptions:**

| Field              | Type    | Required | Description                                    |
| ------------------ | ------- | -------- | ---------------------------------------------- |
| `prompt` or `text` | string  | Yes      | User message                                   |
| `audio`            | string  | No       | Base64-encoded audio input (WAV, 16kHz mono)   |
| `session_id`       | string  | No       | Session ID for conversation context            |
| `return_audio`     | boolean | No       | Enable audio output generation (default: true) |
| `parameters`       | object  | No       | Generation parameters                          |

### Response Format

Each `StreamDirectRawPredictResponse.output` contains a JSON string:

**Text token:**

```json
{
  "type": "text",
  "content": "Generated text content"
}
```

**Audio output (WAV format at 24kHz):**

```json
{
  "type": "audio",
  "content": "<base64_encoded_wav>",
  "format": "wav",
  "sample_rate": 24000,
  "final": true
}
```

**Error response (structured):**

```json
{
  "error": {
    "code": "INVALID_JSON",
    "message": "Invalid JSON payload: Expecting value at line 1",
    "details": { "position": 0, "line": 1 }
  }
}
```

**Error codes:**

| Code                | Description                            |
| ------------------- | -------------------------------------- |
| `INVALID_JSON`      | Malformed JSON or UTF-8 encoding error |
| `PAYLOAD_TOO_LARGE` | Input exceeds max size (default: 2MB)  |
| `INVALID_AUDIO`     | Invalid base64 audio encoding          |
| `AUDIO_TOO_LARGE`   | Audio exceeds max size (default: 10MB) |
| `MISSING_PROMPT`    | No `prompt` or `text` field provided   |
| `GENERATION_FAILED` | Inference error                        |

### Qwen ChatML Format

```
<|im_start|>user
{user message}
<|im_end|>
<|im_start|>assistant
{model response}
<|im_end|>
```

---

## Development

### Project Structure

```
vertexai-grpc-qwen3-transformer/
├── src/
│   ├── config.py                   # Centralized configuration (env vars)
│   ├── proto/                      # Shared protobuf definitions
│   │   ├── __init__.py
│   │   ├── prediction_service_pb2.py
│   │   └── prediction_service_pb2_grpc.py
│   ├── server/
│   │   ├── grpc_server.py          # Async gRPC server + health endpoints
│   │   ├── inference_engine.py     # Transformers inference engine with audio output
│   │   ├── session_manager.py      # Conversation history (LRU cache)
│   │   ├── prompt_processor.py     # Qwen multimodal processing
│   │   └── prompt_templates.py     # ChatML formatting
│   ├── client/
│   │   ├── streaming_client.py     # Session-based streaming client
│   │   └── bidi_streaming_client.py # True bidirectional client
│   └── webapp/                     # Web chatbot interface
│       ├── app.py                  # FastAPI + Socket.IO
│       ├── static/                 # CSS, JS assets
│       └── templates/              # HTML templates
├── examples/                       # Usage examples
│   └── chat_completions_grpc.py    # Interactive chat demo
├── tests/                          # All tests
│   ├── run_endpoint.py            # Basic text streaming test
│   ├── run_audio_endpoint.py      # Audio input test
│   ├── run_bidi_endpoint.py       # True bidi streaming test
│   └── ...
├── scripts/
│   ├── deploy.sh                   # Full deployment script
│   ├── deploy_custom.py            # Python SDK deployment
│   ├── run_local.sh               # Local server runner
│   ├── run_chatbot.sh             # Web chatbot runner
│   └── upload_model_to_gcs.sh     # GCS model uploader
├── protos/
│   └── prediction_service.proto    # gRPC proto source
├── Dockerfile                      # Production container
├── cloudbuild.yaml                # Cloud Build config
├── pyproject.toml                  # Dependencies (uv)
└── .env.example                    # Example configuration
```

### Generate Protobuf Code

```bash
# If you modify .proto files, regenerate to shared proto directory
uv run python -m grpc_tools.protoc \
    -I./protos \
    --python_out=./src/proto \
    --grpc_python_out=./src/proto \
    ./protos/prediction_service.proto

# Fix imports
sed -i 's/^import prediction_service_pb2/from . import prediction_service_pb2/' \
    src/proto/prediction_service_pb2_grpc.py
```

### Run Tests

This project distinguishes between unit tests and integration scripts.

**Unit Tests:**
```bash
# Run unit tests (standard pytest)
uv run pytest
```
*Note: Currently, most tests are integration-based and are excluded from default pytest collection.*

**Integration Scripts (Endpoint Verification):**
```bash
# Run specific integration tests against a live endpoint
uv run python tests/run_endpoint.py
uv run python tests/run_audio_endpoint.py <path_to_audio>
```

### Format Code

```bash
uv run ruff format .
uv run ruff check --fix .
```

---

## Troubleshooting

### Common Issues

**1. Connection Refused**

```
StatusCode.UNAVAILABLE
```

**Solutions:**

- Verify server running: `curl http://localhost:8080/health`
- Check correct ports: gRPC 9000, HTTP 8080
- For Vertex AI: check endpoint status in console

**2. Authentication Error**

```
google.auth.exceptions.DefaultCredentialsError
```

**Solutions:**

```bash
gcloud auth login
gcloud auth application-default login
```

**3. CUDA Out of Memory**

```
torch.cuda.OutOfMemoryError
```

**Solutions:**

- Reduce `max_tokens` (try 512 or 256)
- Use NVIDIA A100 80GB for the 30B model (~60GB VRAM required)
- Clear KV cache between sessions

**4. HuggingFace Model Download Fails**

```
OSError: Can't load tokenizer
```

**Solutions:**

- Set `HF_TOKEN` in `.env`
- Verify token has access to Qwen models
- Check internet connectivity

**5. Model Loading - How It Works**

The Qwen3-Omni model (~65GB) is downloaded from GCS at container startup:

1. **Upload model to GCS once** (one-time setup):

   ```bash
   ./scripts/upload_model_to_gcs.sh gs://your-bucket/qwen3-omni
   ```

2. **Set `MODEL_GCS_PATH` in `.env`:**

   ```bash
   MODEL_GCS_PATH=gs://your-bucket/qwen3-omni
   ```

3. **Deploy** - the model is downloaded from GCS using gsutil (parallel downloads):
   ```bash
   ./scripts/deploy.sh
   ```

**Expected logs during startup:**

```
Using AIP_STORAGE_URI GCS path: gs://your-bucket/qwen3-omni
  (Will download from GCS to local disk)
Downloading model from gs://your-bucket/qwen3-omni to /tmp/model
  Downloaded 65 files (15 safetensors)
Loading Qwen3OmniMoeForConditionalGeneration from /tmp/model
Using attention implementation: flash_attention_2
Model loaded successfully with flash_attention_2 attention
Model loaded successfully with talker component for audio generation
Async gRPC server started on port 9000
```

**Note:** Boot disk size is NOT configurable for Vertex AI Prediction endpoints (fixed at 100GB). The model is downloaded to `/tmp/model` which uses available disk space. Large models work because:

- Container startup probe allows extended initialization time (30+ minutes)
- HTTP health server starts immediately so Vertex AI sees the container is alive
- Model download (~5 min) + Transformers init (~10 min) completes before startup probe times out

**6. Model Download Fails**

```
Failed to download from GCS: AccessDeniedException
```

**Solutions:**

- Verify model was uploaded: `gsutil ls gs://your-bucket/qwen3-omni/`
- Check service account has `storage.objectViewer` permission:
  ```bash
  gsutil iam ch serviceAccount:YOUR_SA@developer.gserviceaccount.com:objectViewer gs://your-bucket
  ```

### Enable Debug Logging

In `.env`:

```bash
LOG_LEVEL=DEBUG
```

Or:

```bash
export LOG_LEVEL=DEBUG
./scripts/run_local.sh
```

### View Logs

**Local:**

```bash
# Logs appear in terminal where server runs
```

**Docker:**

```bash
docker logs <container-id>
```

**Vertex AI:**

```bash
gcloud logging read \
    'resource.type="aiplatform.googleapis.com/Endpoint"' \
    --project=<PROJECT_ID> \
    --limit=100
```

---

## Performance

### Latency Breakdown (Transformers with Flash Attention 2)

- Inference: ~20-50ms per token (Transformers + Flash Attention 2 on A100 80GB)
- First token latency: ~300-800ms (depends on prompt length and attention implementation)
- Audio generation: **<500ms to first audio chunk** (incremental async decoding)
- Serialization: <1ms (Protobuf)
- Network: ~10-20ms (region dependent)
- **Total: ~30-70ms per token, <1s for first audio response**

### Memory Requirements

- Model weights: ~60GB (30B params @ bfloat16)
- Inference memory: ~10-20GB (depends on context length)
- **Total VRAM: ~70-80GB recommended**
- Recommended GPU configuration:
  - **NVIDIA A100 80GB** (`a2-ultragpu-1g` in us-central1) - Single GPU
  - **NVIDIA H100 80GB** (`a3-highgpu-1g` in us-central1) - Higher performance
  - Multi-GPU: Supported via `device_map=auto` (automatic layer distribution)

### Transformers Optimizations

- **Flash Attention 2**: 2-3x faster inference, 40-50% memory reduction vs standard attention
- **Native Audio Generation**: Built-in talker component for text-to-speech output
- **Multi-GPU Support**: Automatic device mapping distributes model layers across GPUs
- **Torch Compile**: Optional 10-30% speedup with PyTorch 2.0+ compilation (requires warmup)
- **bfloat16 precision**: 2x memory reduction vs float32
- **HTTP/2 multiplexing**: Concurrent request support via gRPC

---

## References

- [Vertex AI Prediction Service Proto](https://github.com/googleapis/googleapis/blob/master/google/cloud/aiplatform/v1/prediction_service.proto)
- [Qwen3-Omni Model Card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [Vertex AI Custom Containers](https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements)
- [gRPC Python Documentation](https://grpc.io/docs/languages/python/)

### Deployment Timeouts & Initialization Issues

**Deployment Timeout**: The 30B model can take up to 20 minutes to load. If deployment fails with a timeout, ensure your `gcloud` timeout is sufficient (the script uses 1800s).

**Distributed Process Group Error**: If you see `ValueError: Default process group has not been initialized`, it's usually because the model expects a distributed environment even on a single GPU. This project includes robust initialization in `inference_engine.py`:

- Explicitly initializes `torch.distributed` with `init_method="env://"`.
- Sets default `RANK`, `WORLD_SIZE`, and `MASTER_ADDR` if missing.
- Supports both `nccl` (GPU) and `gloo` (CPU) backends.

**lm_head Attribute Error**: If you see `Qwen2OmniMoeTalkerForConditionalGeneration has no attribute lm_head`, you are using a standard PyPI version of `transformers`. You **must** install from source (as handled by the `Dockerfile` and `--no-cache` flag).

## License

[Apache 2.0](LICENSE)

---
