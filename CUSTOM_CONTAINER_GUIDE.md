# Building Custom gRPC Streaming Containers for Vertex AI

**A Focused Guide on StreamDirectRawPredict and Multimodal Inference with Audio Output**

This guide explains:

1. **What custom code is needed** to implement Vertex AI's `StreamDirectRawPredict` interface
2. **Why Hugging Face Transformers is used** for Qwen3-Omni audio generation

---

## Table of Contents

- [Why Hugging Face Transformers for Qwen3-Omni?](#why-hugging-face-transformers-for-qwen3-omni)
- [StreamDirectRawPredict: What You Need to Implement](#streamdirectrawpredict-what-you-need-to-implement)
- [Essential Custom Code](#essential-custom-code)
  - [1. Proto Definition](#1-proto-definition)
  - [2. Response Serialization (Critical)](#2-response-serialization-critical)
  - [3. Request Iterator Loop (Bidirectional)](#3-request-iterator-loop-bidirectional)
  - [4. Complete Async Server Implementation](#4-complete-async-server-implementation)
- [Transformers Integration with Audio Output](#transformers-integration-with-audio-output)
- [Client-Side Handling](#client-side-handling)
- [Deployment Essentials](#deployment-essentials)
- [Quick Reference](#quick-reference)

---

## Why Hugging Face Transformers for Qwen3-Omni?

### The Short Answer

**Hugging Face Transformers with Qwen3OmniMoeForConditionalGeneration enables native audio output generation** through the model's built-in talker component. This is essential for Qwen3-Omni's multimodal capabilities that vLLM doesn't yet support.

For Qwen3-Omni deployment on Vertex AI, Transformers provides:

- **Native audio generation** via talker component (text-to-speech)
- **Voice-to-voice capabilities** (audio input → audio output)
- **Flash Attention 2** for efficient inference (2-3x speedup, 40-50% memory reduction)
- **Multi-GPU support** via automatic device mapping

### Audio Output: The Critical Difference

**Why vLLM Doesn't Work for Qwen3-Omni Audio:**

vLLM's architecture focuses on text generation and doesn't support Qwen3-Omni's audio generation pipeline:

- No support for the talker component (audio decoder)
- No audio codec token processing
- Text-only inference engine

**What Transformers Provides:**

```python
from transformers import Qwen3OmniMoeForConditionalGeneration

# Load model with built-in talker component
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",  # Performance boost
    device_map="auto",  # Multi-GPU support
)

# Generate with audio output
outputs = model.generate(**inputs, return_audio=True)

# Audio is automatically decoded via talker component
audio_waveform = outputs.audios[0]  # 24kHz audio tensor
```

### Performance Optimizations

**Flash Attention 2**: Memory-efficient attention mechanism

| Metric          | Standard Attention | Flash Attention 2           |
| --------------- | ------------------ | --------------------------- |
| **Speed**       | Baseline           | 2-3x faster                 |
| **Memory**      | Baseline           | 40-50% reduction            |
| **Max Context** | Limited            | Extended (up to 32K tokens) |
| **Quality**     | Identical          | Identical                   |

**Multi-GPU Support**: Automatic layer distribution

```python
# Transformers automatically distributes layers across GPUs
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    model_path,
    device_map="auto",  # Automatic GPU distribution
)
# Model layers split across available GPUs for inference
```

### When to Use Transformers vs vLLM

| Use Case                          | Transformers        | vLLM                        |
| --------------------------------- | ------------------- | --------------------------- |
| **Audio output generation**       | ✅ Required         | ❌ Not supported            |
| **Multimodal (audio+text input)** | ✅ Native support   | ⚠️ Limited                  |
| **Text-only LLM serving**         | ⚠️ Lower throughput | ✅ Optimized (3-10x faster) |
| **Flash Attention 2**             | ✅ Supported        | ✅ Supported                |
| **Multi-GPU**                     | ✅ device_map       | ✅ Tensor parallelism       |
| **Concurrent batching**           | ⚠️ Manual           | ✅ Automatic                |

**Recommendation**: Use Transformers when you need audio output or multimodal capabilities. Use vLLM for text-only LLM serving with maximum throughput.

### The "Thinker/Talker" Architecture Split

Qwen3-Omni introduces a split architecture:

- **Thinker**: Handles multimodal understanding and reasoning.
- **Talker**: Optimized for high-quality speech generation.

This split requires specific class definitions currently only found in the `transformers` main branch. Using a standard PyPI release will result in `no attribute lm_head` errors because the "Talker" component won't be initialized correctly. Always install from source for Qwen3-Omni.

---

## StreamDirectRawPredict: What You Need to Implement

### The Vertex AI Contract

Your container must implement this gRPC service from `google.cloud.aiplatform.v1`:

```protobuf
service PredictionService {
  // Bidirectional streaming: client sends multiple requests, server streams responses
  rpc StreamDirectRawPredict(stream StreamDirectRawPredictRequest)
      returns (stream StreamDirectRawPredictResponse);
}

message StreamDirectRawPredictRequest {
  string endpoint = 1;      // Set by Vertex AI
  string method_name = 2;   // Optional: for custom routing
  bytes input = 3;          // YOUR JSON payload as bytes
}

message StreamDirectRawPredictResponse {
  bytes output = 1;         // YOUR response (tokens) as bytes
}
```

### Key Points

1. **`stream` on both sides** = True bidirectional streaming
2. **`bytes input`** = You define the JSON schema
3. **`bytes output`** = You define the response format
4. **Port 9000** = Default gRPC port (configurable via `AIP_GRPC_PORT`)
5. **Port 8080** = HTTP health check port (configurable via `AIP_HTTP_PORT`)

---

## Essential Custom Code

### 1. Proto Definition

Create `protos/prediction_service.proto`:

```protobuf
syntax = "proto3";

package google.cloud.aiplatform.v1;

service PredictionService {
  rpc StreamDirectRawPredict(stream StreamDirectRawPredictRequest)
      returns (stream StreamDirectRawPredictResponse);
}

message StreamDirectRawPredictRequest {
  string endpoint = 1;
  string method_name = 2;
  bytes input = 3;
}

message StreamDirectRawPredictResponse {
  bytes output = 1;
}
```

Generate Python code:

```bash
python -m grpc_tools.protoc \
    -I./protos \
    --python_out=./src/proto \
    --grpc_python_out=./src/proto \
    ./protos/prediction_service.proto

# Fix relative imports
sed -i 's/^import prediction_service_pb2/from . import prediction_service_pb2/' \
    src/proto/prediction_service_pb2_grpc.py
```

### 2. Response Serialization (Critical)

**This is the #1 source of bugs.** Vertex AI expects your handler to yield **raw bytes**, not protobuf objects.

```python
def _serialize_response(response_obj):
    """
    CRITICAL: Vertex AI wraps responses in an additional layer.

    Your handler yields: b"Hello"
    This serializer wraps: StreamDirectRawPredictResponse(output=b"Hello")
    Vertex AI sends to client: The wrapped protobuf

    If you yield protobuf objects, you get DOUBLE wrapping:
    - Tokens appear as '\n\x05Hello' instead of 'Hello'
    """
    if isinstance(response_obj, bytes):
        wrapped = prediction_service_pb2.StreamDirectRawPredictResponse(output=response_obj)
        return wrapped.SerializeToString()
    return response_obj.SerializeToString()
```

### 3. Request Iterator Loop (Bidirectional)

The key to bidirectional streaming is **looping through `request_iterator`**:

```python
async def StreamDirectRawPredict(self, request_iterator, context):
    """
    The request_iterator yields multiple requests from the same client stream.
    Each new request can interrupt the previous one.
    """
    current_cancel_event = None

    # Async for loop handles incoming requests on the same stream
    async for request in request_iterator:
        # 1. Interrupt previous generation if needed
        if current_cancel_event:
            current_cancel_event.set()

        current_cancel_event = asyncio.Event()

        # 2. Parse the JSON payload
        payload = json.loads(request.input.decode("utf-8"))
        prompt = payload.get("prompt", "")

        # 3. Route to generator and stream results
        async for response in self._handle_generation(prompt, current_cancel_event):
            yield response
```

### 4. Complete Async Server Implementation

Modern production servers use `grpc.aio` for better concurrency:

```python
import json
import asyncio
import grpc
from ..proto import prediction_service_pb2
from ..proto import prediction_service_pb2_grpc


def _serialize_response(response_obj):
    """Wrap raw bytes in protobuf for Vertex AI."""
    if isinstance(response_obj, bytes):
        wrapped = prediction_service_pb2.StreamDirectRawPredictResponse(output=response_obj)
        return wrapped.SerializeToString()
    return response_obj.SerializeToString()


class AsyncPredictionServicer(prediction_service_pb2_grpc.PredictionServiceServicer):
    def __init__(self, engine):
        self.engine = engine

    async def StreamDirectRawPredict(self, request_iterator, context):
        current_cancel_event = None

        async for request in request_iterator:
            if current_cancel_event:
                current_cancel_event.set()
            current_cancel_event = asyncio.Event()

            # Process input and stream tokens
            async for chunk in self.engine.stream_generate(request.input, current_cancel_event):
                # Ensure output is serialized to bytes
                yield json.dumps(chunk).encode("utf-8")


async def serve(engine, port=9000):
    server = grpc.aio.server()
    servicer = AsyncPredictionServicer(engine)

    # Custom registration with serializer
    rpc_handler = grpc.stream_stream_rpc_method_handler(
        servicer.StreamDirectRawPredict,
        request_deserializer=prediction_service_pb2.StreamDirectRawPredictRequest.FromString,
        response_serializer=_serialize_response,
    )

    # CRITICAL: Register under BOTH the standard v1 name AND the container-specific v1 name.
    # Vertex AI Custom Containers often look for 'google.cloud.aiplatform.container.v1.PredictionService'
    service_names = ["google.cloud.aiplatform.v1.PredictionService", "google.cloud.aiplatform.container.v1.PredictionService"]

    for service_name in service_names:
        generic_handler = grpc.method_handlers_generic_handler(service_name, {"StreamDirectRawPredict": rpc_handler})
        server.add_generic_rpc_handlers((generic_handler,))

    server.add_insecure_port(f"[::]:{port}")
    await server.start()
    await server.wait_for_termination()
```

---

## Transformers Integration with Audio Output

### Performance Optimizations for Qwen3-Omni

1. **Native Audio Generation**: Built-in talker component for text-to-speech
2. **Flash Attention 2**: 2-3x faster inference with lower memory
3. **Multi-GPU Support**: Automatic layer distribution via `device_map="auto"`
4. **Config Patching**: Ensure `tie_word_embeddings=False` to avoid attribute errors
5. **Async Incremental Decoding**: To achieve <500ms audio latency, decode audio codes in small chunks (e.g., 30 tokens) using a background thread pool (`loop.run_in_executor`) to prevent blocking the text generation loop.

### Audio Generation Flow

```
User Prompt
    ↓
Qwen3OmniMoeForConditionalGeneration.generate(return_audio=True)
    ↓
[Text Tokens] + [Audio Codec Tokens]
    ↓
Talker Component (decode audio codec tokens → waveform)
    ↓
24kHz Audio Waveform (tensor)
    ↓
Convert to WAV + Base64 encode
    ↓
Stream to client in JSON
```

---

## Client-Side Handling

### Protobuf Double-Wrap Detection

When using bidirectional streaming on Vertex AI, responses may be double-wrapped:

```python
def unwrap_if_double_wrapped(output_bytes: bytes) -> bytes:
    """
    Detect and unwrap Vertex AI's protobuf double-wrapping.
    Wire format: [0x0A] [length] [data]
    """
    if len(output_bytes) > 2 and output_bytes[0] == 0x0A:
        length = output_bytes[1]
        if len(output_bytes) == length + 2:
            return output_bytes[2:]
    return output_bytes
```

---

## Deployment Essentials

### Dockerfile (Production)

```dockerfile
FROM pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel

# Install system dependencies (ffmpeg, gcloud)
RUN apt-get update && apt-get install -y ffmpeg libsndfile1 curl git

# Install Transformers from Source (Required for Qwen3-Omni)
RUN pip install git+https://github.com/huggingface/transformers.git \
    accelerate flash-attn qwen-omni-utils soundfile librosa grpcio

# Copy code and generate protos
COPY . /app
WORKDIR /app
RUN python -m grpc_tools.protoc -I./protos --python_out=./src/proto \
    --grpc_python_out=./src/proto ./protos/prediction_service.proto

EXPOSE 8080 9000
ENTRYPOINT ["python", "-m", "src.server.grpc_server"]
```

---

## Quick Reference

| Component                 | Purpose                        | Key Code                           |
| ------------------------- | ------------------------------ | ---------------------------------- |
| **Proto definition**      | Define the gRPC contract       | `prediction_service.proto`         |
| **Custom serializer**     | Prevent double-wrapping        | `_serialize_response()`            |
| **Async Request loop**    | Enable bidirectional streaming | `async for req in request_iterator:`|
| **Cancellation handling** | Support interruption           | `asyncio.Event().set()`            |
| **Health endpoint**       | Vertex AI health checks        | Port 8080 `/health`                |

## Summary

This combination delivers low-latency multimodal streaming inference with native audio generation on Vertex AI. By using **Hugging Face Transformers**, you gain access to Qwen3-Omni's full multimodal capabilities while **gRPC bidirectional streaming** ensures a responsive, interactive user experience.
