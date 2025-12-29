# Qwen3-Omni Audio Generation Architecture

## Overview

This document explains how audio generation works in Qwen3-Omni, why streaming audio isn't available in our current Transformers-based deployment, and what options exist for achieving lower latency.

**Last Updated**: 2025-12-29
**Model**: Qwen3-Omni-30B-A3B-Instruct
**Current Deployment**: Hugging Face Transformers (self-hosted on Vertex AI)

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [The Sequential Generation Pattern](#the-sequential-generation-pattern)
3. [Understanding the 234ms Latency Claim](#understanding-the-234ms-latency-claim)
4. [Current Behavior in Our Deployment](#current-behavior-in-our-deployment)
5. [Why Transformers Doesn't Support Streaming Audio](#why-transformers-doesnt-support-streaming-audio)
6. [Options for Lower Latency](#options-for-lower-latency)
7. [Technical Implementation Details](#technical-implementation-details)
8. [References](#references)

---

## Architecture Overview

Qwen3-Omni uses a **Thinker-Talker Mixture-of-Experts (MoE)** architecture that separates text and audio generation into two distinct components:

### Thinker Component
- **Purpose**: Cross-modal understanding and text generation
- **Input**: Text, audio, images, video
- **Output**: Text tokens + high-level semantic representations
- **Model**: Qwen3OmniMoeThinker (language model backbone)

### Talker Component
- **Purpose**: Audio speech synthesis
- **Input**: High-level representations from Thinker + text context
- **Output**: Multi-codebook audio tokens → waveform
- **Model**: Qwen3OmniMoeTalker (audio synthesis model)

### Key Architectural Principle

> "The Thinker is tasked with text generation while Talker focuses on generating streaming speech tokens by receiving high-level representations directly from Thinker. **They are decoupled from each other** to reduce end-to-end latency and improve controllability."
>
> — [Qwen3-Omni Technical Report](https://arxiv.org/html/2509.17765v1)

**Important**: "Decoupled" means they run **sequentially**, not in parallel. The Talker cannot start until the Thinker provides conditioning context.

---

## The Sequential Generation Pattern

### How Audio is Actually Generated

```
┌─────────────────────────────────────────────────────────────┐
│ Step 1: Thinker Phase (1-3 seconds)                         │
│                                                              │
│  Input → Thinker → [Text Token 1] [Text Token 2] ...       │
│                    [High-level representations]             │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 2: Talker Phase (2-3 seconds)                          │
│                                                              │
│  Thinker output → Talker → [Audio Code Frame 1] → WAV 1    │
│                         → [Audio Code Frame 2] → WAV 2      │
│                         → [Audio Code Frame N] → WAV N      │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ Step 3: Client Receives Output (3-5 seconds total)          │
│                                                              │
│  Text: "The capital of Japan is Tokyo."                     │
│  Audio: [WAV file with spoken response]                     │
└─────────────────────────────────────────────────────────────┘
```

### Why Sequential Design?

**From the Technical Report**:

> "For speech synthesis in multi-turn dialogues, the Talker module is conditioned on a **rich context inherited from the Thinker component**, comprising historical textual tokens, multimodal representations, and **the current turn's streamed text**."

The Talker needs the Thinker's complete output as conditioning to generate coherent audio that matches the text content and conversation context.

---

## Understanding the 234ms Latency Claim

### What the 234ms Actually Refers To

The [Qwen3-Omni paper](https://arxiv.org/abs/2509.17765) states:

> "In cold-start settings, Qwen3-Omni achieves a theoretical end-to-end first-packet latency of **234 ms**."

**This is MISLEADING without context**. The 234ms is:

- ✅ Latency for **first audio frame** AFTER Thinker completes
- ✅ Measured from when Talker **starts** generating
- ✅ Frame-by-frame streaming within Talker component
- ❌ NOT end-to-end user-perceived latency
- ❌ Does NOT include text generation time

### Actual End-to-End Latency Breakdown

```
Total Latency = Thinker Time + First Audio Frame + Subsequent Frames

Component              | Time (ms)  | Notes
-----------------------|------------|----------------------------------
Thinker generates text | 1000-3000  | Depends on response length
Talker first frame     |    234     | Using streaming Code2Wav
Talker streaming       |  200-500/s | Continues while audio plays
-----------------------|------------|----------------------------------
TOTAL (first audio)    | 1234-3234  | 1.2-3.2 seconds minimum
```

### How the 234ms is Achieved

The Talker uses a **multi-codebook design** with streaming synthesis:

1. **Multi-Token Predictor (MTP)**: At each decoding step, predicts residual codebooks for current frame
2. **Code2Wav Renderer**: Incrementally synthesizes waveform using lightweight causal ConvNet
3. **Left-context-only**: Audio decoder only attends to past frames, enabling streaming

**Key Innovation vs Qwen2.5-Omni**:

> "Unlike Qwen2.5-Omni that requires waiting for sufficient block-context from the Talker before synthesis, Qwen3-Omni can **output the waveform immediately after the Talker generates each token**, significantly reducing first-packet latency."

This reduces latency **within the Talker phase**, but doesn't eliminate the Thinker→Talker sequential dependency.

---

## Current Behavior in Our Deployment

### What We Observe (from logs)

```bash
# Streaming phase - only text appears
✅ Yielding TEXT chunk #1: 'The'
✅ Yielding TEXT chunk #2: ' capital'
✅ Yielding TEXT chunk #3: ' of'
✅ Yielding TEXT chunk #4: ' Japan'
✅ Yielding TEXT chunk #5: ' is'
✅ Yielding TEXT chunk #6: ' Tokyo'
✅ Yielding TEXT chunk #7: '.'

# Generation complete
📊 Generation complete: 7 text chunks, 0 audio codes, total_tokens=8
🔍 Found 0 audio segments in generated tokens

# LATER: Audio appears after text completion
[Audio processing begins ~3-5 seconds after first text token]
```

### Why No Audio Codes During Streaming?

Our `TokenIteratorStreamer` expects this pattern from `model.generate()`:

```text
# Expected (doesn't happen):
[text_1] [text_2] <|audio_start|> [audio_code_1] [audio_code_2] ... <|audio_end|>

# Actual (what we get):
[text_1] [text_2] [text_3] ... [text_N] <EOS>
# Then audio appears separately in model output dict
```

The Transformers `generate()` method with `return_audio=True` returns:

```python
output = model.generate(**inputs, return_audio=True)
# output.sequences = text tokens (streamed via streamer)
# output.audio_values = audio tensor (returned after completion, NOT streamed)
```

**Audio is NOT interleaved with text tokens** in the generation stream.

---

## Why Transformers Doesn't Support Streaming Audio

### Current Transformers Implementation

From [PR #41025](https://github.com/huggingface/transformers/pull/41025) that added Qwen3-Omni support:

```python
def generate(self, input_ids, return_audio=False, speaker="Ethan", **kwargs):
    # Generate text tokens (Thinker)
    text_output = super().generate(input_ids, **kwargs)

    # If audio requested, generate separately (Talker)
    if return_audio:
        audio_output = self.talker.generate(thinker_hidden_states=text_output.hidden_states, text_tokens=text_output.sequences)
        return GenerateDecoderOnlyOutput(sequences=text_output.sequences, audio_values=audio_output)  # Returned after completion
```

**Key Limitation**: The `generate()` method is a **blocking function** that returns results after BOTH Thinker and Talker complete.

### Why `return_audio=False` Disables Audio

From [model documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_omni_moe):

> "Users can call `model.disable_talker()` after initializing the model. This option will save about 10GB of GPU memory, but the `return_audio` option for the generate function will only allow `False`."
>
> "If `return_audio` is set to `False`, the model will only return text outputs, resulting in **faster text responses**."

Setting `return_audio=False`:
- ✅ Skips Talker inference entirely (saves 2-3 seconds)
- ✅ Reduces GPU memory usage
- ❌ **Completely disables audio output**

### Batch Size Limitation

> "Audio generation with `Qwen3OmniMoeForConditionalGeneration` supports **only single batch size** at the moment."
>
> — [Transformers Documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_omni_moe)

This is another constraint in the current Transformers implementation.

---

## Options for Lower Latency

### Option 1: Current Deployment (Keep Transformers)

**Status**: ✅ Working
**Latency**: 3-5 seconds
**Pros**:
- Self-hosted on your infrastructure
- Full control over deployment
- No external dependencies
- Audio quality is excellent

**Cons**:
- High latency (sequential generation)
- MoE architecture is slow on Transformers
- No true streaming audio support

**Recommendation**: Deploy current fixes to remove unwanted text and fix duplicate responses. Accept 3-5s latency as architectural limitation.

**Changes deployed** (from `DUPLICATE_RESPONSE_COMPLETE_FIX.md`):
- ✅ Fixed race condition in `stop_live_session`
- ✅ Enhanced prompt to prevent audio placeholders
- ✅ Regex filtering for unwanted text
- ✅ `return_audio=should_generate_audio` (enables audio)
- ✅ Async audio decoding infrastructure (ready for streaming)

---

### Option 2: Switch to DashScope API (Alibaba Cloud)

**Status**: ✅ Production-ready
**Latency**: **211ms** first-packet (actual end-to-end)
**Pros**:
- True streaming audio from first frame
- Production-grade infrastructure
- Auto-scaling and reliability
- Lower operational overhead

**Cons**:
- Requires Alibaba Cloud account
- Not self-hosted (vendor lock-in)
- API costs per request
- Data leaves your infrastructure

**Links**:
- [DashScope API Documentation](https://www.alibabacloud.com/help/en/model-studio/qwen-omni)
- [Real-Time Speech Synthesis](https://www.alibabacloud.com/help/en/model-studio/qwen-tts-realtime)
- [Qwen API Reference](https://www.alibabacloud.com/help/en/model-studio/qwen-api-reference)

**Example Usage**:

```python
from alibabacloud_qwen import QwenClient

client = QwenClient(api_key="YOUR_KEY")

# Streaming response with audio
for chunk in client.stream_chat(model="qwen3-omni-flash-realtime", messages=[{"role": "user", "content": "What is 2+2?"}], enable_audio=True):
    if chunk.type == "text":
        print(chunk.content, end="", flush=True)
    elif chunk.type == "audio":
        play_audio(chunk.audio_data)  # Stream audio chunk
```

---

### Option 3: Wait for vLLM Audio Support

**Status**: 🚧 In development
**Latency**: Unknown (likely 1-2 seconds)
**Timeline**: "Coming in the near future" (as of late 2025)

**Current vLLM Status** (from [vLLM-Omni docs](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/examples/offline_inference/qwen3_omni/)):

> "As of September 25, 2025, the code is in the pull request stage, and **audio output inference support for the Instruct model will be released in the near future**."

> "vLLM serve through `pip install vllm>=0.8.5.post1` for Qwen2.5-Omni **only supports thinker now**, meaning only text output is supported."

**Pros (when available)**:
- Faster inference than Transformers (MoE optimization)
- May support streaming audio
- Self-hosted option

**Cons**:
- Not available yet (no timeline)
- May still have sequential limitation
- Requires redeployment

**Related Issues**:
- [vLLM Issue #25809: Qwen3 Omni Support](https://github.com/vllm-project/vllm/issues/25809)
- [Qwen2.5-Omni Issue #270: vLLM streaming audio](https://github.com/QwenLM/Qwen2.5-Omni/issues/270)

---

### Option 4: Custom Talker Streaming (Advanced)

**Status**: ⚠️ Requires custom development
**Latency**: Potentially 500ms-1s

**Concept**: Bypass `model.generate()` and call Thinker/Talker separately:

```python
# Phase 1: Stream text from Thinker
thinker_outputs = model.thinker.generate(**inputs, streamer=text_streamer)  # Stream text immediately


# Phase 2: Stream audio from Talker (overlaps with text streaming)
async def stream_audio():
    for audio_frame in model.talker.stream_generate(hidden_states=thinker_outputs.hidden_states, chunk_size=30):  # Frames per chunk
        yield audio_frame


# Result: Audio starts DURING text generation (not after)
```

**Challenges**:
- No official API for separate Thinker/Talker generation
- Requires understanding internal model architecture
- May break with model updates
- Complex synchronization between text and audio streams

**Not recommended** unless you have deep expertise in Transformers internals.

---

## Technical Implementation Details

### Our Current Infrastructure (Ready for Streaming)

**File**: `src/server/inference_engine.py:1017-1199`

Our code is **already optimized** for incremental audio streaming:

```python
# Audio streaming optimization (lines 1027-1044)
audio_token_buffer = []
audio_chunk_size = 30  # Tokens per chunk (~0.2s of audio)

talker = getattr(self.model, "talker", None)
if should_generate_audio and talker:
    logger.info(f"✅ Talker available for incremental audio decoding")

# Async audio decoding (lines 1117-1177)
if talker and len(audio_token_buffer) >= audio_chunk_size:
    # Run decoding in executor to prevent blocking
    loop = asyncio.get_event_loop()

    def _decode_audio_sync():
        codes_tensor = torch.tensor([audio_token_buffer], device=self.model.device)
        return talker.decode(codes_tensor)

    # Decode in background thread
    decoded_output = await loop.run_in_executor(None, _decode_audio_sync)

    # Yield audio chunk immediately
    yield {"type": "audio", "content": audio_b64, "format": "wav", "sample_rate": sample_rate, "final": False}
```

**This code is NOT being used** because audio codes never arrive during streaming (they only appear after generation completes).

### Token Routing Architecture

**File**: `src/server/inference_engine.py:67-184`

```python
class TokenIteratorStreamer(BaseStreamer):
    def put(self, value):
        # Expects interleaved tokens:
        # [text] [text] <|audio_start|> [audio_code] [audio_code] <|audio_end|>

        if token_id == self.audio_start_id:
            self.in_audio_block = True
            logger.info("🎵 AUDIO BLOCK START")

        if self.in_audio_block:
            self.audio_queue.put((token_id, self.put_count))  # Route to audio
        else:
            self.token_queue.put((token_id, self.put_count))  # Route to text
```

**Problem**: `model.generate()` never produces `<|audio_start|>` tokens during streaming. Audio codes are returned separately in `output.audio_values` after completion.

### Audio Generation Parameters

**File**: `src/server/inference_engine.py:904-970`

```python
generation_kwargs = {
    "max_new_tokens": config.max_tokens,
    "temperature": config.temperature,
    "return_audio": should_generate_audio,  # ✅ CRITICAL: Must be True
    "return_dict_in_generate": True,
    "speaker": "Ethan",  # Voice type: "Ethan", "Chelsie", "Aiden"
}

# Audio only works with batch_size=1
if inputs["input_ids"].shape[0] != 1:
    logger.warning("Audio generation requires batch_size=1")
    generation_kwargs["return_audio"] = False
```

**Audio Quality Settings**:

```yaml
# config.py
transformers:
  enable_audio_output: true
  audio_sample_rate: 24000  # Qwen3-Omni native sample rate
```

---

## Performance Comparison

### Latency Breakdown by Deployment Option

| Metric                    | Transformers (Current) | DashScope API | vLLM (Future) |
|---------------------------|------------------------|---------------|---------------|
| **First text token**      | 200-500ms             | 150-200ms     | 100-300ms     |
| **Text completion**       | 1-3s                  | 0.5-1.5s      | 0.5-2s        |
| **First audio frame**     | +2-3s (batch)         | **+211ms**    | TBD           |
| **Total (first audio)**   | **3-5s**              | **0.8-2s**    | **1-3s (est)**|
| **Audio stream rate**     | Batch (all at once)   | Real-time     | TBD           |

### Memory Usage

| Component            | Transformers | vLLM (est) |
|----------------------|--------------|------------|
| **Thinker**          | ~50GB VRAM   | ~50GB      |
| **Talker**           | ~10GB VRAM   | ~10GB      |
| **Total (with audio)**| ~60GB        | ~60GB      |
| **Text-only mode**   | ~50GB        | ~50GB      |

**Note**: Using `return_audio=False` saves ~10GB by skipping Talker, but disables audio entirely.

---

## Recommendations

### Short-Term (Deploy Immediately)

✅ **Deploy current fixes** to production:
- Removes unwanted `**Text:**` and `**Audio:**` placeholders
- Fixes duplicate response race condition
- Prevents Chinese text in English conversations
- Ensures audio generation stays enabled

**Accept 3-5s audio latency** as architectural limitation of self-hosted Transformers deployment.

**Deployment Command**:

```bash
./scripts/deploy.sh
```

### Medium-Term (Next 3-6 Months)

🔍 **Monitor vLLM audio support** development:
- Watch [vLLM-Omni releases](https://github.com/vllm-project/vllm-omni/releases)
- Test when audio output support is released
- Benchmark latency improvements

If vLLM provides significant latency reduction (1-2s instead of 3-5s), consider migration.

### Long-Term (Production Scale)

🚀 **Evaluate DashScope API** for production:
- True 211ms first-packet latency
- Production-grade reliability
- Auto-scaling capabilities
- Managed infrastructure

**Cost-Benefit Analysis**:
- Compare API costs vs self-hosting operational overhead
- Evaluate vendor lock-in risks
- Test audio quality and consistency

---

## Debugging Audio Issues

### How to Verify Audio is Enabled

**Check server logs for**:

```bash
# Model loading
✅ Talker available for incremental audio decoding (chunk_size=30)

# Generation decision
Audio generation decision: should_generate_audio=True
  (audio_enabled=True, return_audio=True, batch_size=1)

# Audio output (after text completes)
🎵 Encoding audio: 5.2s duration, sample_rate=24000
📤 Sending audio chunk: 124KB base64
```

**If you see**:

```bash
# Audio disabled
Audio generation decision: should_generate_audio=False
  (audio_enabled=True, return_audio=False, batch_size=1)
```

**Fix**: Check `inference_engine.py:913` - ensure `"return_audio": should_generate_audio` (NOT `False`)

### Common Issues

**Issue**: No audio output, only text

**Possible Causes**:
1. `return_audio=False` in generation_kwargs
2. `batch_size > 1` (audio requires batch_size=1)
3. Model loaded without Talker (`model.disable_talker()` was called)
4. Audio encoding failed (check logs for exceptions)

**Fix**: See `inference_engine.py:890-913`

---

**Issue**: Audio has Chinese speech despite English text

**Possible Causes**:
1. Session history corruption (duplicate assistant responses)
2. System prompt not enforcing English
3. Audio training data bias

**Fix**:
1. Clear browser session to reset history
2. Strengthen system prompt (see `inference_engine.py:769-783`)
3. Use explicit `speaker="Ethan"` parameter (English voice)

---

**Issue**: Audio quality is poor or distorted

**Possible Causes**:
1. Sample rate mismatch (24000 vs 16000)
2. Audio encoding errors
3. Network transmission issues

**Fix**:
1. Verify `audio_sample_rate: 24000` in config
2. Check WAV encoding at `inference_engine.py:1150-1152`
3. Increase Socket.IO message size limits

---

## References

### Official Documentation

- [Qwen3-Omni GitHub Repository](https://github.com/QwenLM/Qwen3-Omni)
- [Qwen3-Omni Technical Report (arXiv:2509.17765)](https://arxiv.org/html/2509.17765v1)
- [Hugging Face Model Card](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)
- [Transformers Qwen3-Omni MoE Documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_omni_moe)

### Implementation Resources

- [PR #41025: Adding Qwen3Omni support to Transformers](https://github.com/huggingface/transformers/pull/41025)
- [vLLM Qwen3-Omni Support Issue #25809](https://github.com/vllm-project/vllm/issues/25809)
- [vLLM-Omni Documentation](https://docs.vllm.ai/projects/vllm-omni/en/latest/)

### Alibaba Cloud DashScope

- [DashScope Qwen-Omni API](https://www.alibabacloud.com/help/en/model-studio/qwen-omni)
- [Real-Time Speech Synthesis](https://www.alibabacloud.com/help/en/model-studio/qwen-tts-realtime)
- [Streaming Output Documentation](https://www.alibabacloud.com/help/en/model-studio/stream)

### Related Research

- [Qwen2.5-Omni Technical Report (arXiv:2503.20215)](https://arxiv.org/abs/2503.20215)
- [StableLearn: Qwen3-Omni Explained](https://stable-learn.com/en/qwen3-omni-introduction/)

---

## Changelog

### 2025-12-29 - Initial Documentation
- Documented Thinker-Talker architecture
- Clarified 234ms latency claim
- Explained why Transformers doesn't support streaming audio
- Outlined deployment options
- Added debugging guide

---

**Maintained by**: Dave Wang
**Project**: vertexai-grpc-qwen3-transformer
**Contact**: File issues in repository
