# Models and backends

This guide describes ThinkingLLM's inference paths, curated model families, local discovery, and platform requirements.

## Choose a backend

### Transformers / Hugging Face

The HF path is the recommended default for Windows and Linux when you want the fewest installation complications. It powers:

- `ThinkingLLM`
- `ThinkingLLM (Advanced)`
- `ThinkingLLM Prompt Enhancer`

Some Gemma and Qwen tokenizers require `sentencepiece` or `tiktoken`. ThinkingLLM declares both dependencies and attempts to install a missing tokenizer backend at first load.

### GGUF / llama.cpp

The GGUF path powers:

- `ThinkingLLM (GGUF)`
- `ThinkingLLM (GGUF Advanced)`
- `ThinkingLLM Gemma 4 Audio (GGUF)`
- `ThinkingLLM Prompt Enhancer (GGUF)`

Multimodal GGUF inference requires a llama.cpp Python build with the chat handlers used by the selected architecture. The regular PyPI package may not include the required Qwen vision, Gemma 4, or MTMD audio support. Follow [Install llama-cpp-python](LLAMA_CPP_PYTHON_VISION_INSTALL.md) for platform-specific setup and verification.

### Whisper ASR

`ThinkingLLM Whisper ASR` uses `faster-whisper` for speech-to-text. It is independent of the Gemma 4 GGUF audio path and requires FFmpeg for general audio-file decoding.

### OpenAI-compatible API

The API node calls approved remote providers with credentials bound on the ComfyUI server. See [ThinkingLLM API](OPENAI_COMPATIBLE_API.md) for setup and security boundaries.

## Curated model families

ThinkingLLM ships model metadata in `hf_models.json` and `gguf_models.json`.

### Qwen vision-language

- **HF** includes Qwen3.5 0.8B/2B/4B/9B, Qwen3-VL 2B/4B/8B/32B and Qwen2.5-VL 3B/7B.
- **GGUF** includes Qwen3.8 27B, Qwen3.5 0.8B/2B/4B/9B/27B, Qwen3-VL 2B/4B/8B/32B and Qwen2.5-VL 3B/7B.

Catalog variants include selected Instruct, thinking, abliterated, heretic, unredacted, and uncensored releases.

Community vision nodes include [Qwen3-VL 2B Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) in Transformers and [GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF). The GGUF catalog pairs Q4_K_M, Q8_0 and F16 with the 2B Instruct Q8_0 projector. The Q4_K_M download including vision takes about 1.55 GB.

For [Qwen4 35B A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), select the entry ending in `00001-of-00003.gguf` for Q2_K, Q4_K_M or Q8_0. The loader checks space and retrieves the missing parts and Q8_0 projector. Keep all three parts of a quantization together. Q4_K_M with vision takes about 33.51 GB on disk. Use a llama.cpp build with Qwen4 support and `GenericMTMDChatHandler`.

### MiniCPM-V 4.7 1B

The [Community GGUF vision model](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B-gguf) uses the direct-answer template from the repository root. The thinking switch has no effect on these files. Keep `mmproj-model-f16.gguf` in the matching model directory. The loader uses `GenericMTMDChatHandler` and the embedded template.

### Qwen text-only

- **HF** includes Qwen3 0.6B/4B/8B and Qwen3.5 0.8B/2B/4B/9B.
- **GGUF** includes Qwen3.8 27B, Qwen3 4B/8B and Qwen3.5 0.8B/2B/4B/9B/27B.

The small Qwen3.5 checkpoints use the same Transformers requirements as 4B. For GGUF vision, keep each generic `mmproj-BF16.gguf` in its own model repository directory. Projectors from different sizes share the filename.

### LiquidAI LFM3-VL

The Community GGUF vision nodes offer [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF) in Q4_K_M and Q8_0 with the matching Q8_0 projector. The handler uses the embedded chat template and supports the thinking toggle. Disable thinking for short captions.

Use a build with native `lfm3` support and `GenericMTMDChatHandler`. Image inference was tested on Windows with Python 3.12 and [JamePeng 0.4.11+cu130](https://github.com/JamePeng/llama-cpp-python/releases/tag/v0.4.11-cu130-win-20261219). Version 0.4.5+cu130 has the Python handler but its native library rejects the architecture.

### Gemma 4 vision-language

- **HF:** Gemma 4 E2B/E4B, 12B, 26B-A4B, and 31B families
- **GGUF:** Gemma 4 E2B/E4B, 12B, 26B-A4B, and 31B families across selected quantizations

### Gemma 4 text-only

Selected E2B, E4B, 12B, 26B-A4B, and 31B HF variants are available in text workflows.

### Gemma 4 audio

The audio selector includes curated audio-capable Gemma 4 E2B, E4B, and 12B GGUF entries. Audio also depends on the selected mmproj and a compatible `Gemma4ChatHandler`; a model name alone does not guarantee audio support.

### Whisper

Available sizes include `tiny`, `base`, `small`, `medium`, `large-v3`, and `distil-large-v3`.

The catalog files are the authoritative current list. Dropdown contents can evolve between releases as models and compatibility information change.

## Model locations

ThinkingLLM uses the first configured ComfyUI `LLM` folder for downloads. HF snapshots go into its `Qwen-VL` subfolder. GGUF vision, text and decision models use its `GGUF` subfolder. An explicit custom GGUF catalog base directory still takes precedence.

To select a shared folder in `extra_model_paths.yaml`, put the `LLM` entry in its own section with `is_default: true`. This leaves other model categories unchanged. Restart ComfyUI after changing the configuration. Existing files in other configured folders remain discoverable.

Without a configured `LLM` folder, the standard locations are:

- HF snapshots: `ComfyUI/models/LLM/Qwen-VL/`
- GGUF models: `ComfyUI/models/LLM/GGUF/`
- compatible single-file checkpoints: `ComfyUI/models/text_encoders/`

Keep a GGUF model and its matching mmproj together. Local GGUF files with an mmproj are discovered even when they are not in the bundled catalog.

## Model labels

- `[installed]` means a catalog model was found in a configured `LLM`, `GGUF`, or `Qwen-VL` location.
- `[local]` means an uncatalogued compatible local model was discovered.

Labels are display-only. They do not alter saved model identities, and older saved display labels remain compatible where supported.

## Shared ComfyUI text encoders

Compatible checkpoints in `ComfyUI/models/text_encoders` appear in applicable selectors and are loaded through ComfyUI rather than copied into a second Transformers snapshot.

Supported examples include:

- Qwen3-VL 4B and 8B `.safetensors`, including `qwen3vl_8b_fp8_scaled.safetensors`
- Gemma 3 12B `.safetensors`, including `gemma-3-12b-it-heretic-v2_int8.safetensors`

The MiniMax H3/Qwen3-VL 32B conditioning checkpoint is excluded because it is not a complete text-generation model. ComfyUI-native generation supports one-beam sampling and prints terminal output after generation rather than streaming token-by-token.

## Community and commercial catalogs

Community dropdowns preserve normal model names and download behavior. Gated Hugging Face repositories still require acceptance of the model owner's terms and a read token.

Transformers remote Python code is disabled by default. To enable a custom architecture, an administrator must review it and set `THINKINGLLM_TRUSTED_HF_MODELS` to one or more comma-separated `org/repository@<40-character-commit-SHA>` entries. ThinkingLLM downloads those repositories at the pinned commit and enables custom code only for that verified snapshot. Local model directories and unpinned downloads continue to load with remote code disabled.

Commercial-release dropdowns include only reviewed, locked models and group entries by rights status. This restriction is intentionally separate from Community behavior.

## Platform notes

- **Windows GGUF:** install a matching `win_amd64` multimodal wheel for the Python version bundled with ComfyUI.
- **Linux GGUF:** ThinkingLLM checks the backend at first use and can install a verified matching JamePeng wheel. Environment overrides are documented in the installation guide.
- **Gemma 4 audio:** requires multimodal `llama-cpp-python` 0.3.36 or newer and an mmproj that reports audio support.
- **Whisper:** requires `faster-whisper`; file-path decoding also requires FFmpeg.
- **Hugging Face attention:** set `attention_mode` to `sage` to request SageAttention instead of Flash Attention 2. `auto` tries SageAttention, then Flash Attention 2, then PyTorch SDPA. On ROCm, SageAttention 1.0.6 uses its Triton backend when available in the same Python environment as ComfyUI. Unsupported models or attention inputs use SDPA. The GGUF node's `flash_attn` setting belongs to llama.cpp and does not select SageAttention.
- **Flash Attention:** support is strongest on Linux and falls back when unavailable.
- **Thinking controls:** Qwen3/Qwen3.5-style models generally respond most consistently to explicit thinking steering; other architectures may interpret it differently.

## Troubleshooting direction

- Missing or incompatible GGUF handlers: use [the llama.cpp installation guide](LLAMA_CPP_PYTHON_VISION_INSTALL.md).
- Unexpected response versus reasoning output: inspect `RAW_TRACE` and [Features and workflows](FEATURES_AND_WORKFLOWS.md).
- Remote provider setup or security errors: use [the API guide](OPENAI_COMPATIBLE_API.md).
- Duration or MiniMax structure questions: use [Duration-aware video prompts](VIDEO_PROMPT_DURATION.md).
