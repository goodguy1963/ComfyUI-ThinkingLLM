# Decision Router llama.cpp requirements

The ThinkingLLM Decision Router runs inference in the ComfyUI process. It does not launch `llama-server` or call an HTTP endpoint.

## Runtime capabilities

JamePeng 0.4.11+cu130 exposes the typed `Llama.create_decision` Clef adapter. ThinkingLLM uses it for Clef text and image choices when available. Older builds with the native decision-order export continue to use the original batch implementation. Restart ComfyUI after changing the build.

- **vLLM d3** works in the Community Image and Text Router and Decision Fields nodes. It reads the final logits of a single non-causal batch. Image mode uses MTMD embeddings and `llama_batch_ext_set_output_logits`. Keep the whole request within 2,048 tokens, including the image, question and options. Shorten route descriptions or input text if necessary. The first 52 codes in these four checkpoints are A through Z and AA through AZ. d3 scores choices only. With `include_reason` enabled, the node returns the decision with a null reason and a diagnostic.
- **Text routing** uses final-position logits for OpenJev 27B. Clef-Flash 9B and Clef 27B use the typed Clef adapter or the older extended decision-batch API (`llama_batch_ext_*`, `llama_process` and `llama_batch_ext_set_decision_order`). Both read native decision scores without generating an answer string.
- **Image routing:** OpenJev additionally needs MTMD image evaluation and Clef additionally needs MTMD image embedding APIs. The same native decision heads score the candidate routes after image encoding.

ThinkingLLM checks the selected model's required llama.cpp capabilities before downloading model weights. Image routing also checks for an MTMD handler and requires a matching vision projector. Missing capabilities produce a diagnostic in the ComfyUI error panel. Both image and text routing were tested in ComfyUI with Clef-Flash 9B and JamePeng 0.4.11+cu130 on Windows. Full-weight tests for Clef 27B and OpenJev 27B have not been recorded.

## Install a compatible build

Close ComfyUI before replacing llama-cpp-python. Use the exact Python interpreter that starts ComfyUI and select a JamePeng build whose compiled library exports the symbols above. A Python binding declaration alone is not sufficient: the symbols must exist in the native llama.cpp library too. The ThinkingLLM installer does not silently replace llama-cpp-python on Windows. A Windows x64 wheel for CPython 3.12 and CUDA 13.0 was verified with the router: JamePeng `0.4.5+cu130`, release `v0.4.5-cu130-win-20261025` (SHA-256 `188d68f915ad0ff10314ffd4e1d5ccb7376a3fd408ec24954143cfea0609abe1`). Other Python/CUDA combinations must be checked against their wheel's native symbols. The installer also does not replace an already importable backend just because a selected model's decision symbols are missing; do not try to upgrade the loaded native library from inside a running ComfyUI process.

On Linux, the installer's `THINKINGLLM_LLAMA_CPP_LINUX_SPEC` and `THINKINGLLM_LLAMA_CPP_LINUX_WHEEL_URL` settings are used only when the normal backend import fails and automatic installation is enabled. They do not trigger an upgrade when llama-cpp-python imports successfully but lacks the selected model's decision APIs. In that case, stop ComfyUI and install the selected compatible wheel or source build manually with the same Python interpreter, then restart. A source build remains opt-in with `THINKINGLLM_LLAMA_CPP_ALLOW_SOURCE_BUILD=1`; configure the CUDA toolchain first if GPU offload is required. These settings change only llama-cpp-python. They do not update PyTorch or Transformers.

After installing, restart ComfyUI so it loads the replacement native library. If a selected model still fails the capability check, the wheel or source build does not contain the required symbols. The node will stop before downloading the model.

## Models and licenses

Model GGUFs download on first use into `ComfyUI/models/LLM/GGUF`. Image nodes also download the matching projector (Q8_0 for d3, BF16 for Clef and OpenJev). Text nodes skip the projector.

| Model | Repository | Quantization | License |
| --- | --- | --- | --- |
| Clef-Flash 9B | [`ggml-org/Clef-Flash-GGUF`](https://huggingface.co/ggml-org/Clef-Flash-GGUF) | Q4_K_M | Apache-2.0 |
| Clef 27B | [`ggml-org/Clef-GGUF`](https://huggingface.co/ggml-org/Clef-GGUF) | Q4_K_M | Apache-2.0 |
| OpenJev 27B | [`ggml-org/OpenJev-GGUF`](https://huggingface.co/ggml-org/OpenJev-GGUF) | Q4_K_M | CC BY-NC-4.0 |
| d3-lite 0.8B | [`ggml-org/vllm-d3-lite-GGUF`](https://huggingface.co/ggml-org/vllm-d3-lite-GGUF) | Q8_0 | Apache-2.0 |
| d3-nano 2B | [`ggml-org/vllm-d3-nano-GGUF`](https://huggingface.co/ggml-org/vllm-d3-nano-GGUF) | Q8_0 | Apache-2.0 |
| d3-mini 4B | [`ggml-org/vllm-d3-mini-GGUF`](https://huggingface.co/ggml-org/vllm-d3-mini-GGUF) | Q4_K_M | Apache-2.0 |
| d3-flash 9B | [`ggml-org/vllm-d3-flash-GGUF`](https://huggingface.co/ggml-org/vllm-d3-flash-GGUF) | Q4_K_M | Apache-2.0 |

The d3-lite image and text paths were tested with JamePeng 0.4.5+cu130 and 0.4.11+cu130 on Windows. The other three sizes use the same [d3 decision format](https://huggingface.co/vllm-sr/d3-mini/blob/main/decision_config.json).

Commercial builds show the two Clef models only. OpenJev remains unavailable there because its model license is non-commercial. Commercial builds also follow ThinkingLLM's existing policy of requiring cleared models to be preinstalled rather than downloading weights at runtime.
