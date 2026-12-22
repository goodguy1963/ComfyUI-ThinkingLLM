# ComfyUI-ThinkingLLM

**ThinkingLLM** brings local Qwen, Gemma 4, LFM3-VL and Whisper models to [ComfyUI](https://github.com/comfyanonymous/ComfyUI). Use them to enhance prompts, analyze images and video, or transcribe audio. Decision nodes can route images and text to different workflow branches. You can also connect an approved OpenAI-compatible provider.

[**▶ Watch Your Computer Think on YouTube (6:12)**](https://youtu.be/MPTx_tk1qwU) · [Download the 4K MP4](https://raw.githubusercontent.com/goodguy1963/ComfyUI-ThinkingLLM/main/docs/thinkingllm-tour.mp4) · [Try the street edit](#live-token-streaming) · [Explore new ideas](#generate-more-ideas-from-one-prompt) · [OCR demo (18 s)](#read-text-from-an-image-ocr) · [Original YouTube walkthrough](https://youtu.be/K1JsvnzujOw)

<a href="https://youtu.be/MPTx_tk1qwU">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/thinkingllm-tour-poster.jpg">
    <img src="docs/thinkingllm-tour.gif" alt="One Street, Two Worlds. Compare a medieval market and a cyberpunk city made from one street photograph. Watch ThinkingLLM for ComfyUI on YouTube.">
  </picture>
</a>

**Who called a cab in the Middle Ages?** The editor added market stalls, but the yellow taxi survived both attempts. At **0:54**, watch the standard **ThinkingLLM** node spot the taxi and suggest a replacement in the token stream. Then compare the edits with the same two seeds. One modern detail still slips through.

At **2:03**, **Decision Router (Image)** sees only the generated picture. Watch the selected branch as the same street travels from a medieval market to the year 2150. At **2:47**, **Prompt Enhancer** explores unusual homes from just five words.

<details>
<summary>Explore 15 nodes and jump to a chapter</summary>

The 4K video includes English narration, optional English subtitles and 26 chapter markers.

| Start | Example |
| --- | --- |
| [0:00](https://youtu.be/MPTx_tk1qwU?t=0) | Spot the taxi in a medieval market |
| [0:06](https://youtu.be/MPTx_tk1qwU?t=6) | Compare the original street with the direct edit |
| [0:20](https://youtu.be/MPTx_tk1qwU?t=20) | Set the role, task and custom prompt in the standard ThinkingLLM node |
| [0:43](https://youtu.be/MPTx_tk1qwU?t=43) | Enable streaming and thinking |
| [0:54](https://youtu.be/MPTx_tk1qwU?t=54) | Watch 20 seconds of recorded tokens at their original speed |
| [1:14](https://youtu.be/MPTx_tk1qwU?t=74) | Check how the taxi becomes a written instruction |
| [1:33](https://youtu.be/MPTx_tk1qwU?t=93) | See what the image editor makes of the expanded prompt |
| [1:46](https://youtu.be/MPTx_tk1qwU?t=106) | Compare two seeds and spot the modern clothing |
| [2:03](https://youtu.be/MPTx_tk1qwU?t=123) | Route the finished image by what it shows |
| [2:19](https://youtu.be/MPTx_tk1qwU?t=139) | Change one line and visit the same street in 2150 |
| [2:35](https://youtu.be/MPTx_tk1qwU?t=155) | Follow the picture to the selected output |
| [2:47](https://youtu.be/MPTx_tk1qwU?t=167) | Start with five words in Prompt Enhancer |
| [3:02](https://youtu.be/MPTx_tk1qwU?t=182) | Explore three possible locations with a fixed image seed |
| [3:19](https://youtu.be/MPTx_tk1qwU?t=199) | Keep the text and change the image seed |
| [3:29](https://youtu.be/MPTx_tk1qwU?t=209) | Plan a four-shot walk through the tower |
| [3:43](https://youtu.be/MPTx_tk1qwU?t=223) | Send each line to a separate output with Story Split |
| [3:57](https://youtu.be/MPTx_tk1qwU?t=237) | Replace the glacier house door using a mask |
| [4:19](https://youtu.be/MPTx_tk1qwU?t=259) | Pass image dimensions to the Advanced GGUF node |
| [4:34](https://youtu.be/MPTx_tk1qwU?t=274) | Check the entrance with Decision Fields |
| [4:46](https://youtu.be/MPTx_tk1qwU?t=286) | Read two lines from a screenshot with OCR |
| [5:00](https://youtu.be/MPTx_tk1qwU?t=300) | Transcribe a client message and ask about the recording |
| [5:15](https://youtu.be/MPTx_tk1qwU?t=315) | Route the request for night views to lighting |
| [5:27](https://youtu.be/MPTx_tk1qwU?t=327) | Save the design rule for a local model or an API |
| [5:39](https://youtu.be/MPTx_tk1qwU?t=339) | Choose a model for image or text input |
| [5:51](https://youtu.be/MPTx_tk1qwU?t=351) | Choose a model for decisions or audio |
| [6:01](https://youtu.be/MPTx_tk1qwU?t=361) | Return to the street |

All new street and architecture images were generated at native 4K or higher in ComfyUI. The original input photo measures 1360 × 768. The terminal excerpt replays recorded model output at its original pace. The router passes the picture to the selected output. The API example shows configuration only.

</details>

> GPL-3.0 fork of Deaquay/ComfyUI-Qwen3.5-Uncensored, itself derived from huchukato/ComfyUI-QwenVL-Mod and 1038lab/ComfyUI-QwenVL. See [LICENSE](LICENSE).

## Highlights

- Local Transformers/Hugging Face and GGUF inference
- Image and video understanding with optional mask-focused analysis
- Gemma 4 audio understanding and Whisper speech-to-text
- Separate System, Task and Custom Prompt fields with built-in template replacement
- Optional image aspect ratios and direct **Get Image Size** connections on Advanced nodes
- Thinking-mode control, live terminal streaming, and a separate `RAW_TRACE` output
- Local image and text decision routing to named, lazily executed workflow branches
- Typed image and text decision fields with Boolean and bounded Integer outputs
- Curated model recommendations and preset-specific generation guidance
- Secure OpenAI-compatible API node for approved remote providers
- Existing compatible models are discovered instead of downloaded twice

## Quick install

### ComfyUI Manager (recommended)

1. Open **ComfyUI Manager** → **Install via Registry**.
2. Search for `ThinkingLLM`.
3. Click **Install** and restart ComfyUI.

### Manual install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/goodguy1963/ComfyUI-ThinkingLLM.git
cd ComfyUI-ThinkingLLM
python -m pip install -r requirements.txt
```

### Upgrading an existing installation

After updating the node pack, run `python -m pip install -r requirements.txt` from its directory using ComfyUI's Python environment. The HF nodes now target **Transformers 5.24.1 or later** with `huggingface-hub>=1.31.0,<3.0`. Check for conflicts with other custom nodes using `python -m pip check`.

For Windows portable, run this from the directory containing `python_embeded` and `ComfyUI`:

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-ThinkingLLM\requirements.txt
```

Restart ComfyUI and reload the editor. **Existing Task Prompt templates must use `{custom_prompt}` in place of `{input text}`.** See the [prompt example](#system-task-and-user-prompts) for the exact replacement.

For GGUF vision or Gemma 4 audio, also follow the [llama.cpp backend installation guide](docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md).

The Decision Router needs native llama.cpp decision APIs that are not present in every `llama-cpp-python` build. Check the [Decision Router runtime guide](docs/LLAMA_CPP_SYSTEMONE_INSTALL.md) before using it; the node checks compatibility but does not replace an already installed native runtime.

## Nodes at a glance

| Node | Backend | Purpose |
| --- | --- | --- |
| `ThinkingLLM` | Transformers / HF | Image and video understanding |
| `ThinkingLLM Advanced` | Transformers / HF | Full controls and `MASK_PREVIEW` |
| `ThinkingLLM Prompt Enhancer` | Transformers / HF | Text prompt enhancement |
| `ThinkingLLM (GGUF)` | llama.cpp | GGUF image and video understanding |
| `ThinkingLLM Advanced (GGUF)` | llama.cpp | GGUF advanced controls and `MASK_PREVIEW` |
| `ThinkingLLM Decision Router (Image)` | llama.cpp / OpenAI / OpenRouter | Image decisions routed to named branches |
| `ThinkingLLM Decision Router (Text)` | llama.cpp / OpenAI / OpenRouter | Text decisions routed to named branches |
| `ThinkingLLM Decision Fields (Image)` | llama.cpp / OpenAI / OpenRouter | Independent Boolean questions and bounded Integer decisions from images |
| `ThinkingLLM Decision Fields (Text)` | llama.cpp / OpenAI / OpenRouter | Independent Boolean questions and bounded Integer decisions from text |
| `ThinkingLLM Gemma 4 Audio (GGUF)` | llama.cpp | Gemma 4 audio understanding |
| `ThinkingLLM Whisper ASR` | faster-whisper | Speech-to-text transcription |
| `ThinkingLLM Prompt Enhancer (GGUF)` | llama.cpp | GGUF prompt enhancement |
| `ThinkingLLM System Prompt Preset` | Utility | Reusable system prompts as `STRING` |
| `ThinkingLLM API (OpenAI Compatible)` | Remote API | Approved OpenAI-compatible providers |
| `Story Split Node` | Utility | Split a story into four prompts for separate shots |
| `ThinkingLLM VRAM Cleanup` | Utility | Pass data through while clearing GPU cache or unloading models |

**Existing cleanup workflows.** If you used the old ThinkingLLM `VRAMCleanup` node, replace it with **ThinkingLLM VRAM Cleanup** (`ThinkingLLM_VRAMCleanup`) and reconnect its input and output. A different extension can own the old ID. Leave that extension’s own nodes in place.

The Transformers/HF nodes are the recommended default when you want the simplest installation. Choose GGUF when you specifically need quantized llama.cpp models or Gemma 4 audio.

### Live token streaming

1. Download the [original street photo](docs/thinkingllm-street.png). Connect **Load Image** to the standard **ThinkingLLM** node. Choose **Qwen3.5-2B** and **Custom prompt + image (no preset)**.
2. Enter the three fields below. The node substitutes your request for `{custom_prompt}` in the task. Reuse the system and task prompts when you try a different era.
3. Enable `stream_tokens_to_terminal` and `enable_thinking`. Turn off `keep_last_prompt` for a fresh run. The recording uses a text seed of `219` and a limit of `4096` tokens.
4. Connect `RAW_TRACE` and `RESPONSE` to separate **Preview as Text** nodes. Watch the terminal while the workflow runs. Thinking text appears only when the model and backend expose it.

| Field | Street example |
| --- | --- |
| System Prompt | You are a photo editor. Write precise instructions for an image editing model based on the reference image. |
| Task Prompt | Apply this request to the reference photo: `{custom_prompt}` Identify every visible element that would be out of place in the requested era. Explicitly replace each with a plausible counterpart while preserving placement and scale. Keep the same side-on framing. Describe the changes to visible objects and their surroundings. Return only the finished edit prompt in English, at most 160 words. |
| Custom Prompt | Turn this into a medieval market street. |

**Check the prompt before editing.** What takes the taxi’s place? Are the people still behind it? Does the storefront face the camera? Compare the model’s observations with the finished instructions. Pass only the reviewed edit prompt and the original photo to the image editor.

**Try the comparison yourself.** First send the short request directly to the image editor, bypassing any automatic rewriting. Then run the same editor with the expanded prompt. Keep the image, seed, sampler, steps and resolution fixed. For our two comparison runs we used `673119474135648` and `318492`.

Look closely at the pedestrians, too. Some still wear modern clothes in the expanded edit. You can use a mask for a second pass on those details.

For the second time period, enter `Take this street to a cyberpunk city in 2150.` Connect the generated picture to **Decision Router (Image)** with two routes named **Medieval** and **Cyberpunk**. The router sees the result, so the selected output reflects what the model recognized in the image.

In the recorded run, Clef-Flash 9B sent the market to output 1 (98.6% Medieval) and the city to output 2 (98.9% Cyberpunk). These scores describe the choice between the two supplied routes. The suggested refinements are examples of what you could connect next.

**How the entrance edit works.** The Advanced node’s `MASK_PREVIEW` highlights the area for the language model. We gave the image editor a separate instruction to fit a brass hatch inside the existing doorway, then used ComfyUI’s `ImageCompositeMasked` with the same mask to preserve the rest of the picture.

### Generate more ideas from one prompt

In **ThinkingLLM Prompt Enhancer**, enter `An unusual place to live.` and select **Creative Rewrite**. Set the text seed to **randomize**, leave `keep_last_prompt` off and connect `ENHANCED_OUTPUT` to the image workflow. Keep the image seed fixed at first. The words change between runs, so you can see how each new description shapes the architecture.

To reproduce the creative direction in the film, add this custom system prompt.

> Invent one extraordinary home in a surprising location. Write a single photoreal architectural photography prompt in 45 words. Include a clearly visible entrance door, material details, and dramatic natural light.

When you like the latest design, turn on `keep_last_prompt` and change only the image seed. To plan a sequence, pass the saved description to **ThinkingLLM Prompt Enhancer (GGUF)**, select **Custom Only** and ask for four camera shots of the same home, one per line.

**Story Split Node** takes the written sequence and sends up to four lines to `prompt_1` through `prompt_4`. Check the line breaks before you connect the outputs.

### System, task and user prompts

On the four HF and GGUF vision nodes, select **Custom prompt + image (no preset)** to write your own instructions. Put any role or output rules in `system_prompt`. Type your request in `custom_prompt` or connect a text node there. In `task_prompt`, write `{custom_prompt}` wherever that request belongs.

![ThinkingLLM in ComfyUI uses a system prompt, a task template and a custom prompt to extract the event name, dates and location from a poster.](docs/thinkingllm-prompts.png)

| Field | Example |
| --- | --- |
| Custom Prompt | `Make the car red.` |
| Task Prompt | `Keep the background unchanged. Apply this edit: {custom_prompt}` |
| Text sent to the model | `Keep the background unchanged. Apply this edit: Make the car red.` |

The node replaces every occurrence automatically. No separate String Replace node is needed. JSON braces and the inserted text stay intact. If the task has no placeholder, the request follows the task. Leave the task blank to use the request directly.

**Upgrading an existing template?** Replace every `{input text}` in the Task Prompt with `{custom_prompt}`. The old placeholder stops generation with a migration message. The text in Custom Prompt needs no changes.

Both text Prompt Enhancers accept the same `task_prompt` alongside `prompt_text` and `custom_system_prompt`. The API node uses `prompt`, `system_prompt` and `task_prompt`.

**Image proportions.** By default, `include_aspect_ratio` sends the exact reduced width-to-height ratio of the incoming image before internal cropping or resizing. For example, 5440 × 3072 becomes `85:48`. With only a video connected, the vision nodes use its frame shape. The API node reads local IMAGE dimensions and never downloads an `image_url` to determine its size.

On either **Advanced** node, connect both INT outputs from **Get Image Size** to `width` and `height`. This pair takes priority even when the switch is off. To omit the metadata, disconnect both and turn the switch off. The reference ratio alone does not set the target size. To request the same proportions, include `Keep the original aspect ratio of {aspect_ratio}.` in the task template. The placeholder becomes `adaptive` when no ratio is available.

### Read text from an image (OCR)

Load the [ORBIT poster](docs/orbit-poster.png) with **Load Image**, connect it to a ThinkingLLM vision node and choose **🔤 OCR — Extract Text**. The selected HF or GGUF vision model reads the image directly. No separate OCR package or service is required.

<a href="docs/thinkingllm-ocr.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/thinkingllm-ocr-poster.jpg">
    <img src="docs/thinkingllm-ocr.gif" alt="18-second demo showing how to connect Load Image to ThinkingLLM, select OCR and read the poster text in Preview as Text with Gemma 4.">
  </picture>
</a>

Leave Custom Prompt blank to read the whole page, or enter a scope such as `Only the invoice number and total`. Read the transcription from `RESPONSE`. The preset asks the model to preserve spelling and line breaks, mark unreadable spans with `[unclear]` and return `[no text]` for an empty page. For small print, crop to the relevant region or increase the visual token budget. Verify critical numbers against the original.

When transcribing code or chat logs, check any literal model control tags against the image. The response filter removes chat delimiters and reasoning blocks such as `<think>...</think>` even when those characters appear in the source.

### Decision Router

The Image and Text Decision Router nodes send each item to one named route. Provide a system prompt, route names and descriptions. Local options include Clef-Flash 9B, Clef 27B, OpenJev 27B and the [vLLM d3 family](#model-families). On first use, the node downloads the GGUF into `ComfyUI/models/LLM/GGUF` along with the matching projector for image inputs. All local options run in-process with llama.cpp. Enable `keep_model_loaded` to retain the model between runs.

Each node supports up to 52 route sockets. Empty branches stay idle. The `decision_json` output includes per-item decisions and normalized probabilities. The `route_index` output preserves the original 1-based socket numbers, even when you skip slots. For example, `route_03` returns `3`. Use a list-aware Switch for batches or unbatch the inputs to keep each index paired with its item.

**Using d3 in Decision Router or Decision Fields?** Keep the entire request within 2,048 tokens, including the image, instructions and choices. Shorten descriptions or input text if necessary.

The router can add a short explanation with `include_reason` when the backend supports generation. d3 and the typed Clef and OpenJev adapters in JamePeng 0.4.11 only score choices. They return the decision with `reason: null` and a diagnostic when you request an explanation.

You can also select the native **API** backend on either router. It supports OpenAI Decisions (`gpt-6-luna`) and OpenRouter's Decisions API; OpenRouter models are listed according to their text/image capabilities. API credentials stay in server-side profiles/environment variables rather than workflow files. See the [Decision Router API guide](docs/DECISION_ROUTER_API.md) for setup and limits.

Clef uses the typed decision adapter in JamePeng 0.4.11 or the native decision-batch API on older builds. OpenJev reads final-position logits. Image routing additionally requires MTMD vision support. Each node checks the selected capabilities before downloading model weights and reports missing symbols with an installation hint. See [Decision Router llama.cpp requirements](docs/LLAMA_CPP_SYSTEMONE_INSTALL.md) for the runtime details. OpenJev is CC BY-NC 4.0 and is hidden in commercial builds. Clef models are Apache-2.0.

![ThinkingLLM Decision Router example: an image is classified and routed to named fox, dog, cat, or none branches](docs/decision-router-example.png)

### Decision Fields

The Image and Text Decision Fields nodes evaluate independent questions and expose up to eight `BOOLEAN` values and eight `INT` values per node. Both types of output sockets appear only as fields are configured; Boolean sockets come first, followed by Integer sockets. Boolean fields use an adjustable probability threshold (default `0.5`), so separate conditions can both be true. Integer fields select from the configured range instead of parsing generated text. The range can contain at most 52 choices for compatibility with local decision heads; values outside it are clamped to the nearest bound and marked in `decision_json` as `below_min` or `above_max`.

Add a field by filling its name and question. Examples: `is_fox` / “Is a fox visibly present?” or `person_count` / “How many people are visible?” The model receives the shared system prompt plus each field question. Configured Boolean and Integer outputs appear dynamically and use their field names. Connected outputs remain in place if a field is cleared and return an execution blocker until it is configured again. `decision_json` retains the compact machine-readable results, including option probabilities and API confidence when available. The separate `decision` output gives a multiline summary of each item's chosen values without probability decimals. Batched values preserve input order.

For saving raw JSON as an indented `.json` file, ComfyUI's built-in **Save Text** node pretty-prints valid JSON when its format is set to `json`; it saves the file rather than converting the string for downstream nodes. Use the new `decision` output for an immediately readable workflow result.

API backends evaluate all fields for one input in a single request. Local models stay loaded once per node execution, but currently evaluate fields sequentially; multiple fields and larger image batches therefore increase inference time. Integer typing guarantees a valid bounded integer result, not counting accuracy. Test the selected model against representative labeled images before relying on counts in an automated workflow.

## Start a workflow

1. Add the ThinkingLLM node that matches your backend and task.
2. Select a model or an already installed local model.
3. Connect image, video, audio, mask, or text inputs as needed.
4. Connect `RESPONSE` or `ENHANCED_OUTPUT` to a text display or downstream prompt input.
5. Connect `RAW_TRACE` when you want generation diagnostics.

Useful defaults:

- Start with `enable_thinking=false` for transcription and short direct answers.
- Enable `stream_tokens_to_terminal` when diagnosing a slow or unhelpful generation.
- Resize very large images before inference to reduce context and memory pressure.
- Use the dedicated Gemma 4 Audio or Whisper node instead of assuming every multimodal model supports audio.

For explanations of thinking mode, model guidance, raw traces, audio, masks, and object-removal prompting, see [Features and workflows](docs/FEATURES_AND_WORKFLOWS.md).

## Model families

### Compact models in the Community catalog

| Model | Where to select it | Available formats |
| --- | --- | --- |
| Qwen3.5 0.8B and 2B | Vision nodes and text Prompt Enhancers | HF or GGUF in Q4_K_M, Q6_K, Q8_0 and BF16 |
| LiquidAI LFM3-VL-2B | GGUF vision nodes | Q4_K_M or Q8_0 with the Q8_0 projector |
| vLLM d3-lite 0.8B and d3-nano 2B | Image and Text Decision Router and Decision Fields | GGUF Q8_0 |
| vLLM d3-mini 4B and d3-flash 9B | Image and Text Decision Router and Decision Fields | GGUF Q4_K_M |

Keep each Qwen GGUF vision model's `mmproj-BF16.gguf` in its own model directory. Different sizes share the same filename. LFM3-VL requires a llama.cpp build with native `lfm3` support and `GenericMTMDChatHandler`. See [model setup](docs/MODELS_AND_BACKENDS.md) and [d3 runtime requirements](docs/LLAMA_CPP_SYSTEMONE_INSTALL.md) before choosing a build.

### Other supported families and local files

- Qwen3.8, Qwen3.5, Qwen3-VL, Qwen2.5-VL, and Qwen3
- Gemma 4 vision, text, and audio-capable GGUF variants
- Whisper `tiny` through `large-v3` and `distil-large-v3`
- Local compatible Transformers checkpoints and GGUF/mmproj pairs

See [Models and backends](docs/MODELS_AND_BACKENDS.md) for exact families, model locations, local discovery, platform notes, and backend requirements.

## Remote API node

`ThinkingLLM API (OpenAI Compatible)` supports approved OpenAI-compatible providers while keeping credentials on the ComfyUI server. Provider keys are not stored in workflows.

- [API setup, profiles, keys, and security](docs/OPENAI_COMPATIBLE_API.md)
- [API image inputs](docs/OPENAI_COMPATIBLE_API_IMAGES.md)

## Documentation

| Topic | Guide |
| --- | --- |
| Thinking, streaming, traces, audio, masks, and workflow behavior | [Features and workflows](docs/FEATURES_AND_WORKFLOWS.md) |
| Supported models, discovery, locations, and backend selection | [Models and backends](docs/MODELS_AND_BACKENDS.md) |
| GGUF / llama.cpp installation on Windows and Linux | [llama.cpp backend installation](docs/LLAMA_CPP_PYTHON_VISION_INSTALL.md) |
| Decision model runtime requirements | [Decision Router llama.cpp requirements](docs/LLAMA_CPP_SYSTEMONE_INSTALL.md) |
| Native OpenAI and OpenRouter decision APIs | [Decision Router API guide](docs/DECISION_ROUTER_API.md) |
| Match a video prompt to its duration | [Duration-aware video prompts](docs/VIDEO_PROMPT_DURATION.md) |
| Video preset recommendations and rationale | [Video preset settings](docs/VIDEO_PRESET_SETTINGS.md) |
| OpenAI-compatible API node | [API setup and security](docs/OPENAI_COMPATIBLE_API.md) |
| OpenAI-compatible image inputs | [API image inputs](docs/OPENAI_COMPATIBLE_API_IMAGES.md) |
| Maintainer and fork notes | [Maintainer notes](docs/MAINTAINER_NOTES.md) |

## Production deployment

This repository provides ComfyUI nodes, not a complete production runtime. For exposed or serverless workflows, review dependency locking, validation, secrets, cost controls, monitoring, and rollback before deployment. The [ComfyUI on RunPod production-readiness checklist](https://comfyrail.dev/production-readiness) is a useful starting point.

## Credits

- Deaquay/ComfyUI-Qwen3.5-Uncensored
- huchukato/ComfyUI-QwenVL-Mod
- 1038lab/ComfyUI-QwenVL
- Qwen Team (Alibaba Cloud)
- JamePeng/llama-cpp-python
- comfyanonymous/ComfyUI

Maintainer: [goodguy1963](https://github.com/goodguy1963)

## License

GPL-3.0. See [LICENSE](LICENSE).
