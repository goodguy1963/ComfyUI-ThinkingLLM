# ComfyUI-QwenVL GGUF prompt enhancer
#
# GGUF nodes powered by llama.cpp for Qwen-VL models, including Qwen3-VL and Qwen2.5-VL.
# Provides vision-capable GGUF inference and prompt execution.
#
# Models are loaded via llama-cpp-python and configured through gguf_models.json.
# This integration script follows GPL-3.0 License.
# When using or modifying this code, please respect both the original model licenses
# and this integration's license terms.
#
# Source: https://github.com/1038lab/ComfyUI-QwenVL

import base64
import ctypes
import gc
import hashlib
import importlib
import json
import os
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from thinkingllm_modules.AILab_LlamaCppInstaller import ensure_llama_cpp_backend

from thinkingllm_modules.AILab_OutputCleaner import OUTPUT_CLEANER_VERSION, OutputCleanConfig, clean_model_output, prompt_output_guard
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.model_management import throw_exception_if_processing_interrupted

# Import shared contracts directly; AILab_QwenVL remains a compatibility facade.
from thinkingllm_modules.AILab_StreamDisplay import (
    StreamDegenerationError,
    StreamDegenerationGuard,
    TerminalStreamDisplay,
    compose_streamed_model_output,
    extract_stream_token,
    strip_degenerate_repetition,
)
from thinkingllm_core.decision_router import is_decision_file
from thinkingllm_core.hf_models import ensure_cuda_vram_headroom
from thinkingllm_core.model_access import (
    download_hf_file_to_path,
    enforce_model_access,
    mark_catalog_files_installed,
    model_catalog_options,
    resolve_model_catalog_name,
)
from thinkingllm_core.prompt_contracts import (
    CUSTOM_PROMPT_INPUT,
    TASK_PROMPT_INPUT,
    render_task_prompt,
    QWEN_MAX_REASONING_BUDGET_TOKENS,
    QWEN_MIN_FINAL_ANSWER_TOKENS,
    QWEN_MIN_REASONING_BUDGET_TOKENS,
    QWEN_THINKING_BUDGET_POLICY_VERSION,
    VIDEO_DURATION_INPUT,
    apply_qwen_soft_thinking_directive,
    apply_video_duration_context,
    ensure_video_prompt_duration,
    estimate_qwen_text_tokens,
    resolve_qwen_output_token_plan,
    resolve_qwen_thinking_mode,
    resolve_video_duration,
    validate_minimax_source_duration,
)
from thinkingllm_core.prompt_state import (
    PROMPT_CACHE,
    _build_workflow_fingerprint,
    _make_node_state_key,
    build_node_input_signature,
    get_alternative_cache_key,
    get_cache_key,
    get_node_saved_prompt,
    get_node_saved_prompt_with_seed,
    load_node_prompt_state,
    log_llm_input,
    save_prompt_cache,
    set_node_saved_prompt,
)
from thinkingllm_modules.AILab_QwenVL_GGUF import (
    _is_gguf_start_shard,
    construct_llama_safely,
    read_gguf_architecture,
    register_active_gguf_loader,
    release_other_gguf_loaders,
    _filter_kwargs_for_callable,
    _find_existing_local_file_in_dirs,
    _gguf_search_dirs,
    _supports_reasoning_budget,
)


GGUF_PROMPT_TOOLTIPS = {
    "model_name": "GGUF text model from config or auto-detected local files. [installed] means the catalog model was found in a configured GGUF/LLM location; [local] means an uncatalogued local model. Missing GGUF files download on first use.",
    "prompt_text": "Type your scene idea or video description here; no separate text node is needed. The selected style transforms this text into a generation prompt. For image-to-video styles, include any source-frame details in your text because this node does not receive images.",
    "preset_system_prompt": "Preset enhancement style. Use Custom Only when you want custom_system_prompt to fully control the instruction.",
    "custom_system_prompt": "Optional extra instruction. Required when using Custom Only; otherwise it is prepended to the selected style.",
    "max_tokens": "Maximum new tokens for the enhanced prompt. The node dynamically caps Qwen reasoning to preserve at least two thirds of the available output for the final prompt.",
    "temperature": "Sampling randomness. Lower is more stable; higher is more varied.",
    "top_p": "Nucleus sampling cutoff. Lower values restrict token choice; 0.9 is a balanced default.",
    "repetition_penalty": "Values above 1.0 reduce repeated phrases in the enhanced prompt.",
    "english_output": "Ask the model to return the final enhanced prompt in English. MiniMax H3 presets already require English and bypass the generic paragraph translation pass so their official field structure remains intact.",
    "device": "auto prefers GPU when available. If generation is unexpectedly slow, run tools/check_llama_backend.py to verify llama.cpp GPU offload.",
    "keep_model_loaded": "Keep the GGUF model in memory after generation so repeated prompt enhancement skips model loading.",
    "seed": "Sampling seed. Reusing it with identical inputs can reuse the saved prompt result.",
    "keep_last_prompt": "Return the saved per-node prompt instead of generating a new one when available.",
    "stream_tokens_to_terminal": "Show clean wrapped generated tokens in the ComfyUI terminal. Streaming bypasses fixed-seed reuse for a fresh run.",
    "enable_thinking": "Request model reasoning/thinking when supported. The node calculates a reasoning cap before generation, reserves room for the final prompt, and disables thinking automatically when the available budget is too small or the backend cannot cap it.",
    "auto_finalization_retry": "If enabled, allows up to two finalization retries after an empty or reasoning-only response. The node automatically makes one direct-answer recovery attempt for reasoning-only output.",
    "hf_token": "Optional Hugging Face access token for private or gated GGUF downloads. It is passed only to the download call, never logged or cached, and the in-memory copy is dropped after the download attempt. Clear this field before saving or sharing workflows.",
}


def _parse_repo_quant_sizes(repo_key: str) -> dict[str, str] | None:
    """Parse bracket info from repo key like 'Gemma-4-E4B-it-GGUF [Q4:5.4GB|Q8:8GB|VRAM:~7GB]'.
    Returns a dict mapping quant names to size strings, or None if no bracket info."""
    import re
    match = re.search(r'\[([^\]]+)\]', repo_key)
    if not match:
        return None
    sizes: dict[str, str] = {}
    for part in match.group(1).split('|'):
        part = part.strip()
        if ':' in part:
            k, v = part.split(':', 1)
            sizes[k.strip()] = v.strip()
    return sizes if sizes else None


def _quant_from_filename(filename: str) -> str | None:
    """Extract quantization level from a GGUF filename stem.
    E.g. 'gemma-4-E4B-it-Q4_K_M.gguf' -> 'Q4'."""
    from pathlib import Path
    name = Path(filename).stem.upper()
    for q in ('BF16', 'F16', 'F32', 'Q8_0', 'Q6_K', 'Q5_K_M', 'Q5_K_S', 'Q4_K_M', 'Q4_K_S', 'Q3_K_M', 'Q3_K_S', 'Q2_K'):
        if q in name:
            return _QUANT_CANONICAL.get(q, q)
    return None

_QUANT_CANONICAL = {
    'BF16': 'BF16', 'F16': 'F16', 'F32': 'F32',
    'Q8_0': 'Q8', 'Q6_K': 'Q6',
    'Q5_K_M': 'Q5', 'Q5_K_S': 'Q5',
    'Q4_K_M': 'Q4', 'Q4_K_S': 'Q4',
    'Q3_K_M': 'Q3', 'Q3_K_S': 'Q3', 'Q2_K': 'Q2',
}

_EMPTY_THINK_RE = re.compile(r"<think[^>]*>\s*</think>", flags=re.IGNORECASE | re.DOTALL)
_LEADING_CLOSED_THINK_RE = re.compile(
    r"^\s*(?:<think[^>]*>.*?</think>\s*)+",
    flags=re.IGNORECASE | re.DOTALL,
)
_STREAM_HEARTBEAT_INTERVAL_SECONDS = 3.0
_PROMPT_ENHANCER_MAX_FINALIZATION_ATTEMPTS = 3
_STREAM_POLL_INTERVAL_SECONDS = 0.25
_PROMPT_ENHANCER_MIN_CONTEXT_LENGTH = 4096
_PROMPT_ENHANCER_MAX_CONTEXT_LENGTH = 32768


def _resolve_prompt_enhancer_context_length(config_context_length, prompt_tokens, max_tokens) -> int:
    try:
        configured = int(config_context_length)
    except Exception:
        configured = _PROMPT_ENHANCER_MAX_CONTEXT_LENGTH
    if configured <= 0:
        configured = _PROMPT_ENHANCER_MAX_CONTEXT_LENGTH
    try:
        prompt_budget = max(int(prompt_tokens), 0)
    except Exception:
        prompt_budget = 0
    try:
        generation_budget = max(int(max_tokens), 0)
    except Exception:
        generation_budget = 0
    requested = max(_PROMPT_ENHANCER_MIN_CONTEXT_LENGTH, prompt_budget + generation_budget + 1024)
    cap = min(configured, _PROMPT_ENHANCER_MAX_CONTEXT_LENGTH)
    return max(1024, min(cap, requested))


def _looks_like_prompt_planning(text: str) -> bool:
    if not text:
        return False
    return bool(
        re.search(
            r"(?im)^\s*(?:[-*]\s*)?(?:\*\*)?\s*(okay[,.:]?|first[,.:]?|next[,.:]?|then[,.:]?|wait[,.:]?|final\s+plan|final\s+check)\b",
            text,
        )
        or re.search(r"(?i)\b(i\s+(should|need|must|will|am\s+going\s+to|have\s+to))\b", text)
    )


def _prompt_output_is_usable(cleaned_text: str) -> bool:
    return bool(cleaned_text and not _looks_like_prompt_planning(cleaned_text))


def _preset_output_is_usable(cleaned_text: str, preset_name: str) -> bool:
    """Accept cleaned video output without imposing a second model schema gate."""
    resolved = resolve_video_duration(preset_name, 5.0)
    if resolved:
        # OutputCleaner already removes completed thinking blocks and returns
        # an empty string for unfinished ones. The target video model can
        # tolerate minor field and formatting irregularities, so rejecting a
        # non-empty final prompt here only creates false empty outputs.
        return bool((cleaned_text or "").strip())
    return _prompt_output_is_usable(cleaned_text)


def _merge_assistant_prefill(content_text: str, assistant_prefill: str) -> str:
    """Restore a chat-template prefill without duplicating a model-emitted field.

    Some Qwen GGUF chat templates return a literal empty ``<think>`` block
    before repeating the assistant prefill. Checking only the first visible
    characters made us prepend the field a second time, so an otherwise valid
    MiniMax result was rejected. Inspect the first final-answer text after any
    closed leading think block and insert the prefill there only when missing.
    """
    content = (content_text or "").strip()
    prefill = (assistant_prefill or "").strip()
    if not content or not prefill:
        return content

    leading_think = _LEADING_CLOSED_THINK_RE.match(content)
    answer_start = leading_think.end() if leading_think else 0
    answer = content[answer_start:].lstrip()
    if answer.casefold().startswith(prefill.casefold()):
        return content

    # An unfinished thinking block has no final answer to prefix.
    if not leading_think and re.match(r"^\s*<think\b", content, flags=re.IGNORECASE):
        return content

    separator = "" if prefill.endswith((" ", "\n")) else " "
    if leading_think:
        return f"{content[:answer_start]}{prefill}{separator}{answer}"
    return f"{prefill}{separator}{content}"


def _video_assistant_prefill(preset_name: str) -> str:
    """Start schema-only retries inside the target model's native format."""
    resolved = resolve_video_duration(preset_name, 5.0)
    if not resolved:
        return ""
    if resolved.get("provider") == "minimax_h3":
        return (
            "subject_definitions:"
            if resolved.get("video_mode") == "ref2va"
            else "integrated_multimodal_description:"
        )
    if resolved.get("provider") == "ltx_2_3":
        return "A"
    return ""


def _maybe_emit_prompt_stream_heartbeat(stage_label: str, started_at: float, last_status_at: float, full_text: str) -> float:
    now = time.monotonic()
    if (now - last_status_at) < _STREAM_HEARTBEAT_INTERVAL_SECONDS:
        return last_status_at
    cleaned_preview = clean_model_output(full_text, OutputCleanConfig(mode="prompt"))
    if _prompt_output_is_usable(cleaned_preview):
        return now
    elapsed = max(0.0, now - started_at)
    print(f"[QwenVL GGUF] {stage_label}: reasoning hidden; still generating... ({len(full_text)} chars, {elapsed:.1f}s)")
    return now


def _maybe_emit_prompt_waiting_heartbeat(stage_label: str, started_at: float, last_status_at: float) -> float:
    now = time.monotonic()
    if (now - last_status_at) < _STREAM_HEARTBEAT_INTERVAL_SECONDS:
        return last_status_at
    print("[QwenVL GGUF] waiting for first streamed chunk...")
    return now


def _maybe_emit_prompt_background_heartbeat(stage_label: str, started_at: float, last_status_at: float, full_text: str = "") -> float:
    now = time.monotonic()
    if (now - last_status_at) < _STREAM_HEARTBEAT_INTERVAL_SECONDS:
        return last_status_at
    elapsed = max(0.0, now - started_at)
    if not full_text:
        print("[QwenVL GGUF] generating...")
        return now
    print(f"[QwenVL GGUF] {stage_label}: generation in progress... ({len(full_text)} chars buffered, {elapsed:.1f}s)")
    return now


def _install_llama_abort_callback(llm, should_abort):
    try:
        llama_cpp_lib = importlib.import_module("llama_cpp.llama_cpp")
    except Exception:
        return None

    ctx = getattr(llm, "ctx", None)
    if ctx is None:
        ctx_holder = getattr(llm, "_ctx", None)
        ctx = getattr(ctx_holder, "ctx", None)
    callback_type = getattr(llama_cpp_lib, "ggml_abort_callback", None)
    set_abort_callback = getattr(llama_cpp_lib, "llama_set_abort_callback", None)
    if ctx is None or callback_type is None or set_abort_callback is None:
        return None

    def _active_callback(_):
        return bool(should_abort())

    def _inactive_callback(_):
        return False

    active_cb = callback_type(_active_callback)
    inactive_cb = callback_type(_inactive_callback)
    try:
        set_abort_callback(ctx, active_cb, ctypes.c_void_p())
    except Exception:
        return None

    def _clear_callback():
        try:
            set_abort_callback(ctx, inactive_cb, ctypes.c_void_p())
        except Exception:
            pass

    return active_cb, inactive_cb, _clear_callback


def _describe_prompt_enhancer_thinking(requested_thinking: bool, effective_thinking: bool, raw_text: str, *, retried: bool = False) -> str:
    raw = raw_text or ""
    raw_lower = raw.lower()
    if requested_thinking and not effective_thinking:
        raw_state = "budget_disabled"
    elif not requested_thinking:
        raw_state = "disabled"
    elif _EMPTY_THINK_RE.search(raw):
        raw_state = "think_empty"
    elif "<think" in raw_lower:
        raw_state = "think_present"
    else:
        raw_state = "think_hidden_or_absent"
    terminal_state = "off" if not effective_thinking else "hidden"
    pass_state = "retry" if retried else "single_pass"
    return (
        f"requested={bool(requested_thinking)} effective={bool(effective_thinking)} "
        f"raw={raw_state} terminal_reasoning={terminal_state} final_output=clean_prompt pass={pass_state}"
    )


# DEPRECATED: per-node state via set_node_saved_prompt / get_node_saved_prompt is used instead.
LAST_SAVED_PROMPT = None  # kept only to avoid ImportError in legacy importers

# Load per-node state at startup so keep_last_prompt works across restarts
load_node_prompt_state()

NODE_DIR = Path(__file__).parent
GGUF_CONFIG_PATH = NODE_DIR / "gguf_models.json"
PROMPT_CONFIG_PATH = NODE_DIR / "AILab_System_Prompts.json"


def load_prompt_config():
    if not PROMPT_CONFIG_PATH.exists():
        raise FileNotFoundError(f"[QwenVL] Missing AILab_System_Prompts.json at {PROMPT_CONFIG_PATH}")
    try:
        with open(PROMPT_CONFIG_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        qwen_text = data.get("qwen_text") or {}
        styles = qwen_text.get("styles")
        translation_prompt = qwen_text.get("translation_prompt")
        if not styles or not translation_prompt:
            raise ValueError("AILab_System_Prompts.json must include qwen_text.styles and qwen_text.translation_prompt")
        return {"styles": styles, "translation_prompt": translation_prompt}
    except Exception as exc:
        raise RuntimeError(f"[QwenVL] Failed to load AILab_System_Prompts.json: {exc}") from exc


PROMPT_CONFIG = load_prompt_config()
STYLES = PROMPT_CONFIG.get("styles", {})
CUSTOM_ONLY_STYLE = "✍️ Custom Only (no preset)"


def _safe_dirname(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return "unknown"
    return "".join(ch for ch in value if ch.isalnum() or ch in "._- ").strip() or "unknown"


def _model_name_to_filename_candidates(model_name: str) -> set[str]:
    raw = (model_name or "").strip()
    if not raw:
        return set()
    candidates = {raw, f"{raw}.gguf"}
    if " / " in raw:
        tail = raw.split(" / ", 1)[1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    if "/" in raw:
        tail = raw.rsplit("/", 1)[-1].strip()
        candidates.update({tail, f"{tail}.gguf"})
    return candidates


def _as_filename_list(value) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        return []

    filenames: list[str] = []
    for item in values:
        name = Path(str(item)).name
        if name and name not in filenames:
            filenames.append(name)
    return filenames


def _filename_aliases_for(payload, key: str | None) -> list[str]:
    if not isinstance(payload, dict) or not key:
        return []
    return _as_filename_list(payload.get(key) or payload.get(Path(key).name))


def _filename_search_candidates(filename: str, aliases: list[str] | None = None) -> list[str]:
    return _as_filename_list([filename, *(aliases or [])])


class ThinkingLLM_QwenVL_GGUF_PromptEnhancer:
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("ENHANCED_OUTPUT", "RAW_TRACE")
    FUNCTION = "process"
    CATEGORY = "ThinkingLLM"

    def _load_backend(self):
        return ensure_llama_cpp_backend(require_vision_handlers=False)

    def __init__(self):
        self.llm = None
        self.current_signature = None
        self.is_qwen35 = False
        self.gguf_models = self.load_gguf_models()
        self.styles = STYLES
        register_active_gguf_loader(self)

    @staticmethod
    def _scan_local_gguf_text_models(base_dir: Path, existing_filenames: set[str]) -> dict[str, dict]:
        """Scan the GGUF base directory for locally available text-only .gguf files."""
        local_models: dict[str, dict] = {}
        if not base_dir.exists() or not base_dir.is_dir():
            return local_models
        try:
            for gguf_file in base_dir.rglob("*.gguf"):
                if not gguf_file.is_file():
                    continue
                # Skip mmproj files — they are vision projectors, not text models
                if "mmproj" in gguf_file.name.lower() or is_decision_file(gguf_file.name) or not _is_gguf_start_shard(gguf_file.name):
                    continue
                if gguf_file.name in existing_filenames:
                    continue
                display = f"[local] {gguf_file.name}"
                local_models[display] = {
                    "filename": str(gguf_file),
                    "is_local": True,
                    "commercial_status": "local",
                    "repo_id": None,
                    "alt_repo_ids": [],
                    "author": None,
                    "repo_dirname": gguf_file.parent.name,
                    "context_length": 32768,
                }
        except PermissionError:
            pass
        if local_models:
            print(f"[QwenVL] Discovered {len(local_models)} local GGUF text model(s) on disk")
        return local_models

    @staticmethod
    def load_gguf_models():
        fallback = {
            "base_dir": "LLM/GGUF",
            "models": {},
        }
        data = {}
        if GGUF_CONFIG_PATH.exists():
            try:
                with open(GGUF_CONFIG_PATH, "r", encoding="utf-8") as fh:
                    data = json.load(fh) or {}
            except Exception as exc:
                print(f"[QwenVL] gguf_models.json load failed: {exc}")

        base_dir = data.get("base_dir") or fallback["base_dir"]

        models: dict[str, dict] = {}

        # Legacy/custom direct entries (optional)
        legacy_models = data.get("models") or {}
        if isinstance(legacy_models, dict):
            for name, entry in legacy_models.items():
                if isinstance(entry, dict):
                    models[name] = entry

        # Text-only catalog (use Qwen_model; do not use qwenVL_model here)
        qwen_repos = data.get("Qwen_model") or {}
        if isinstance(qwen_repos, dict):
            seen_display_names: set[str] = set()
            for repo_key, repo in qwen_repos.items():
                if not isinstance(repo, dict):
                    continue
                author = repo.get("author") or repo.get("publisher")
                repo_name = repo.get("repo_name") or repo.get("repo_name_override") or repo_key
                _defaults_raw = repo.get("defaults")
                defaults: dict = _defaults_raw if isinstance(_defaults_raw, dict) else {}
                repo_id = repo.get("repo_id")
                alt_repo_ids = repo.get("alt_repo_ids") or []
                local_filenames = repo.get("local_filenames") or repo.get("local_model_files") or {}
                model_files = repo.get("model_files") or []
                quant_sizes = _parse_repo_quant_sizes(repo_key)
                for model_file in model_files:
                    # Prefer short names in UI: just the filename.
                    display = Path(model_file).name
                    if quant_sizes:
                        q = _quant_from_filename(model_file)
                        if q and q in quant_sizes:
                            display = f"{display} [~{quant_sizes[q]}]"
                    if display in seen_display_names:
                        display = f"{display} ({repo_key})"
                    seen_display_names.add(display)
                    entry = dict(defaults)
                    entry.update(
                        {
                            "commercial_status": repo.get("commercial_status", "unclear"),
                            "author": author,
                            "repo_dirname": repo_name,
                            "repo_id": repo_id,
                            "alt_repo_ids": alt_repo_ids,
                            "filename": model_file,
                            "local_filenames": _filename_aliases_for(local_filenames, model_file),
                        }
                    )
                    models[display] = entry

        # Scan filesystem for locally available models not in JSON config
        # Collect all directories to scan: the configured base_dir + any extra LLM paths from ComfyUI
        search_dirs = _gguf_search_dirs(base_dir)
        mark_catalog_files_installed(models, search_dirs)
        existing_filenames = {Path(e.get("filename", "")).name for e in models.values() if e.get("filename")}
        for scan_dir in search_dirs:
            local_models = ThinkingLLM_QwenVL_GGUF_PromptEnhancer._scan_local_gguf_text_models(scan_dir, existing_filenames)
            models.update(local_models)
            existing_filenames.update(Path(e.get("filename", "")).name for e in local_models.values() if e.get("filename"))

        return {"base_dir": base_dir, "models": models}

    @classmethod
    def INPUT_TYPES(cls):
        styles = [CUSTOM_ONLY_STYLE] + [name for name in STYLES if "NSFW" not in name.upper()]
        preferred_style = "📝 Enhance"
        default_style = preferred_style if preferred_style in styles else (styles[0] if styles else "📝 Enhance")
        temp = cls.load_gguf_models()
        model_keys = model_catalog_options(temp.get("models") or {}) or ["(no GGUF models found)"]
        default_model = model_keys[0]
        return {
            "required": {
                "model_name": (model_keys, {"default": default_model, "tooltip": GGUF_PROMPT_TOOLTIPS["model_name"]}),
                "prompt_text": ("STRING", {
                    **CUSTOM_PROMPT_INPUT[1],
                    "tooltip": CUSTOM_PROMPT_INPUT[1]["tooltip"] + " " + GGUF_PROMPT_TOOLTIPS["prompt_text"],
                }),
                "preset_system_prompt": (styles, {"default": default_style, "tooltip": GGUF_PROMPT_TOOLTIPS["preset_system_prompt"]}),
                "custom_system_prompt": ("STRING", {"default": "", "multiline": True, "tooltip": GGUF_PROMPT_TOOLTIPS["custom_system_prompt"]}),
                "max_tokens": ("INT", {"default": 1024, "min": 32, "max": 16384, "tooltip": GGUF_PROMPT_TOOLTIPS["max_tokens"]}),
                "temperature": ("FLOAT", {"default": 0.7, "min": 0.1, "max": 1.0, "tooltip": GGUF_PROMPT_TOOLTIPS["temperature"]}),
                "top_p": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "tooltip": GGUF_PROMPT_TOOLTIPS["top_p"]}),
                "repetition_penalty": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0, "tooltip": GGUF_PROMPT_TOOLTIPS["repetition_penalty"]}),
                "english_output": ("BOOLEAN", {"default": False, "tooltip": GGUF_PROMPT_TOOLTIPS["english_output"]}),
                "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "tooltip": GGUF_PROMPT_TOOLTIPS["device"]}),
                "keep_model_loaded": ("BOOLEAN", {"default": False, "tooltip": GGUF_PROMPT_TOOLTIPS["keep_model_loaded"]}),
                "seed": ("INT", {"default": 1, "min": 1, "max": 2**32 - 1, "tooltip": GGUF_PROMPT_TOOLTIPS["seed"]}),
                "keep_last_prompt": ("BOOLEAN", {"default": False, "tooltip": GGUF_PROMPT_TOOLTIPS["keep_last_prompt"]}),
                "stream_tokens_to_terminal": ("BOOLEAN", {"default": False, "tooltip": GGUF_PROMPT_TOOLTIPS["stream_tokens_to_terminal"]}),
                "enable_thinking": ("BOOLEAN", {"default": True, "tooltip": GGUF_PROMPT_TOOLTIPS["enable_thinking"]}),
                "auto_finalization_retry": ("BOOLEAN", {"default": False, "tooltip": GGUF_PROMPT_TOOLTIPS["auto_finalization_retry"]}),
                "hf_token": ("STRING", {"default": "", "multiline": False, "tooltip": GGUF_PROMPT_TOOLTIPS["hf_token"]}),
            },
            "optional": {
                "duration_seconds": VIDEO_DURATION_INPUT,
                "task_prompt": TASK_PROMPT_INPUT,
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    def clear(self, quiet: bool = False):
        if not quiet:
            print(f"[QwenVL PromptEnhancer DEBUG] Starting VRAM cleanup...")
        
        # Force cleanup of LLM model
        if self.llm is not None:
            try:
                # Try to explicitly close the LLM if it has a close method
                if hasattr(self.llm, 'close'):
                    self.llm.close()
                elif hasattr(self.llm, '__del__'):
                    self.llm.__del__()
                # Force garbage collection of the model
                del self.llm
            except Exception as e:
                if not quiet:
                    print(f"[QwenVL PromptEnhancer DEBUG] Error closing LLM: {e}")
            finally:
                self.llm = None
        
        # Clear signature
        self.current_signature = None
        
        # Aggressive garbage collection
        gc.collect()
        
        # Force CUDA cache cleanup multiple times
        if torch.cuda.is_available():
            if not quiet:
                print(f"[QwenVL PromptEnhancer DEBUG] Clearing CUDA cache...")
            torch.cuda.empty_cache()
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            torch.cuda.synchronize()
            # Additional cleanup
            torch.cuda.empty_cache()
        
        if not quiet:
            print(f"[QwenVL PromptEnhancer DEBUG] VRAM cleanup completed")

    @staticmethod
    def _find_existing_local_file_in_dirs(search_dirs: list[Path], filename: str, aliases: list[str] | None = None) -> Path | None:
        for search_dir in search_dirs:
            for wanted in _filename_search_candidates(filename, aliases):
                try:
                    for candidate in search_dir.rglob(wanted):
                        if candidate.is_file():
                            return candidate
                except Exception:
                    continue
        return None

    def _resolve_model_path(self, model_name):
        models = self.gguf_models.get("models") or {}
        model_name = resolve_model_catalog_name(models, model_name)
        entry = models.get(model_name) or {}

        # Back-compat: allow workflows to pass a filename instead of a catalog key.
        if not entry:
            wanted = _model_name_to_filename_candidates(model_name)
            for candidate in models.values():
                filename = candidate.get("filename")
                if filename and Path(filename).name in wanted:
                    entry = candidate
                    break

        # Local models store absolute paths — use directly
        filename = entry.get("filename")
        if filename and Path(filename).is_absolute():
            return Path(filename)

        search_dirs = _gguf_search_dirs(self.gguf_models.get("base_dir") or "LLM/GGUF")
        base_dir = search_dirs[0]

        path = entry.get("path")
        if path:
            return Path(path).expanduser()

        if filename:
            author = _safe_dirname(str(entry.get("author") or entry.get("publisher") or ""))
            repo_dir = _safe_dirname(str(entry.get("repo_dirname") or model_name))
            if author and author != "unknown":
                target = base_dir / author / repo_dir / Path(filename).name
            else:
                target = base_dir / repo_dir / Path(filename).name
            if target.exists():
                return target
            existing = self._find_existing_local_file_in_dirs(
                search_dirs,
                filename,
                _as_filename_list(entry.get("local_filenames") or entry.get("local_model_files")),
            )
            if existing is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.hardlink_to(existing)
                    return target
                except Exception:
                    return existing
            return target

        return base_dir / model_name

    def _maybe_download_model(self, model_name, resolved, unique_id=None, hf_token: str | None = None):
        models = self.gguf_models.get("models") or {}
        model_name = resolve_model_catalog_name(models, model_name)
        entry = models.get(model_name) or {}
        if not entry:
            wanted = _model_name_to_filename_candidates(model_name)
            for candidate in models.values():
                filename = candidate.get("filename")
                if filename and Path(filename).name in wanted:
                    entry = candidate
                    break
        if resolved.exists():
            enforce_model_access(entry, model_name, local_exists=True, hf_token=hf_token)
            return
        enforce_model_access(entry, entry.get("repo_id") or model_name, local_exists=False, hf_token=hf_token)

        repo_ids = [rid for rid in (entry.get("alt_repo_ids") or []) + [entry.get("repo_id")] if rid]
        filename = entry.get("filename") or resolved.name
        if not repo_ids or not filename:
            raise FileNotFoundError(f"[QwenVL] GGUF missing and no repo_id/filename to download: {resolved}")
        target_dir = resolved.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        attempted = []
        for repo_id in repo_ids:
            attempted.append(repo_id)
            print(f"[QwenVL] Downloading GGUF {filename} from {repo_id}")
            try:
                download_hf_file_to_path(
                    [repo_id],
                    filename,
                    resolved,
                    node_id=unique_id,
                    progress_label=f"QwenVL PromptEnhancer GGUF Download: {Path(filename).name}",
                    hf_token=hf_token,
                )
            except Exception as exc:
                print(f"[QwenVL] Download failed from {repo_id}: {exc}")
            if resolved.exists():
                break
        hf_token = None
        if not resolved.exists():
            raise FileNotFoundError(f"[QwenVL] GGUF model not found after download: {resolved} (tried: {', '.join(attempted)})")

    def _load_model(self, model_name, device, enable_thinking=True, unique_id=None, hf_token: str | None = None, context_length_override: int | None = None, quiet: bool = False):
        model_name = resolve_model_catalog_name(self.gguf_models.get("models") or {}, model_name)
        Llama = self._load_backend()
        resolved = self._resolve_model_path(model_name)
        self._maybe_download_model(model_name, resolved, unique_id=unique_id, hf_token=hf_token)
        hf_token = None
        model_cfg = self.gguf_models["models"].get(model_name, {})
        raw_context_length = model_cfg.get("context_length", 32768)
        context_length = int(context_length_override or raw_context_length or 32768)
        try:
            raw_context_int = int(raw_context_length)
        except Exception:
            raw_context_int = context_length
        if context_length < raw_context_int and not quiet:
            print(
                f"[QwenVL PromptEnhancer GGUF] Using context length {context_length} "
                f"instead of catalog {raw_context_int} to reduce KV-cache VRAM."
            )
        signature = (resolved, context_length, device, bool(enable_thinking))
        if self.llm is not None and self.current_signature == signature:
            ensure_cuda_vram_headroom("QwenVL PromptEnhancer GGUF", min_free_gb=1.0, min_free_ratio=0.08)
            return

        release_other_gguf_loaders(self, resolved.name)
        
        # Force aggressive cleanup before loading new model (especially for same model conflicts)
        if not quiet:
            print(f"[QwenVL PromptEnhancer DEBUG] Forcing cleanup before model loading...")
        self.clear(quiet=quiet)
        
        # Additional wait for CUDA cleanup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            time.sleep(0.1)  # Brief pause for cleanup to complete
        resolved.parent.mkdir(parents=True, exist_ok=True)
        if not resolved.exists():
            raise FileNotFoundError(f"[QwenVL] GGUF model not found: {resolved}")
        if not quiet:
            print(f"[QwenVL] Loading GGUF model from {resolved}")
        if device == "auto":
            device_choice = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        else:
            device_choice = device
        auto_gpu_layers = -1 if device_choice == "cuda" else 0
        threads = None
        if device_choice == "cpu":
            threads = max(os.cpu_count() or 1, 1)
        kwargs = {
            "model_path": str(resolved),
            "n_ctx": context_length,
            "n_gpu_layers": auto_gpu_layers,
            "n_threads": None if threads == 0 else threads,
            "n_batch": 1024,
            "verbose": False,
            "chat_format": "qwen",
        }
        self.current_context_length = context_length

        # Detect architecture from GGUF metadata instead of relying on model name
        arch = read_gguf_architecture(resolved)
        self.gguf_arch = arch
        is_qwen = (arch and any(a in arch for a in ("qwen35", "qwen35moe", "qwen3", "qwen"))) or "qwen3.5-" in model_name.lower() or "qwen3-" in model_name.lower()
        normalized_arch = re.sub(r"[^a-z0-9]", "", str(arch or "").lower())
        model_name_lower = model_name.lower()
        is_qwen35 = normalized_arch in {"qwen35", "qwen35moe"} or "qwen3.5-" in model_name_lower
        self.is_qwen35 = bool(is_qwen35)
        self.supports_qwen_soft_think = (
            normalized_arch in {"qwen3", "qwen35", "qwen35moe", "qwen3vl"}
            or "qwen3-" in model_name_lower
            or "qwen3.5-" in model_name_lower
        )
        if is_qwen:
            thinking_state = bool(enable_thinking)
            kwargs["chat_template_kwargs"] = {
                "enable_thinking": thinking_state,
                "thinking_mode": "enabled" if thinking_state else "disabled",
            }
            state_label = "enabled" if thinking_state else "disabled"
            if not quiet:
                print(f"[QwenVL] Qwen architecture detected (arch={arch}): Thinking {state_label} via chat template.")
        else:
            thinking_state = bool(enable_thinking)
            if not thinking_state:
                # Prefill steering: seed the assistant response with a direct-answer phrase
                # to push models that ignore enable_thinking toward direct output.
                kwargs["chat_template_kwargs"] = kwargs.get("chat_template_kwargs", {})
                kwargs["chat_template_kwargs"]["prefill"] = (
                    "I'll answer directly without any analysis or thinking:\n\n"
                )
                print(f"[QwenVL] Non-Qwen architecture (arch={arch}): Thinking OFF — prefill steering applied.")
            else:
                print(f"[QwenVL] Non-Qwen architecture (arch={arch}): Thinking ON (advisory — backend may ignore).")

        self.llm = construct_llama_safely(Llama, kwargs, "QwenVL PromptEnhancer GGUF")
        self.current_signature = signature

    def _invoke_llama(
        self,
        system_prompt,
        user_prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        seed,
        stream_to_terminal=False,
        initial_stage_label="INITIAL GENERATION",
        enable_thinking=True,
        reasoning_budget=0,
        answer_reserve_tokens=0,
        auto_finalization_retry=False,
        preset_name="",
    ):
        """Returns (cleaned_prompt, raw_trace) tuple."""
        stream_display = TerminalStreamDisplay("QwenVL GGUF", suppress_planning=True, compact=True) if stream_to_terminal else None
        supports_soft_think = getattr(self, "supports_qwen_soft_think", False)
        is_video_preset = bool(resolve_video_duration(preset_name, 5.0))
        supports_reasoning_budget = supports_soft_think and _supports_reasoning_budget(self.llm)
        reasoning_budget = max(0, int(reasoning_budget or 0))
        if enable_thinking and supports_soft_think and reasoning_budget <= 0:
            enable_thinking = False
            print(
                "[QwenVL PromptEnhancer GGUF] The preflight left no safe reasoning budget; "
                "disabling thinking before generation."
            )
        elif (
            enable_thinking
            and supports_soft_think
            and not supports_reasoning_budget
            and reasoning_budget < QWEN_MIN_REASONING_BUDGET_TOKENS
        ):
            enable_thinking = False
            reasoning_budget = 0
            print(
                "[QwenVL PromptEnhancer GGUF] The backend cannot enforce a per-request reasoning cap, "
                f"and the preflight allowance is below {QWEN_MIN_REASONING_BUDGET_TOKENS} tokens; "
                "disabling thinking to preserve answer space."
            )
        if supports_soft_think:
            directive = "/think" if enable_thinking else "/no_think"
            if not stream_to_terminal:
                if enable_thinking:
                    if supports_reasoning_budget:
                        print(
                            f"[QwenVL] Qwen GGUF prompt enhancer: Thinking enabled with an enforced "
                            f"{reasoning_budget}-token cap and a {int(answer_reserve_tokens)}-token "
                            f"final-answer reserve via chat template and {directive}."
                        )
                    else:
                        print(
                            f"[QwenVL] Qwen GGUF prompt enhancer: Thinking enabled with a preflight "
                            f"allowance of {reasoning_budget} tokens and a {int(answer_reserve_tokens)}-token "
                            "answer reserve. This backend cannot hard-cap reasoning; the reserve is a heuristic."
                        )
                else:
                    print(f"[QwenVL] Qwen GGUF prompt enhancer: Thinking disabled via chat template and {directive}.")

        def _call(
            system: str,
            user: str,
            temp: float,
            seed_val: int,
            stage_label: str,
            *,
            attempt_enable_thinking: bool | None = None,
            assistant_prefill: str = "",
        ) -> str:
            current_enable_thinking = enable_thinking if attempt_enable_thinking is None else bool(attempt_enable_thinking)
            effective_user_prompt = apply_qwen_soft_thinking_directive(
                user,
                current_enable_thinking,
                supports_soft_switch=(supports_soft_think and not self.is_qwen35),
            )
            ensure_cuda_vram_headroom("QwenVL PromptEnhancer GGUF", min_free_gb=1.0, min_free_ratio=0.08)
            if self.llm is not None and hasattr(self.llm, "reset"):
                try:
                    self.llm.reset()
                except Exception as exc:
                    print(f"[QwenVL PromptEnhancer DEBUG] llama context reset skipped: {exc}")
            llm = self.llm
            if llm is None:
                raise RuntimeError("[QwenVL] GGUF model is not loaded")
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": effective_user_prompt},
            ]
            effective_assistant_prefill = assistant_prefill
            if supports_soft_think and self.is_qwen35 and not current_enable_thinking:
                effective_assistant_prefill = f"<think>\n\n</think>\n{effective_assistant_prefill}"
            if effective_assistant_prefill:
                messages.append({"role": "assistant", "content": effective_assistant_prefill})
            log_llm_input(
                "QwenVL PromptEnhancer GGUF",
                stage_label,
                preset_name,
                effective_user_prompt,
                system_text=system,
            )
            full_text = ""
            reasoning_text = ""
            content_text = ""
            stage_started_at = time.monotonic()
            last_status_at = stage_started_at
            if stream_to_terminal:
                if stream_display is None:
                    raise RuntimeError("[QwenVL] Stream display was not initialized")
                stream_display.start_stage(stage_label)
            abort_requested = threading.Event()
            abort_callback_refs = _install_llama_abort_callback(llm, abort_requested.is_set)
            result_queue: queue.Queue[tuple[str, dict | BaseException | None]] = queue.Queue()
            degeneration_guard = StreamDegenerationGuard()
            stopped_for_degenerate_stream = ""

            def _stream_worker():
                try:
                    completion_kwargs = {
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temp,
                        "top_p": top_p,
                        "top_k": 60,
                        "min_p": 0.01,
                        "repeat_penalty": repetition_penalty,
                        "repeat_last_n": 48,
                        "presence_penalty": max(0.0, min(1.5, float(repetition_penalty) - 1.0 + 1.2)),
                        "frequency_penalty": 0.2,
                        "seed": seed_val,
                        "stop": ["<|im_end|>", "<|im_start|>"],
                        "stream": True,
                        "assistant_prefill": bool(effective_assistant_prefill),
                    }
                    if supports_soft_think:
                        completion_kwargs["chat_template_kwargs"] = {
                            "enable_thinking": current_enable_thinking,
                            "thinking_mode": "enabled" if current_enable_thinking else "disabled",
                        }
                    if supports_soft_think and supports_reasoning_budget:
                        completion_kwargs.update(
                            {
                                "reasoning_budget": reasoning_budget if current_enable_thinking else 0,
                                "reasoning_start": "<think>",
                                "reasoning_end": "</think>",
                                "reasoning_start_in_prompt": False,
                            }
                        )
                    completion_kwargs = _filter_kwargs_for_callable(getattr(llm, "create_chat_completion"), completion_kwargs)
                    response = llm.create_chat_completion(**completion_kwargs)
                    for chunk in response:
                        if abort_requested.is_set():
                            return
                        result_queue.put(("chunk", chunk))
                    result_queue.put(("done", None))
                except BaseException as exc:
                    result_queue.put(("error", exc))

            worker = threading.Thread(target=_stream_worker, name=f"QwenGGUFPrompt-{stage_label}", daemon=True)
            worker.start()
            try:
                while True:
                    try:
                        kind, payload = result_queue.get(timeout=_STREAM_POLL_INTERVAL_SECONDS)
                    except queue.Empty:
                        try:
                            throw_exception_if_processing_interrupted()
                        except Exception:
                            abort_requested.set()
                            raise
                        if stream_display is None:
                            if full_text:
                                last_status_at = _maybe_emit_prompt_background_heartbeat(stage_label, stage_started_at, last_status_at, full_text)
                            else:
                                last_status_at = _maybe_emit_prompt_waiting_heartbeat(stage_label, stage_started_at, last_status_at)
                        continue

                    if kind == "chunk":
                        throw_exception_if_processing_interrupted()
                        chunk = payload if isinstance(payload, dict) else {}
                        token = extract_stream_token(chunk)
                        reasoning_token = token.get("reasoning", "")
                        content_token = token.get("content", "")
                        display_token = reasoning_token + content_token
                        if reasoning_token:
                            reasoning_text += reasoning_token
                            full_text += reasoning_token
                        if content_token:
                            content_text += content_token
                            full_text += content_token
                        if display_token and stream_display is not None:
                            try:
                                degeneration_guard.push(display_token)
                            except StreamDegenerationError as exc:
                                stopped_for_degenerate_stream = exc.reason
                                abort_requested.set()
                                break
                            stream_display.push_compact(display_token)
                        continue

                    if kind == "done":
                        break

                    if kind == "error":
                        if isinstance(payload, BaseException):
                            raise payload
                        raise RuntimeError(f"[QwenVL] llama_cpp streaming failed: {payload!r}")
            finally:
                abort_requested.set()
                worker.join(timeout=1.0)
                if abort_callback_refs is not None:
                    _, _, clear_abort_callback = abort_callback_refs
                    clear_abort_callback()
                if stream_display is not None:
                    stream_display.end_compact()
                    stream_display.end_stage()
            if not full_text.strip():
                raise RuntimeError("[QwenVL] llama_cpp streaming returned empty response")
            if stopped_for_degenerate_stream:
                print(f"[QwenVL GGUF] stopped repeated-token loop: {stopped_for_degenerate_stream}")
            if assistant_prefill and content_text.strip():
                content_text = _merge_assistant_prefill(content_text, assistant_prefill)
            separated_output = compose_streamed_model_output(reasoning_text, content_text)
            return strip_degenerate_repetition(separated_output).strip()

        raw = _call(system_prompt, user_prompt, float(temperature), int(seed), initial_stage_label)
        cleaned = clean_model_output(raw, OutputCleanConfig(mode="prompt"))
        raw_trace_parts = [f"[{initial_stage_label}]\n{raw}"]
        best_cleaned = cleaned.strip() if _preset_output_is_usable(cleaned.strip(), preset_name) else ""
        if best_cleaned:
            return best_cleaned, "\n\n".join(raw_trace_parts)
        reasoning_only = bool(
            not best_cleaned
            and re.match(r"^\s*<think\b", raw or "", flags=re.IGNORECASE)
        )
        should_retry = auto_finalization_retry or is_video_preset or reasoning_only
        if not should_retry:
            return "", "\n\n".join(raw_trace_parts)

        max_finalization_attempts = (
            _PROMPT_ENHANCER_MAX_FINALIZATION_ATTEMPTS
            if auto_finalization_retry or is_video_preset
            else 2
        )
        if reasoning_only and not (auto_finalization_retry or is_video_preset) and not stream_to_terminal:
            print(
                "[QwenVL PromptEnhancer GGUF] Reasoning-only response detected; "
                "retrying once with thinking disabled."
            )

        for attempt_number in range(2, max_finalization_attempts + 1):
            if stream_to_terminal:
                print(
                    "[QwenVL PromptEnhancer GGUF] "
                    f"Finalization attempt {attempt_number}/{max_finalization_attempts} "
                    "— prior output was empty or reasoning-only"
                )
            retry_system = (
                f"{system_prompt}\n\n"
                "The prior response did not contain final prompt text. "
                "Return the final output again using exactly the schema, field order, tags, and constraints above. "
                "Do not collapse structured output into one paragraph. Do not include analysis or <think>."
            )
            retry_user = (
                "Return the final prompt for this original user request. Preserve supported user facts and verbatim dialogue:\n\n"
                f"{user_prompt}\n"
            )
            stage_label = f"FINALIZATION ATTEMPT {attempt_number}/{max_finalization_attempts}"
            raw_retry = _call(
                retry_system,
                retry_user,
                0.4,
                int(seed) + 999 + attempt_number,
                stage_label,
                attempt_enable_thinking=False,
                assistant_prefill=_video_assistant_prefill(preset_name),
            )
            raw_trace_parts.append(f"[{stage_label}]\n{raw_retry}")
            cleaned_retry = clean_model_output(raw_retry, OutputCleanConfig(mode="prompt")).strip()
            retry_is_usable = _preset_output_is_usable(cleaned_retry, preset_name)
            if retry_is_usable and len(cleaned_retry) >= len(best_cleaned):
                best_cleaned = cleaned_retry
            if retry_is_usable:
                return cleaned_retry, "\n\n".join(raw_trace_parts)
        if stream_to_terminal:
            print(
                "[QwenVL PromptEnhancer GGUF] "
                f"Finalization limit reached ({max_finalization_attempts}/{max_finalization_attempts}) "
                "— returning the best cleaned prompt available"
            )
        return best_cleaned, "\n\n".join(raw_trace_parts)

    def process(
        self,
        model_name,
        prompt_text,
        preset_system_prompt,
        custom_system_prompt,
        max_tokens,
        temperature,
        top_p,
        repetition_penalty,
        english_output,
        device,
        keep_model_loaded,
        seed,
        keep_last_prompt,
        stream_tokens_to_terminal=False,
        unique_id=None,
        extra_pnginfo=None,
        enable_thinking=True,
        auto_finalization_retry=False,
        hf_token="",
        duration_seconds=5.0,
        task_prompt="",
    ):
        prompt_text = render_task_prompt(prompt_text, task_prompt)
        model_name = resolve_model_catalog_name(self.gguf_models.get("models") or {}, model_name)
        node_class = "ThinkingLLM_QwenVL_GGUF_PromptEnhancer"
        resolved_duration = resolve_video_duration(preset_system_prompt, duration_seconds)
        validate_minimax_source_duration(preset_system_prompt, duration_seconds, prompt_text)
        is_minimax_preset = bool(resolved_duration and resolved_duration.get("provider") == "minimax_h3")
        effective_english_output = bool(english_output and not is_minimax_preset)
        effective_duration_seconds = resolved_duration["effective_seconds"] if resolved_duration else None
        duration_signature = ({
            "effective_duration_seconds": effective_duration_seconds,
            "video_prompt_contract_version": resolved_duration.get("contract_version"),
        } if resolved_duration else {})
        input_signature = build_node_input_signature(
            model_name=model_name,
            prompt_text=prompt_text,
            preset_system_prompt=preset_system_prompt,
            custom_system_prompt=custom_system_prompt,
            english_output=effective_english_output,
            device=device,
            enable_thinking=bool(enable_thinking),
            auto_finalization_retry=bool(auto_finalization_retry),
            output_cleaner_version=OUTPUT_CLEANER_VERSION,
            reasoning_budget_policy_version=QWEN_THINKING_BUDGET_POLICY_VERSION,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            **duration_signature,
        )

        # Auto-retrieve saved prompt when seed is fixed (no keep_last_prompt needed)
        saved_prompt = get_node_saved_prompt_with_seed(node_class, unique_id, extra_pnginfo, seed=seed, max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty, input_signature=input_signature)
        if saved_prompt and not stream_tokens_to_terminal:
            print(f"[QwenVL PromptEnhancer GGUF] Preset {preset_system_prompt}: fixed seed {seed} matched; no LLM call was made.")
            return (saved_prompt, "")
        if saved_prompt and stream_tokens_to_terminal:
            pass
        if keep_last_prompt:
            print(f"[QwenVL PromptEnhancer GGUF] Preset {preset_system_prompt}: no saved prompt found; no LLM call was made.")
            return ("", "")

        # Always generate unless keep_last_prompt was requested
        if not stream_tokens_to_terminal:
            print(f"[QwenVL PromptEnhancer GGUF] Generating new prompt")

        # Generate cache key with all inputs including seed
        cache_prompt = "\n\n".join(
            part for part in (
                prompt_text.strip(),
                custom_system_prompt.strip(),
                f"english_output={effective_english_output}",
                f"output_cleaner_version={OUTPUT_CLEANER_VERSION}",
                f"reasoning_budget_policy_version={QWEN_THINKING_BUDGET_POLICY_VERSION}",
            ) if part
        )
        cache_key = get_cache_key(model_name, preset_system_prompt, cache_prompt, seed=seed, max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty, enable_thinking=enable_thinking, thinking_budget_policy_version=QWEN_THINKING_BUDGET_POLICY_VERSION, effective_duration_seconds=effective_duration_seconds, video_prompt_contract_version=resolved_duration.get("contract_version") if resolved_duration else None)

        # Check cache first (only for random mode)
        if cache_key in PROMPT_CACHE and not stream_tokens_to_terminal:
            cached_text = PROMPT_CACHE[cache_key].get("text", "")
            if cached_text:
                print(f"[QwenVL PromptEnhancer GGUF] Preset {preset_system_prompt}: cache hit for seed {seed}; no LLM call was made.")
                return (cached_text.strip(), "")
        if stream_tokens_to_terminal and cache_key in PROMPT_CACHE:
            cached_text = PROMPT_CACHE[cache_key].get("text", "")
            if cached_text:
                pass

        is_custom_only = preset_system_prompt == CUSTOM_ONLY_STYLE
        style_entry = {} if is_custom_only else self.styles.get(preset_system_prompt, {})
        style_system_prompt = (style_entry.get("system_prompt") or "").strip()
        custom_system_prompt = custom_system_prompt.strip()
        system_prompt = "\n\n".join(part for part in (custom_system_prompt, style_system_prompt) if part).strip()
        if not system_prompt:
            if is_custom_only:
                raise ValueError("custom_system_prompt is required when using Custom Only (no preset).")
            raise ValueError("system_prompt is empty; check AILab_System_Prompts.json or preset selection.")
        system_prompt = f"{system_prompt}\n\n{prompt_output_guard()}"
        system_prompt = apply_video_duration_context(system_prompt, preset_system_prompt, duration_seconds)
        merged_prompt = prompt_text.strip() or "Describe a scene vividly."
        model_cfg = self.gguf_models["models"].get(model_name, {})
        context_window = model_cfg.get("context_length", 32768)
        estimated_prompt_tokens = estimate_qwen_text_tokens(system_prompt, merged_prompt)
        effective_context_window = _resolve_prompt_enhancer_context_length(context_window, estimated_prompt_tokens, max_tokens)
        if resolved_duration:
            effective_context_window = max(
                effective_context_window,
                min(int(context_window or 8192), 8192),
            )
        available_output_tokens, answer_reserve_tokens, reasoning_budget = resolve_qwen_output_token_plan(
            max_tokens,
            prompt_tokens=estimated_prompt_tokens,
            context_window=effective_context_window,
            min_answer_reserve_tokens=QWEN_MIN_FINAL_ANSWER_TOKENS,
            max_reasoning_tokens=QWEN_MAX_REASONING_BUDGET_TOKENS,
        )
        effective_thinking = resolve_qwen_thinking_mode(
            enable_thinking,
            max_tokens,
            label="QwenVL PromptEnhancer GGUF",
            prompt_tokens=estimated_prompt_tokens,
            context_window=effective_context_window,
            min_reasoning_tokens=QWEN_MIN_REASONING_BUDGET_TOKENS,
            answer_reserve_tokens=answer_reserve_tokens,
            quiet=stream_tokens_to_terminal,
        )
        if not effective_thinking:
            reasoning_budget = 0
        if not stream_tokens_to_terminal:
            print(
                f"[QwenVL PromptEnhancer GGUF] Token preflight: "
                f"available_output={available_output_tokens}, "
                f"reasoning_cap={reasoning_budget}, "
                f"final_answer_reserve={answer_reserve_tokens}."
            )
        self._load_model(
            model_name,
            device,
            enable_thinking=effective_thinking,
            unique_id=unique_id,
            hf_token=hf_token,
            context_length_override=effective_context_window,
            quiet=stream_tokens_to_terminal,
        )
        hf_token = ""
        enhanced, raw_trace = self._invoke_llama(
            system_prompt=system_prompt,
            user_prompt=merged_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
            stream_to_terminal=stream_tokens_to_terminal,
            initial_stage_label="INITIAL GENERATION",
            enable_thinking=effective_thinking,
            reasoning_budget=reasoning_budget,
            answer_reserve_tokens=answer_reserve_tokens,
            auto_finalization_retry=auto_finalization_retry,
            preset_name=preset_system_prompt,
        )
        full_raw_trace = raw_trace
        if effective_english_output:
            translation_system_prompt = (
                PROMPT_CONFIG.get("translation_prompt")
                or "Return a single English paragraph (150-300 words). No prefixes, bullets, JSON, or </think>. "
                "Cover subject, environment, lighting, camera settings, composition, color/texture, and style. Output only the prompt."
            )
            translation_prompt_tokens = estimate_qwen_text_tokens(translation_system_prompt, enhanced)
            translation_available, translation_answer_reserve, translation_reasoning_budget = (
                resolve_qwen_output_token_plan(
                    max_tokens,
                    prompt_tokens=translation_prompt_tokens,
                    context_window=effective_context_window,
                    min_answer_reserve_tokens=QWEN_MIN_FINAL_ANSWER_TOKENS,
                    max_reasoning_tokens=QWEN_MAX_REASONING_BUDGET_TOKENS,
                )
            )
            translation_effective_thinking = resolve_qwen_thinking_mode(
                effective_thinking,
                max_tokens,
                label="QwenVL PromptEnhancer GGUF translation",
                prompt_tokens=translation_prompt_tokens,
                context_window=effective_context_window,
                min_reasoning_tokens=QWEN_MIN_REASONING_BUDGET_TOKENS,
                answer_reserve_tokens=translation_answer_reserve,
                quiet=stream_tokens_to_terminal,
            )
            if not translation_effective_thinking:
                translation_reasoning_budget = 0
            if not stream_tokens_to_terminal:
                print(
                    f"[QwenVL PromptEnhancer GGUF] Translation token preflight: "
                    f"available_output={translation_available}, "
                    f"reasoning_cap={translation_reasoning_budget}, "
                    f"final_answer_reserve={translation_answer_reserve}."
                )
            translated, trans_trace = self._invoke_llama(
                system_prompt=translation_system_prompt,
                user_prompt=enhanced,
                max_tokens=max_tokens,
                temperature=0.3,
                top_p=0.95,
                repetition_penalty=1.05,
                seed=seed + 1,
                stream_to_terminal=stream_tokens_to_terminal,
                initial_stage_label="TRANSLATION STAGE",
                enable_thinking=translation_effective_thinking,
                reasoning_budget=translation_reasoning_budget,
                answer_reserve_tokens=translation_answer_reserve,
                auto_finalization_retry=auto_finalization_retry,
                preset_name=preset_system_prompt,
            )
            full_raw_trace = f"{raw_trace}\n\n{trans_trace}"
            final = clean_model_output(translated, OutputCleanConfig(mode="prompt"))
        else:
            final = clean_model_output(enhanced, OutputCleanConfig(mode="prompt"))
        final = ensure_video_prompt_duration(
            final,
            preset_system_prompt,
            duration_seconds,
            source_prompt_text=prompt_text,
        )

        if not final.strip():
            raise RuntimeError(
                "QwenVL GGUF PromptEnhancer produced no usable final prompt after finalization; "
                "the empty result was not cached. Check the model output and token budget."
            )

        # Cache the generated text
        PROMPT_CACHE[cache_key] = {
            "text": final,
            "timestamp": None,
            "model": model_name,
            "preset": preset_system_prompt,
            "seed": seed,
            "image_hash": None,
            "video_hash": None,
            **duration_signature,
        }
        save_prompt_cache()

        if not stream_tokens_to_terminal:
            print(f"[QwenVL PromptEnhancer GGUF] Cached new prompt for seed {seed}: {cache_key[:8]}...")

        try:
            # Persist per-node for future keep_last_prompt=True
            set_node_saved_prompt(node_class, unique_id, extra_pnginfo, final, raw_trace=full_raw_trace, seed=seed, max_tokens=max_tokens, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty, input_signature=input_signature)
            if not stream_tokens_to_terminal:
                print(f"[QwenVL PromptEnhancer GGUF] Saved per-node prompt: {final[:50]}...")

            return (final, full_raw_trace)
        finally:
            if not keep_model_loaded:
                self.clear(quiet=stream_tokens_to_terminal)
                if not stream_tokens_to_terminal:
                    print(f"[QwenVL PromptEnhancer GGUF] keep_model_loaded=False — cleaning up model...")

    @staticmethod
    def _is_english(text):
        letters = len(re.findall(r"[A-Za-z]", text))
        tokens = len(re.findall(r"\S", text))
        return tokens > 0 and letters / tokens > 0.7

    @staticmethod
    def _strip_think(text):
        return clean_model_output(text, OutputCleanConfig(mode="prompt"))


NODE_CLASS_MAPPINGS = {
    "ThinkingLLM_QwenVL_GGUF_PromptEnhancer": ThinkingLLM_QwenVL_GGUF_PromptEnhancer,
    "AILab_QwenVL_GGUF_PromptEnhancer": ThinkingLLM_QwenVL_GGUF_PromptEnhancer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ThinkingLLM_QwenVL_GGUF_PromptEnhancer": "ThinkingLLM Prompt Enhancer (GGUF)",
    "AILab_QwenVL_GGUF_PromptEnhancer": "ThinkingLLM Prompt Enhancer (GGUF)",
}
