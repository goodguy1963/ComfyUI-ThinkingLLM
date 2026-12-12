"""
{
    "name": "ComfyUI-ThinkingLLM",
    "description": "A multimodal ComfyUI AI node pack with Qwen, Gemma 4, GGUF, Whisper, image/text decision routing, typed decision fields, and live thinking output.",
    "author": "goodguy1963",
    "version": "3.1.5",
    "url": "https://github.com/goodguy1963/ComfyUI-ThinkingLLM",
    "category": "image"
}
"""

import importlib
import os
import sys

current_dir = os.path.dirname(__file__)
# Bootstrap only our two packages. Leaving the pack on sys.path would let
# later imports in other packs resolve to our files.
sys.path.insert(0, current_dir)
try:
    for package_name in ("thinkingllm_core", "thinkingllm_modules"):
        package = importlib.import_module(package_name)
        origin = getattr(package, "__file__", None)
        expected = os.path.join(current_dir, package_name, "__init__.py")
        if not origin or os.path.realpath(origin) != os.path.realpath(expected):
            raise ImportError(f"[ThinkingLLM] {package_name} already loaded from {origin}, expected {expected}")
finally:
    sys.path.remove(current_dir)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
COMMERCIAL_RELEASE = os.environ.get("THINKINGLLM_COMMERCIAL_RELEASE") == "1"
WEB_DIRECTORY = "./web_commercial" if COMMERCIAL_RELEASE else "./web"
COMMERCIAL_MODULES = {
    "AILab_OutputCleaner",
    "AILab_QwenVL",
    "AILab_QwenVL_PromptEnhancer",
    "AILab_StreamDisplay",
}
COMMERCIAL_NODE_MODULES = {
    "decision_router",
    "story_split_node",
    "system_prompt_preset",
    "vram_cleanup",
}

LEGACY_NODE_REPLACEMENTS = {
    "AILab_QwenVL": "ThinkingLLM_QwenVL",
    "AILab_QwenVL_Advanced": "ThinkingLLM_QwenVL_Advanced",
    "AILab_QwenVL_GGUF": "ThinkingLLM_QwenVL_GGUF",
    "AILab_QwenVL_GGUF_Advanced": "ThinkingLLM_QwenVL_GGUF_Advanced",
    "AILab_QwenVL_PromptEnhancer": "ThinkingLLM_QwenVL_PromptEnhancer",
    "AILab_QwenVL_GGUF_PromptEnhancer": "ThinkingLLM_QwenVL_GGUF_PromptEnhancer",
}
if COMMERCIAL_RELEASE:
    LEGACY_NODE_REPLACEMENTS = {
        old: new for old, new in LEGACY_NODE_REPLACEMENTS.items() if "GGUF" not in old
    }


# Only shipped node entry points may run. Helpers are imported on demand.
ROOT_MODULES = COMMERCIAL_MODULES | {
    "AILab_QwenVL_GGUF",
    "AILab_QwenVL_GGUF_PromptEnhancer",
    "AILab_WhisperASR",
}
NODE_MODULES = COMMERCIAL_NODE_MODULES | {"openai_compatible_api"}


def load_modules_from_directory(directory, namespace, allowed):
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".py") or filename == "__init__.py":
            continue
        name = filename[:-3]
        if name not in allowed:
            if name not in ROOT_MODULES | NODE_MODULES | {"AILab_LlamaCppInstaller", "sageattention_patch"}:
                print(f"[ThinkingLLM] Skipping unrecognized file: {os.path.join(directory, filename)}")
            continue
        try:
            module = importlib.import_module(f"{namespace}.{name}")
            NODE_CLASS_MAPPINGS.update(getattr(module, "NODE_CLASS_MAPPINGS", {}))
            NODE_DISPLAY_NAME_MAPPINGS.update(getattr(module, "NODE_DISPLAY_NAME_MAPPINGS", {}))
        except Exception as exc:
            print(f"Error loading module {namespace}.{name}: {exc}")


load_modules_from_directory(
    current_dir, "thinkingllm_modules", COMMERCIAL_MODULES if COMMERCIAL_RELEASE else ROOT_MODULES
)
nodes_dir = os.path.join(current_dir, "nodes")
if os.path.isdir(nodes_dir):
    load_modules_from_directory(
        nodes_dir, "thinkingllm_modules.nodes", COMMERCIAL_NODE_MODULES if COMMERCIAL_RELEASE else NODE_MODULES
    )

for legacy_node_name in LEGACY_NODE_REPLACEMENTS:
    NODE_CLASS_MAPPINGS.pop(legacy_node_name, None)
    NODE_DISPLAY_NAME_MAPPINGS.pop(legacy_node_name, None)


def _register_legacy_node_replacements():
    try:
        from comfy_api.latest._io import NodeReplace
        from server import PromptServer
    except Exception:
        return

    manager = getattr(getattr(PromptServer, "instance", None), "node_replace_manager", None)
    if manager is None:
        return

    for old_node_id, new_node_id in LEGACY_NODE_REPLACEMENTS.items():
        manager.register(NodeReplace(new_node_id=new_node_id, old_node_id=old_node_id))


_register_legacy_node_replacements()

NODE_CLASS_MAPPINGS = dict(sorted(NODE_CLASS_MAPPINGS.items(), key=lambda x: NODE_DISPLAY_NAME_MAPPINGS.get(x[0], x[0])))
NODE_DISPLAY_NAME_MAPPINGS = dict(sorted(NODE_DISPLAY_NAME_MAPPINGS.items(), key=lambda x: x[1]))

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "LEGACY_NODE_REPLACEMENTS",
]
