import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from thinkingllm_modules.AILab_OutputCleaner import OutputCleanConfig, clean_model_output, remove_implicit_thinking


ROOT = Path(__file__).resolve().parents[1]


class HFThinkingControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enhancer_source = (ROOT / "AILab_QwenVL_PromptEnhancer.py").read_text(encoding="utf-8")
        cls.enhancer_tree = ast.parse(cls.enhancer_source)
        cls.runtime_source = (ROOT / "thinkingllm_core" / "hf_runtime.py").read_text(encoding="utf-8")
        cls.runtime_tree = ast.parse(cls.runtime_source)

    def test_hf_text_enhancer_passes_thinking_as_template_variable(self):
        calls = [node for node in ast.walk(self.enhancer_tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "apply_chat_template"]
        self.assertTrue(calls, "HF text enhancer must call apply_chat_template")
        self.assertIn('local_template_kwargs["enable_thinking"] = thinking_enabled', self.enhancer_source)
        self.assertNotIn('"chat_template_kwargs"', self.enhancer_source)

    def test_hf_text_enhancer_never_falls_back_to_raw_reasoning(self):
        self.assertNotIn("clean_model_output(raw_text, OutputCleanConfig(mode=\"prompt\")) or raw_text", self.enhancer_source)
        self.assertIn("Streaming produced no usable prompt after removing reasoning", self.enhancer_source)
        self.assertIn("Generation produced no usable prompt after removing reasoning", self.enhancer_source)
        self.assertIn("no usable prompt after removing reasoning", self.enhancer_source)

    def test_hf_multimodal_runtime_passes_thinking_as_template_variable(self):
        calls = [node for node in ast.walk(self.runtime_tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "apply_chat_template"]
        self.assertTrue(calls, "HF runtime must call apply_chat_template")
        self.assertIn('chat_kwargs["enable_thinking"] = thinking_enabled', self.runtime_source)

    def test_implicit_thinking_is_removed_only_when_prompt_opens_it(self):
        raw = 'Planning the answer.\n</think>\n{"answer": 42}'
        self.assertEqual(remove_implicit_thinking(raw, prompt_opens_thinking=True), '{"answer": 42}')
        self.assertEqual(remove_implicit_thinking(raw, prompt_opens_thinking=False), raw)
        self.assertEqual(remove_implicit_thinking('unfinished reasoning', prompt_opens_thinking=True), '')
        self.assertEqual(remove_implicit_thinking('<think>reason</think>answer', prompt_opens_thinking=True), '<think>reason</think>answer')
        literal = '```json\n{"text":"</think>"}\n```'
        self.assertEqual(remove_implicit_thinking(literal, prompt_opens_thinking=False), literal)

    def test_hf_runtime_uses_template_suffix_and_preserves_raw_trace(self):
        self.assertIn('chat.rstrip().endswith("<think>")', self.runtime_source)
        self.assertIn('raw_trace=raw_text', self.runtime_source)
        self.assertIn('remove_implicit_thinking(raw_text, prompt_opens_thinking=prompt_opens_thinking)', self.runtime_source)

    def test_text_enhancer_handles_implicit_thinking_in_both_paths(self):
        self.assertIn('formatted_prompt.rstrip().endswith("<think>")', self.enhancer_source)
        self.assertEqual(self.enhancer_source.count("result = clean_generated_prompt(raw_text)"), 2)
        self.assertNotIn("Will disable thinking in chat template", self.enhancer_source)
        self.assertNotIn("Will disable thinking in chat template", self.runtime_source)

    def test_native_generate_returns_text_and_raw_without_streaming(self):
        # Exercise the native branch without importing ComfyUI or loading a model.
        generate = next(node for node in ast.walk(self.runtime_tree)
                        if isinstance(node, ast.FunctionDef) and node.name == "generate")
        generate.decorator_list = []
        module = ast.fix_missing_locations(ast.Module(body=[generate], type_ignores=[]))
        raw = '<think>reason</think>answer'
        model = SimpleNamespace(tokenize=lambda *args, **kwargs: [1],
                                generate=lambda *args, **kwargs: [2], decode=lambda tokens: raw)
        scope = {"HF_ALL_MODELS": {"native": {"native_family": "qwen"}},
                 "resolve_qwen_thinking_mode": lambda enabled, *args, **kwargs: enabled,
                 "throw_exception_if_processing_interrupted": lambda: None,
                 "log_llm_input": lambda *args, **kwargs: None}
        exec(compile(module, "hf_runtime.py", "exec"), scope)
        result = scope["generate"](SimpleNamespace(model=model), "prompt", None, None, 1, 64,
                                   0.7, 0.9, 1, 1.0, model_name="native")
        self.assertEqual(result, (raw, raw))

    def test_hf_cache_and_saved_prompt_include_cleaner_version(self):
        self.assertEqual(self.runtime_source.count('output_cleaner_version=OUTPUT_CLEANER_VERSION'), 2)
        self.assertIn('strip_think=True,', self.runtime_source)

    def test_hf_runtime_cleans_and_rejects_reasoning_only_before_cache(self):
        self.assertIn('mode="text",', self.runtime_source)
        self.assertIn('strip_code_fences=False,', self.runtime_source)
        self.assertIn('strip_role_prefixes=False,', self.runtime_source)
        self.assertIn('strip_json_wrappers=False,', self.runtime_source)
        self.assertIn('strip_leading_preamble=False,', self.runtime_source)
        self.assertIn('strip_planning=False,', self.runtime_source)
        self.assertIn("Generation returned no usable prompt after removing reasoning", self.runtime_source)
        text_config = OutputCleanConfig(
            mode="text",
            strip_think=True,
            strip_code_fences=False,
            strip_role_prefixes=False,
            strip_json_wrappers=False,
            strip_leading_preamble=False,
            strip_planning=False,
        )
        structured = '```json\n{"status":"ready","answer":42}\n```'
        with_reasoning = f"<think>private reasoning</think>\n{structured}"
        self.assertEqual(clean_model_output(with_reasoning, text_config), structured)
        self.assertEqual(clean_model_output("<think>reasoning only</think>", text_config), "")
        run_method = next(
            node for node in ast.walk(self.runtime_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run"
        )
        cleaner_line = next(
            node.lineno for node in ast.walk(run_method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "clean_model_output"
        )
        cache_line = next(
            node.lineno for node in ast.walk(run_method)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "PROMPT_CACHE"
        )
        self.assertLess(cleaner_line, cache_line, "empty cleaned output must be rejected before caching")


if __name__ == "__main__":
    unittest.main()
