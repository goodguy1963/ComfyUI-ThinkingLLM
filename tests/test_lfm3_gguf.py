"""Focused tests for LFM3 multimodal handler selection without model downloads."""

import ast
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class Lfm3HandlerTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "AILab_QwenVL_GGUF.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_select_mmproj_handler_class")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        self.select = namespace[function.name]
        self.generic = type("GenericMTMDChatHandler", (), {})
        self.qwen = type("Qwen3VLChatHandler", (), {})
        handlers = types.SimpleNamespace(GenericMTMDChatHandler=self.generic, Qwen3VLChatHandler=self.qwen)
        package = types.ModuleType("llama_cpp")
        package.llama_chat_format = handlers
        self.package = package

    def test_lfm3_uses_generic_template_handler(self):
        with patch.dict(sys.modules, {"llama_cpp": self.package}):
            self.assertIs(self.select("LiquidAI/LFM3-VL-2B-GGUF", None), self.generic)
            self.assertIs(self.select("local", "lfm3"), self.generic)

    def test_missing_generic_never_falls_back_to_qwen(self):
        del self.package.llama_chat_format.GenericMTMDChatHandler
        with patch.dict(sys.modules, {"llama_cpp": self.package}):
            with self.assertRaisesRegex(RuntimeError, "GenericMTMDChatHandler"):
                self.select("LFM3-VL-2B", None)

    def test_qwen_selection_unchanged(self):
        with patch.dict(sys.modules, {"llama_cpp": self.package}):
            self.assertIs(self.select("Qwen3-VL", None), self.qwen)


class ProjectorLookupTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "AILab_QwenVL_GGUF.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {"_as_filename_list", "_filename_search_candidates", "_find_existing_local_file",
                 "_find_existing_local_file_in_dirs", "_find_existing_mmproj"}
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {"Path": Path, "re": re}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
        self.lookup = namespace["_find_existing_mmproj"]

    def test_generic_projector_cannot_be_reused_from_another_repo(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            other = root / "unsloth" / "Qwen-2B" / "mmproj-BF16.gguf"
            other.parent.mkdir(parents=True)
            other.touch()
            target = root / "unsloth" / "Qwen-4B"
            args = ([root], target, "unsloth", "Qwen-4B", "mmproj-BF16.gguf")
            self.assertIsNone(self.lookup(*args))
            target.mkdir()
            correct = target / "mmproj-BF16.gguf"
            correct.touch()
            self.assertEqual(self.lookup(*args), correct)

    def test_generic_alias_cannot_select_unrelated_projector(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "mmproj-F16.gguf").touch()
            model = root / "gemma-4-E4B-it-Q8_0.gguf"
            model.touch()
            self.assertIsNone(self.lookup(
                [root], root / "author" / "repo", "author", "repo", "mmproj-model.gguf", ["mmproj-F16.gguf"],
                existing_model=model,
            ))


if __name__ == "__main__":
    unittest.main()
