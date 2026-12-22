"""Regression checks for community vision catalog and split GGUF selection."""
import ast
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class CommunityVisionTests(unittest.TestCase):
    def test_configured_llm_folder_and_explicit_catalog_locations(self):
        from thinkingllm_core.model_access import configured_llm_roots, gguf_model_dirs

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            primary = root / "shared"
            local = root / "models" / "LLM"
            folders = types.SimpleNamespace(
                models_dir=str(local.parent),
                get_folder_paths=lambda key: [str(primary), str(local), str(primary)] if key == "LLM" else [],
            )
            self.assertEqual(configured_llm_roots(folders), [primary, local])
            self.assertEqual(gguf_model_dirs(folders, "LLM/GGUF")[0], primary / "GGUF")
            self.assertEqual(gguf_model_dirs(folders, "llm/GGUF")[0], primary / "GGUF")
            self.assertEqual(gguf_model_dirs(folders, "custom")[0], local.parent / "custom")
            self.assertEqual(gguf_model_dirs(folders, str(root / "override"))[0], root / "override")
            folders.get_folder_paths = lambda key: []
            self.assertEqual(gguf_model_dirs(folders)[0], local / "GGUF")

    def setUp(self):
        source = ROOT / "AILab_QwenVL_GGUF.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {"_is_gguf_start_shard", "_gguf_shard_names", "_prepare_split_model", "_select_mmproj_handler_class"}
        nodes = [node for node in tree.body if
                 isinstance(node, ast.FunctionDef) and node.name in names or
                 isinstance(node, ast.Assign) and any(
                     isinstance(target, ast.Name) and target.id == "_GGUF_SHARD_PATTERN"
                     for target in node.targets)]
        self.namespace = {"re": re, "Path": Path}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), self.namespace)

    def test_split_names_and_discovery(self):
        first = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
        names = self.namespace["_gguf_shard_names"](first)
        self.assertEqual(len(names), 3)
        self.assertTrue(self.namespace["_is_gguf_start_shard"](names[0]))
        for name in names[1:]:
            self.assertFalse(self.namespace["_is_gguf_start_shard"](name))
            with self.assertRaises(ValueError):
                self.namespace["_gguf_shard_names"](name)
        self.assertEqual(self.namespace["_gguf_shard_names"]("single.gguf"), ["single.gguf"])

    def test_complete_external_split_is_used_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = self.namespace["_gguf_shard_names"]("Qwen4-Q4-00001-of-00003.gguf")
            for name in names:
                (root / name).touch()
            target = root / "managed" / names[0]
            result = self.namespace["_prepare_split_model"](root / names[0], target, [])
            self.assertEqual(result, root / names[0])
            self.assertFalse(target.parent.exists())

    def test_catalog_split_sizes_and_projectors(self):
        catalog = json.loads((ROOT / "gguf_models.json").read_text(encoding="utf-8"))["qwenVL_model"]
        model = catalog["Qwen4-35B-A3B-GGUF"]
        sizes = model["defaults"]["download_sizes"]
        self.assertGreater(sizes[model["mmproj_file"]], 0)
        for first in model["model_files"]:
            for name in self.namespace["_gguf_shard_names"](first):
                self.assertGreater(sizes[name], 0)
        self.assertEqual(catalog["MiniCPM-V-4.7-1B-GGUF"]["mmproj_file"], "mmproj-model-f16.gguf")
        self.assertEqual(catalog["Qwen3-VL-2B-Instruct-GGUF"]["mmproj_file"], "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf")

    def test_special_models_use_embedded_template(self):
        generic = type("GenericMTMDChatHandler", (), {})
        package = types.ModuleType("llama_cpp")
        package.llama_chat_format = types.SimpleNamespace(GenericMTMDChatHandler=generic)
        with patch.dict(sys.modules, {"llama_cpp": package}):
            select = self.namespace["_select_mmproj_handler_class"]
            self.assertIs(select("MiniCPM-V-4_7-1B-Q4_K_M.gguf", "qwen35"), generic)
            self.assertIs(select("Qwen4-35B-A3B", "qwen4exp"), generic)
            del package.llama_chat_format.GenericMTMDChatHandler
            with self.assertRaisesRegex(RuntimeError, "GenericMTMDChatHandler"):
                select("Qwen4-35B-A3B", "qwen4exp")

    def test_generic_minicpm_projector_is_not_reused_from_other_repo(self):
        source = ROOT / "AILab_QwenVL_GGUF.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        names = {"_as_filename_list", "_filename_search_candidates", "_find_existing_local_file",
                 "_find_existing_local_file_in_dirs", "_find_existing_mmproj"}
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        ns = {"Path": Path, "re": re}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrong = root / "other" / "mmproj-model-f16.gguf"
            wrong.parent.mkdir()
            wrong.touch()
            target = root / "openbmb" / "MiniCPM-V-4.7-1B-gguf"
            self.assertIsNone(ns["_find_existing_mmproj"](
                [root], target, "openbmb", target.name, wrong.name))

    def test_qwen4_load_downloads_missing_parts_only(self):
        import test_new_features as helpers
        stubs = helpers.build_loader_test_stubs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            managed = root / "managed"
            shared = root / "shared"
            shared.mkdir()
            stubs["folder_paths"] = helpers.build_stub_module(
                "folder_paths", models_dir=str(managed), folder_names_and_paths={},
                get_folder_paths=lambda name: [str(shared)] if name == "LLM" else [])
            with patch.dict(sys.modules, stubs):
                module = helpers.load_module_from_file("AILab_QwenVL_GGUF.py", "community_vision_load_test")
                first = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
                shards = self.namespace["_gguf_shard_names"](first)
                (shared / shards[0]).touch()
                (shared / shards[1]).touch()
                downloads = []

                def download(repos, filename, target_path, **kwargs):
                    downloads.append(filename)
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.touch()

                llama = type("DummyLlama", (), {"__init__": lambda self, **kwargs: None})
                handler = type("GenericMTMDChatHandler", (), {"__init__": lambda self, **kwargs: None})
                name = next(n for n in module.GGUF_VL_CATALOG["models"] if n.startswith(first))
                loader = module.QwenVLGGUFBase()
                space = Mock()
                with patch.object(loader, "_load_backend", return_value=llama), \
                     patch.object(module, "_gguf_search_dirs", return_value=[managed, shared]), \
                     patch.object(module, "_download_single_file", side_effect=download), \
                     patch.object(module, "_select_mmproj_handler_class", return_value=handler), \
                     patch.object(module, "read_gguf_architecture", return_value="qwen4exp"), \
                     patch("thinkingllm_core.model_access.ensure_download_space", space):
                    loader._load_model(name, "cpu", 128, 16, None, 0, 64, 0, 1024,
                                       None, None, False, False, None)
                self.assertEqual(downloads, [shards[2], "mmproj-Qwen4-35B-A3B-Q8_0.gguf"])
                self.assertFalse((shared / shards[2]).exists())
                self.assertEqual(space.call_args.args[1], 4897230240 + 614194208)
