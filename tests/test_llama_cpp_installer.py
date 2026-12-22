import ctypes
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

import thinkingllm_modules.AILab_LlamaCppInstaller as installer


class LlamaCppInstallerTests(unittest.TestCase):
    def test_backend_probe_preserves_live_batch_classes(self):
        package = SimpleNamespace(Llama=type("Llama", (), {}))
        batch_module = SimpleNamespace(LlamaBatchExt=type("LlamaBatchExt", (), {}))
        modules = {"llama_cpp": package, "llama_cpp._internals": batch_module,
                   "llama_cpp.llama_chat_format": SimpleNamespace()}
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(installer, "_LAST_BACKEND_INFO", {}),
            mock.patch.object(installer, "_collect_llama_cpp_backend_info", return_value={}),
            mock.patch.object(installer, "_print_backend_info"),
        ):
            for _ in range(2):
                self.assertIs(installer._import_llama_cpp_backend(False), package.Llama)
                self.assertIs(sys.modules["llama_cpp._internals"], batch_module)

    def test_missing_typed_adapter_stops_before_model_download(self):
        with (
            mock.patch.object(installer, "ensure_llama_cpp_backend"),
            mock.patch.object(installer, "get_llama_cpp_decision_capabilities", return_value={"vision": True}),
            mock.patch.object(installer.importlib, "import_module", return_value=SimpleNamespace(
                DECISION_ADAPTERS={}, Llama=SimpleNamespace(create_decision=mock.Mock()),
            )),
        ):
            with self.assertRaisesRegex(RuntimeError, "lfm3-d1"):
                installer.ensure_llama_cpp_decision_backend("d1_2b", require_vision=True)

    def test_gpu_probe_registers_dynamic_backends_before_checking_offload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir) / "llama_cpp"
            backend_dir = package_dir / "lib"
            backend_dir.mkdir(parents=True)
            package_file = package_dir / "__init__.py"
            package_file.touch()

            supports_gpu = mock.Mock(return_value=True)
            low_level = SimpleNamespace(_lib=None, llama_supports_gpu_offload=supports_gpu)
            load_backends = mock.Mock()
            ggml = SimpleNamespace(ggml_backend_load_all_from_path=load_backends)
            modules = {
                "llama_cpp.llama_cpp": low_level,
                "llama_cpp": SimpleNamespace(__file__=str(package_file)),
                "llama_cpp._ggml": ggml,
            }

            with mock.patch.object(installer.importlib, "import_module", side_effect=modules.__getitem__):
                self.assertTrue(installer._probe_gpu_offload_support())

            load_backends.assert_called_once()
            self.assertIsInstance(load_backends.call_args.args[0], ctypes.c_char_p)
            self.assertEqual(load_backends.call_args.args[0].value, os.fsencode(backend_dir))
            supports_gpu.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
