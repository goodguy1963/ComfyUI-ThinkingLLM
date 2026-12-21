import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CompactCatalogTests(unittest.TestCase):
    def test_qwen_hf_entries(self):
        catalog = json.loads((ROOT / "hf_models.json").read_text(encoding="utf-8"))
        for section in ("hf_vl_models", "hf_text_models"):
            for size in ("2B", "0.8B"):
                with self.subTest(section=section, size=size):
                    entries = [entry for entry in catalog[section].values()
                               if entry["repo_id"] == f"Qwen/Qwen3.5-{size}"]
                    self.assertEqual(len(entries), 1)
                    self.assertFalse(entries[0]["default"])
                    self.assertFalse(entries[0]["quantized"])
                    self.assertEqual(entries[0]["commercial_status"], "unclear")

    def test_gguf_entries_and_local_paths(self):
        catalog = json.loads((ROOT / "gguf_models.json").read_text(encoding="utf-8"))
        for section in ("Qwen_model", "qwenVL_model"):
            for size in ("2B", "0.8B"):
                with self.subTest(section=section, size=size):
                    repo = f"Qwen3.5-{size}-GGUF"
                    entries = [entry for entry in catalog[section].values()
                               if entry["repo_id"] == f"unsloth/{repo}"]
                    self.assertEqual(len(entries), 1)
                    entry = entries[0]
                    self.assertEqual(entry["repo_name"], repo)
                    self.assertEqual(entry["commercial_status"], "unclear")
                    self.assertEqual(entry["model_files"], [
                        f"Qwen3.5-{size}-{quant}.gguf"
                        for quant in ("Q4_K_M", "Q6_K", "Q8_0", "BF16")
                    ])
                    if section == "qwenVL_model":
                        self.assertEqual(entry["mmproj_file"], "mmproj-BF16.gguf")
        liquid = [entry for entry in catalog["qwenVL_model"].values()
                  if entry["repo_id"] == "LiquidAI/LFM3-VL-2B-GGUF"]
        self.assertEqual(len(liquid), 1)
        self.assertEqual(liquid[0]["model_files"], [
            "LFM3-VL-2B-Q4_K_M.gguf", "LFM3-VL-2B-Q8_0.gguf"
        ])
        self.assertEqual(liquid[0]["mmproj_file"], "mmproj-LFM3-VL-2B-Q8_0.gguf")
        self.assertFalse(any(entry["repo_id"] == "LiquidAI/LFM3-VL-2B-GGUF"
                             for entry in catalog["Qwen_model"].values()))
