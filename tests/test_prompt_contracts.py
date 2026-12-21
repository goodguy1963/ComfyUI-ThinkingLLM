import unittest
from types import SimpleNamespace

from thinkingllm_core.prompt_contracts import (
    QWEN_MAX_REASONING_BUDGET_TOKENS,
    prepare_vision_prompt,
    render_task_prompt,
    resolve_aspect_ratio,
    resolve_qwen_output_token_plan,
    resolve_qwen_thinking_mode,
)
from thinkingllm_core.prompt_state import build_node_input_signature, get_cache_key


class VisionPromptTests(unittest.TestCase):
    def test_exact_ratio_and_connected_pair_override(self):
        image = SimpleNamespace(shape=(1, 3072, 5440, 3))
        self.assertEqual(resolve_aspect_ratio(image, True), "85:48")
        self.assertEqual(resolve_aspect_ratio(SimpleNamespace(shape=(960, 540, 4)), True), "9:16")
        self.assertEqual(resolve_aspect_ratio(image, False), "")
        self.assertEqual(resolve_aspect_ratio(None, True), "")
        for enabled in (True, False):
            self.assertEqual(resolve_aspect_ratio(image, enabled, 800, 800), "1:1")
        for dims in [(0, 2), (-1, 2), (None, 2), (3, None), (True, 1), (2.1, 1)]:
            with self.subTest(dims=dims), self.assertRaisesRegex(ValueError, "width and height"):
                resolve_aspect_ratio(image, False, *dims)

    def test_literal_task_replacement_and_fallbacks(self):
        user = 'Keep "{aspect_ratio}", {custom_prompt} and {input text} intact.'
        task = '{"key":"value"}\n{custom_prompt}\n{custom_prompt}\n{aspect_ratio}'
        self.assertEqual(render_task_prompt(user, task), '{"key":"value"}\n' + user + '\n' + user + '\nadaptive')
        self.assertEqual(render_task_prompt(user, "Task"), "Task\n\n" + user)
        self.assertEqual(render_task_prompt(user, "  "), user)
        self.assertEqual(render_task_prompt("", "Task"), "Task")

    def test_old_placeholder_requires_explicit_migration_in_task_only(self):
        with self.assertRaisesRegex(ValueError, "Replace \\{input text\\} with \\{custom_prompt\\}"):
            render_task_prompt("red", "Edit: {input text}")
        self.assertEqual(render_task_prompt("{input text}", "{custom_prompt}"), "{input text}")

    def test_custom_prompt_uses_the_rendered_length_limit(self):
        task = "{custom_prompt}/{custom_prompt}/{custom_prompt}"
        self.assertEqual(render_task_prompt("red", task, max_chars=11), "red/red/red")
        with self.assertRaisesRegex(ValueError, "max_input_chars"):
            render_task_prompt("red", task, max_chars=10)

    def test_vision_context_is_optional_and_invalidates_fixed_seed_and_prompt_caches(self):
        image = SimpleNamespace(shape=(1, 3072, 5440, 3))
        self.assertEqual(prepare_vision_prompt("raw", "", "", image, None, False, None, None), ("raw", {}))
        text, context = prepare_vision_prompt(
            "edit", "JSON only", "{custom_prompt} at {aspect_ratio}", image, None, False, 1920, 1080,
        )
        self.assertEqual(text, "edit at 16:9")
        self.assertEqual(context, {"system_prompt": "JSON only", "reference_media": "Reference Media: <Picture 1> aspect_ratio 16:9\n"})
        for key in context:
            other = {**context, key: "changed"}
            args = dict(model_name="model", preset_prompt="preset", custom_prompt=text, seed=7)
            for fn in (get_cache_key, build_node_input_signature):
                self.assertNotEqual(fn(**args, **context), fn(**args, **other))
        self.assertEqual(prepare_vision_prompt("", "", "", None, image, True, None, None)[1],
                         {"reference_media": "Video frame aspect_ratio: 85:48\n"})
        self.assertEqual(prepare_vision_prompt("", "", "", None, None, False, 600, 800)[1],
                         {"reference_media": "Aspect ratio: 3:4\n"})


class QwenThinkingBudgetTests(unittest.TestCase):
    def test_default_plan_scales_answer_reserve_with_available_output(self):
        self.assertEqual(
            resolve_qwen_output_token_plan(3000),
            (3000, 2000, 1000),
        )

    def test_plan_accounts_for_prompt_and_context_overhead(self):
        self.assertEqual(
            resolve_qwen_output_token_plan(
                4096,
                prompt_tokens=3000,
                context_window=3500,
            ),
            (372, 512, 0),
        )

    def test_plan_caps_reasoning_only_when_requested(self):
        available, answer_reserve, reasoning_budget = resolve_qwen_output_token_plan(
            8192,
            max_reasoning_tokens=QWEN_MAX_REASONING_BUDGET_TOKENS,
        )
        self.assertEqual((available, answer_reserve), (8192, 5462))
        self.assertEqual(reasoning_budget, QWEN_MAX_REASONING_BUDGET_TOKENS)

    def test_default_thinking_gate_disables_at_3000_tokens(self):
        self.assertFalse(resolve_qwen_thinking_mode(True, 3000, quiet=True))

    def test_default_thinking_gate_allows_budget_at_3072_tokens(self):
        self.assertTrue(resolve_qwen_thinking_mode(True, 3072, quiet=True))

    def test_explicit_enforced_budget_can_use_shorter_reasoning(self):
        self.assertTrue(
            resolve_qwen_thinking_mode(
                True,
                3000,
                min_reasoning_tokens=512,
                answer_reserve_tokens=2000,
                quiet=True,
            )
        )

    def test_nonpositive_output_budget_disables_thinking(self):
        self.assertFalse(resolve_qwen_thinking_mode(True, 0, quiet=True))


if __name__ == "__main__":
    unittest.main()
