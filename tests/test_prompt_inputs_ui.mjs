import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

const file = new URL("../web/js/appearance.js", import.meta.url);
const source = (await readFile(file, "utf8"))
    .replace(/^import .*$/gm, "")
    .replaceAll("import.meta.url", JSON.stringify(file.href));
let extension;
vm.runInNewContext(source, {
    app: { registerExtension(value) { extension = value; } },
    URL,
});

test("old saved recommendations cannot populate new prompt widgets", () => {
    const note = "Qwen3.5 family\nCurrent toggle: thinking ON\nToggle: Hard toggle";
    const vision = {
        type: "ThinkingLLM_QwenVL_GGUF_Advanced",
        inputs: [{ name: "custom_prompt", link: 101 }, { name: "duration_seconds" }],
        widgets_values: ["model", "custom", 5, note],
    };
    const enhancer = { type: "AILab_QwenVL_PromptEnhancer", widgets_values: [5, "Manual settings guide\nInfo"] };
    const api = { type: "ThinkingLLM_OpenAICompatibleAPI", widgets_values: ["{}", "SETUP (one-time):\nHelp"] };
    const graph = { nodes: [vision, api], definitions: { subgraphs: [{ nodes: [enhancer] }] } };
    extension.beforeConfigureGraph(graph);
    extension.beforeConfigureGraph(graph);
    assert.deepEqual(vision.widgets_values, ["model", "custom", 5]);
    assert.equal(vision.inputs[0].link, 101);
    assert.deepEqual(enhancer.widgets_values, [5]);
    assert.deepEqual(api.widgets_values, ["{}"]);
});

test("preserves current workflows, ordinary prompts and unrelated nodes", () => {
    const graph = { nodes: [
        { type: "ThinkingLLM_QwenVL", inputs: [{ name: "task_prompt" }], widgets_values: ["Manual settings guide\nUser"] },
        { type: "ThinkingLLM_QwenVL", widgets_values: ["custom", 5] },
        { type: "ThinkingLLM_QwenVL_Advanced", widgets_values: ["custom", "Write JSON"] },
        { type: "Other", widgets_values: ["Manual settings guide\nUser"] },
    ] };
    const saved = structuredClone(graph);
    extension.beforeConfigureGraph(graph);
    assert.deepEqual(graph, saved);
});
