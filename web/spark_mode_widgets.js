import { app } from "../../../scripts/app.js";

const SPARK_NODES = new Set([
    "MiniMaxH3SparkAttentionSM86",
    "MiniMaxH3SparkAttentionSM89",
    "MiniMaxH3SparkAttentionSM120",
    "MiniMaxH3SolAttentionSM120",
]);
const MODE_DEFAULTS = {
    mode: "fidelity",
    warmup_mode: "warmup_ratio",
    warmup_ratio: 0.2,
    warmup_steps: 4,
    topk_mode: "topk_ratio",
    topk_blocks: 228,
    sparse_scope: "joint-video",
};

const MODE_PRESETS = {
    speed: { warmup_mode: "warmup_ratio", warmup_ratio: 0.0 },
    fidelity: { warmup_mode: "warmup_ratio", warmup_ratio: 0.2 },
};

// ComfyUI localizes schema inputs via locales/*/nodeDefs.json. These hints
// are created by the extension and have no corresponding schema inputs.
const HINTS = {
    en: {
        speed: ["High-res second pass → Switch to speed",
            "For the second, high-resolution pass, switch to speed and skip dense warmup."],
        kitchen: ["Accelerate dense warmup → Use kitchen",
            "Use Kitchen for dense warmup, fixed dense layers and dense fallback. Sparse attention stays unchanged."],
        max: ["0.98 / 2 MP · Try independent-max for higher fidelity",
            "Switch layouts without changing Top-K or scope. Compared with q_reuse_k, independent-max came closer to Dense on most 2 MP test pairs and some 0.98 MP pairs."],
        warning: " (Slow for Ref2VA · Not recommended)",
        oom: ["Spark-H3 · GPU out of memory (OOM)?",
            "Try Kijai's memory-friendly chunked Spark-Attn in comfy-kitchen."],
    },
    zh: {
        speed: ["双采高分辨率二阶段：建议使用 mode=speed → 一键切换",
            "双采工作流的高分辨率第二阶段建议使用 speed。点击后跳过 Dense 预热。"],
        kitchen: ["Dense warmup 加速：可使用 dense_backend=kitchen → 一键切换",
            "使用 Kitchen 执行 Dense 预热、固定全量计算的层和 Dense 回退。稀疏计算保持不变。"],
        max: ["0.98MP / 2MP 保真度优先 → 试用 independent-max",
            "只切换布局，保留 Top-K 和稀疏范围。与 q_reuse_k 相比，independent-max 在多数 2MP 和部分 0.98MP 测试样本上更接近 Dense 输出。"],
        warning: "（Ref2VA 高开销，不推荐）",
        oom: ["Spark-H3 · 显存不足（OOM）？",
            "建议使用 Kijai 在 comfy-kitchen 中实现的显存友好型分块 Spark-Attn。"],
    },
};

function hintLanguage(locale) {
    const tag = String(locale ?? "").trim().replaceAll("_", "-").toLowerCase();
    return tag === "zh" || /^zh-(?:hans|cn|sg)(?:-|$)/.test(tag) ? "zh" : "en";
}

function uiLocale() {
    return app.extensionManager?.setting?.get?.("Comfy.Locale") ??
        app.ui?.settings?.getSettingValue?.("Comfy.Locale") ??
        globalThis.document?.documentElement?.lang;
}

// Open workflows and nested graphs can coexist. Keep just one settings
// listener and never retain a node after its graph is closed.
const hintNodes = new Set();
const forgetHintNode = new FinalizationRegistry(ref => hintNodes.delete(ref));
let settingsSource;
let errorSource;
let language = "en";

function refreshLanguage(event) {
    const next = hintLanguage(event?.detail?.value ?? uiLocale());
    if (next === language) return;
    language = next;
    for (const ref of hintNodes) {
        const node = ref.deref();
        if (node) localizeHints(node);
        else hintNodes.delete(ref);
    }
}

function observeLanguage() {
    const settings = app.ui?.settings;
    if (settings !== settingsSource) {
        settingsSource?.removeEventListener?.("Comfy.Locale.change", refreshLanguage);
        settingsSource = settings;
        settings?.addEventListener?.("Comfy.Locale.change", refreshLanguage);
    }
    refreshLanguage();
}

function showSparkOomHint({ detail: error }) {
    if (!error) return;
    const gpuOom = /^torch\.(?:cuda\.)?OutOfMemoryError$/.test(error.exception_type) ||
        /CUDA(?: error)?:? out of memory|ran out of memory on your GPU/i.test(error.exception_message);
    if (!gpuOom) return;

    // Samplers run the patch. Match their actual stack, since the open graph
    // may be unrelated to the queued prompt that failed.
    const sparkNode = SPARK_NODES.has(error.node_type) && !error.node_type.includes("Sol");
    const sparkFrame = /\b(?:_native_spark_attention|_native_spark_qkv|comfy_kitchen_spark_attention|spark_h3_kitchen)\b/;
    const sparkStack = Array.isArray(error.traceback) && error.traceback.some(frame => sparkFrame.test(frame));
    if (!sparkNode && !sparkStack) return;

    const [summary, detail] = HINTS[language].oom;
    const toast = app.extensionManager?.toast;
    if (toast?.warning) toast.warning(summary, { description: detail, duration: 15000 });
    else toast?.add?.({ severity: "warn", summary, detail, life: 15000 });
}

function localizeHints(node) {
    const copy = HINTS[language];
    for (const [hint, [label, tooltip]] of [
        [node._sparkTwoStageHint, copy.speed],
        [node._sparkDenseBackendHint, copy.kitchen],
        [node._sparkIndependentMaxHint, copy.max],
    ]) {
        if (!hint) continue;
        hint.label = label;
        hint.tooltip = tooltip;
    }
    syncScopeLabel(node, node.widgets?.find(w => w.name === "sparse_scope"));
    node.setDirtyCanvas?.(true, true);
}

function applyModePreset(node) {
    const widgets = new Map((node.widgets ?? []).map((widget) => [widget.name, widget]));
    const preset = MODE_PRESETS[widgets.get("mode")?.value];
    if (!preset) return;
    for (const [name, value] of Object.entries(preset)) {
        const widget = widgets.get(name);
        if (widget && !modeIsLinked(node, name)) widget.value = value;
    }
}

function presetMatches(node) {
    const widgets = new Map((node.widgets ?? []).map((widget) => [widget.name, widget]));
    const mode = widgets.get("mode")?.value;
    const preset = MODE_PRESETS[mode];
    if (!preset) return true;
    if (modeIsLinked(node, "warmup_mode") || modeIsLinked(node, "warmup_ratio")) {
        return false;
    }
    return widgets.get("warmup_mode")?.value === preset.warmup_mode &&
        Math.abs(Number(widgets.get("warmup_ratio")?.value) - preset.warmup_ratio) < 1e-9;
}

function markCustomIfNeeded(node, notify = true) {
    const mode = node.widgets?.find((widget) => widget.name === "mode");
    if (!mode || modeIsLinked(node, "mode") || !MODE_PRESETS[mode.value] || presetMatches(node)) {
        return;
    }
    const previousValue = mode.value;
    mode.value = "custom";
    if (notify) node.onWidgetChanged?.("mode", mode.value, previousValue, mode);
}

function modeIsLinked(node, name) {
    const input = node.inputs?.find((item) => item.name === name);
    return input?.link != null;
}

function setVisible(widget, visible) {
    if (!widget) return;
    widget.hidden = !visible;
    widget.options ??= {};
    widget.options.hidden = !visible;
}

function installTwoStageHint(node) {
    if (typeof node.addWidget !== "function" || node._sparkTwoStageHint) return;
    const hint = node.addWidget(
        "button",
        "spark_hint_speed",
        null,
        () => {
            const mode = node.widgets?.find((widget) => widget.name === "mode");
            if (!mode || modeIsLinked(node, "mode")) return;
            const previousValue = mode.value;
            mode.value = "speed";
            applyModePreset(node);
            node.onWidgetChanged?.("mode", mode.value, previousValue, mode);
            syncModeWidgets(node);
        },
        { serialize: false },
    );
    hint.serialize = false;
    hint.options ??= {};
    hint.options.serialize = false;
    node._sparkTwoStageHint = hint;
}

function installDenseBackendHint(node) {
    const backend = node.widgets?.find((widget) => widget.name === "dense_backend");
    if (!backend || typeof node.addWidget !== "function" || node._sparkDenseBackendHint) return;
    const hint = node.addWidget(
        "button",
        "spark_hint_kitchen",
        null,
        () => {
            if (modeIsLinked(node, "dense_backend")) return;
            const previousValue = backend.value;
            backend.value = "kitchen";
            backend.callback?.(backend.value);
            node.onWidgetChanged?.("dense_backend", backend.value, previousValue, backend);
            syncModeWidgets(node);
        },
        { serialize: false },
    );
    hint.serialize = false;
    hint.options ??= {};
    hint.options.serialize = false;
    node._sparkDenseBackendHint = hint;
}

function canSuggestIndependentMax(node) {
    const mode = node.widgets?.find(w => w.name === "mode");
    const layout = node.widgets?.find(w => w.name === "reblock_layout");
    return layout?.value === "q_reuse_k" && mode?.value !== "dense" &&
        !modeIsLinked(node, "mode") && !modeIsLinked(node, "reblock_layout");
}

function installIndependentMaxHint(node) {
    const layout = node.widgets?.find(w => w.name === "reblock_layout");
    if (!layout || typeof node.addWidget !== "function" || node._sparkIndependentMaxHint) return;
    const hint = node.addWidget(
        "button",
        "spark_hint_independent_max",
        null,
        () => {
            if (!canSuggestIndependentMax(node)) return;
            const previousValue = layout.value;
            layout.value = "independent-max";
            layout.callback?.(layout.value);
            node.onWidgetChanged?.("reblock_layout", layout.value, previousValue, layout);
        },
        { serialize: false },
    );
    hint.serialize = false;
    hint.options ??= {};
    hint.options.serialize = false;
    node._sparkIndependentMaxHint = hint;
}

// Decorate the label only. API prompts and workflow links use the original
// input name and the unmodified "target-video" option.
const originalScopeLabels = new WeakMap();
function syncScopeLabel(node, scope) {
    if (!scope) return;
    if (scope.value === "target-video" && !modeIsLinked(node, "sparse_scope")) {
        if (!originalScopeLabels.has(scope)) originalScopeLabels.set(scope, scope.label);
        scope.label = (originalScopeLabels.get(scope) || scope.name) + HINTS[language].warning;
    } else if (originalScopeLabels.has(scope)) {
        scope.label = originalScopeLabels.get(scope);
        originalScopeLabels.delete(scope);
    }
}

function syncModeWidgets(node) {
    const widgets = new Map((node.widgets ?? []).map((widget) => [widget.name, widget]));
    // Some loaders restore linked or pasted widget values after configure().
    const scope = widgets.get("sparse_scope");
    const normalized = normalizeScope(scope?.value);
    if (scope && scope.value !== normalized) scope.value = normalized;
    syncScopeLabel(node, scope);
    const topkMode = widgets.get("topk_mode")?.value ?? "topk_ratio";
    const warmupMode = widgets.get("warmup_mode")?.value ?? "warmup_ratio";

    // A linked mode is decided at execution time, so keep both values editable.
    const topkLinked = modeIsLinked(node, "topk_mode");
    const warmupLinked = modeIsLinked(node, "warmup_mode");
    const modeLinked = modeIsLinked(node, "mode");
    setVisible(widgets.get("topk_ratio"), topkLinked || topkMode === "topk_ratio");
    setVisible(widgets.get("topk_blocks"), topkLinked || topkMode === "topk_blocks");
    setVisible(widgets.get("warmup_ratio"), warmupLinked || warmupMode === "warmup_ratio");
    setVisible(widgets.get("warmup_steps"), warmupLinked || warmupMode === "warmup_steps");
    setVisible(node._sparkTwoStageHint, !modeLinked && widgets.get("mode")?.value === "fidelity");
    setVisible(
        node._sparkDenseBackendHint,
        !modeIsLinked(node, "dense_backend") && widgets.get("dense_backend")?.value === "inherit",
    );
    setVisible(node._sparkIndependentMaxHint, canSuggestIndependentMax(node));

    if (typeof node.computeSize === "function" && typeof node.setSize === "function") {
        const [width, height] = node.computeSize();
        node.setSize([Math.max(node.size[0], width), height]);
    }
    node.setDirtyCanvas?.(true, true);
}

const RETIRED_INPUTS = new Set(["tail_granularity", "producer_chunk"]);
const LEGACY_GRAINS = new Set(["query", "block", "block8x8"]);

function normalizeScope(value) {
    if (value === "target") return "target-video";
    if (value === "ref+target" || value == null) return MODE_DEFAULTS.sparse_scope;
    return value;
}

function namedWidgets(serialized) {
    const values = serialized?.widgets_values;
    return serialized?.widgets_values_named ??
        (values && typeof values === "object" && !Array.isArray(values) ? values : undefined);
}

// The first 12 widgets through dense_backend are unchanged. Old bundled
// examples and new workflows both have 14 values, so length alone is ambiguous.
function migrateSparkValues(serialized) {
    const values = serialized?.widgets_values;
    const named = namedWidgets(serialized);
    if (Array.isArray(values)) {
        if (LEGACY_GRAINS.has(values[11]) || (typeof values[0] === "boolean" && values[11] == null)) {
            // Before dense_backend, the grain occupied its slot. The optional
            // layout was already in the right place and must not shift left.
            if (typeof values[0] === "boolean") values[0] = values[0] ? MODE_DEFAULTS.mode : "dense";
            values[11] = "inherit";
        } else if (LEGACY_GRAINS.has(values[12]) || (values.length > 12 && values[12] == null && (
            values.length > 14 || ["q_reuse_k", "independent", "independent-max"].includes(values[13]) ||
            serialized.inputs?.some(input => input.name === "tail_granularity")
        ))) {
            // Scope was absent in examples, before the numeric chunk size in
            // older builds, and after it in the first sep-video release.
            const [, layout, first, second] = values.splice(12);
            const scope = typeof first === "string" ? first :
                typeof second === "string" ? second : MODE_DEFAULTS.sparse_scope;
            values.push(layout ?? "q_reuse_k", normalizeScope(scope));
        } else if (values.length > 13) {
            values[13] = normalizeScope(values[13]);
        }
    }
    if (named) {
        for (const name of RETIRED_INPUTS) delete named[name];
        named.sparse_scope = normalizeScope(named.sparse_scope ?? values?.[13]);
    }
}

function migrateScopeGraph(graph) {
    const removedLinks = new Set();
    for (const node of graph.nodes ?? []) {
        if (!SPARK_NODES.has(node.type) || node.type.includes("Sol")) continue;
        migrateSparkValues(node);
        for (let index = (node.inputs?.length ?? 0) - 1; index >= 0; index--) {
            if (!RETIRED_INPUTS.has(node.inputs[index].name)) continue;
            const linkId = node.inputs[index].link;
            if (linkId != null) removedLinks.add(linkId);
            node.inputs.splice(index, 1);
            for (const link of graph.links ?? []) {
                const target = Array.isArray(link) ? link[3] : link.target_id;
                const slot = Array.isArray(link) ? link[4] : link.target_slot;
                if (target === node.id && slot > index) {
                    if (Array.isArray(link)) link[4]--;
                    else link.target_slot--;
                }
            }
        }
    }
    if (graph.links) graph.links = graph.links.filter(link =>
        !removedLinks.has(Array.isArray(link) ? link[0] : link.id));
    // Subgraph boundary pins hold link IDs independently of graph.links.
    for (const input of graph.inputs ?? []) {
        if (Array.isArray(input.linkIds)) {
            input.linkIds = input.linkIds.filter(id => !removedLinks.has(id));
        }
    }
    for (const node of graph.nodes ?? []) {
        for (const output of node.outputs ?? []) {
            if (output.links) output.links = output.links.filter(id => !removedLinks.has(id));
        }
    }
    for (const subgraph of graph.definitions?.subgraphs ?? []) migrateScopeGraph(subgraph);
}

app.registerExtension({
    name: "MiniMaxH3.SparkModeWidgets",
    setup() {
        observeLanguage();
        if (app.api !== errorSource) {
            errorSource?.removeEventListener?.("execution_error", showSparkOomHint);
            errorSource = app.api;
            errorSource?.addEventListener?.("execution_error", showSparkOomHint);
        }
    },
    beforeConfigureGraph(graph) {
        migrateScopeGraph(graph);
    },
    nodeCreated(node) {
        const comfyClass = node.comfyClass ?? node.constructor?.comfyClass;
        if (!SPARK_NODES.has(comfyClass)) return;
        if (node._sparkModeWidgetsInstalled) return;
        node._sparkModeWidgetsInstalled = true;
        observeLanguage();
        const ref = new WeakRef(node);
        hintNodes.add(ref);
        forgetHintNode.register(node, ref);
        installTwoStageHint(node);
        installDenseBackendHint(node);
        installIndependentMaxHint(node);
        localizeHints(node);

        for (const name of ["mode", "topk_mode", "warmup_mode", "warmup_ratio", "warmup_steps", "dense_backend", "sparse_scope", "reblock_layout"]) {
            const widget = node.widgets?.find((item) => item.name === name);
            if (!widget) continue;
            const previousCallback = widget.callback;
            widget.callback = function (...args) {
                const result = previousCallback?.apply(this, args);
                if (name === "mode") applyModePreset(node);
                if (name !== "reblock_layout") markCustomIfNeeded(node);
                syncModeWidgets(node);
                return result;
            };
        }

        const previousConnectionsChange = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const result = previousConnectionsChange?.apply(this, args);
            markCustomIfNeeded(this);
            syncModeWidgets(this);
            return result;
        };
        const originalConfigure = node.configure;
        node.configure = function (serialized) {
            if (comfyClass.includes("Sol")) return originalConfigure?.call(this, serialized);
            migrateSparkValues(serialized);
            const result = originalConfigure?.call(this, serialized);
            // Full graph loading removes links above; node paste may restore
            // an obsolete input separately. Let LiteGraph clean up its links.
            for (let i = (this.inputs?.length ?? 0) - 1; i >= 0; i--) {
                if (RETIRED_INPUTS.has(this.inputs[i].name)) this.removeInput(i);
            }
            return result;
        };
        const previousConfigure = node.onConfigure;
        node.onConfigure = function (serialized) {
            const result = previousConfigure?.call(this, serialized);
            // Older workflows can restore widget values by position after the
            // schema order changes. Use their saved names to recover the values.
            const saved = comfyClass.includes("Sol") ? serialized?.widgets_values_named : namedWidgets(serialized);
            if (saved) {
                for (const widget of this.widgets ?? []) {
                    if (widget.name === "mode" &&
                        !Object.prototype.hasOwnProperty.call(saved, "mode") &&
                        saved.enabled === false) {
                        widget.value = "dense";
                    } else if (widget.name === "warmup_ratio" &&
                        !Object.prototype.hasOwnProperty.call(saved, "warmup_ratio") &&
                        Object.prototype.hasOwnProperty.call(saved, "warmup_percent")) {
                        widget.value = Number(saved.warmup_percent) / 100.0;
                    } else if (widget.name === "warmup_mode" && saved.warmup_mode === "warmup_percent") {
                        widget.value = "warmup_ratio";
                    } else if (Object.prototype.hasOwnProperty.call(saved, widget.name)) {
                        widget.value = saved[widget.name];
                    } else if (Object.prototype.hasOwnProperty.call(MODE_DEFAULTS, widget.name)) {
                        widget.value = MODE_DEFAULTS[widget.name];
                    }
                }
            } else {
                // Positional workflows put the old percent value in the same
                // slot now occupied by warmup_ratio.
                const widgets = new Map((this.widgets ?? []).map((widget) => [widget.name, widget]));
                const mode = widgets.get("warmup_mode");
                const ratio = widgets.get("warmup_ratio");
                const legacySchema = serialized?.inputs?.some((input) => input.name === "warmup_percent");
                if (legacySchema && ratio) {
                    ratio.value = Number(ratio.value) / 100.0;
                }
                if (mode?.value === "warmup_percent") mode.value = "warmup_ratio";
            }
            markCustomIfNeeded(this, false);
            syncModeWidgets(this);
            return result;
        };
        syncModeWidgets(node);
    },
    loadedGraphNode(node) {
        const comfyClass = node.comfyClass ?? node.constructor?.comfyClass;
        if (SPARK_NODES.has(comfyClass)) {
            markCustomIfNeeded(node, false);
            syncModeWidgets(node);
        }
    },
});
