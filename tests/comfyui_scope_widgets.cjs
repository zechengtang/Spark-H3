// Exercise the shipped extension with the real Python node schemas supplied on stdin.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const schemas = JSON.parse(fs.readFileSync(0, "utf8"));
const englishHints = [
    "High-res second pass → Switch to speed",
    "Accelerate dense warmup → Use kitchen",
    "0.98 / 2 MP · Try independent-max for higher fidelity",
    "Slow for Ref2VA · Not recommended",
];
const source = fs.readFileSync(process.argv[2], "utf8").replace(/^import .*;\n/, "");
function register(app, lang) {
    let extension;
    app.registerExtension = value => { extension = value; };
    vm.runInNewContext(source, { app, document: { documentElement: { lang } } });
    extension.setup();
    return extension;
}
let locale = "zh";
const listeners = [];
const settings = {
    getSettingValue(key) {
        assert.equal(key, "Comfy.Locale");
        return locale;
    },
    addEventListener(key, listener) {
        assert.equal(key, "Comfy.Locale.change");
        listeners.push(listener);
    },
};
const notices = [];
const toast = { warning: (title, options) => notices.push([title, options.description]) };
let onError;
const api = {
    addEventListener(key, listener) {
        assert.equal(key, "execution_error");
        assert.equal(onError, undefined);
        onError = listener;
    },
};
const extension = register({ ui: { settings }, api, extensionManager: { toast } }, "en");
function switchLocale(value) {
    const oldValue = locale;
    locale = value;
    assert.equal(listeners.length, 1);
    listeners[0]({ detail: { value, oldValue } });
}

function create(type, frontend = extension) {
    const schema = schemas[type];
    const node = {
        comfyClass: type, inputs: [], widgets: [],
        configure(data) {
            this.inputs = structuredClone(data.inputs ?? []);
            const positional = Array.isArray(data.widgets_values) ? data.widgets_values : [];
            positional.forEach((value, i) => {
                if (this.widgets[i]) this.widgets[i].value = value;
            });
            this.onConfigure?.(data);
        },
        removeInput(index) { this.inputs.splice(index, 1); },
        addWidget(type, name, value, callback, options) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        },
    };
    for (const [name, [type, options = {}]] of Object.entries({ ...schema.required, ...schema.optional })) {
        if (type === "MODEL") continue;
        node.addWidget(type, name, options.default ?? (Array.isArray(type) ? type[0] : null), null, { ...options });
    }
    frontend.nodeCreated(node);
    return node;
}
const widget = (node, name) => node.widgets.find(w => w.name === name);
function serialize(node) {
    return {
        widgets_values: node.widgets.filter(w => w.options?.serialize !== false).map(w => w.value),
        inputs: node.inputs,
    };
}
function load(type, data) {
    const node = create(type);
    node.configure(data);
    extension.loadedGraphNode(node);
    return node;
}

function check(node, layout = "q_reuse_k", scope = "joint-video") {
    assert.equal(widget(node, "reblock_layout").value, layout);
    assert.equal(widget(node, "sparse_scope").value, scope);
    assert.notEqual(widget(node, "sparse_scope").hidden, true);
    for (const name of ["tail_granularity", "producer_chunk"]) {
        assert.equal(widget(node, name), undefined);
        assert.ok(!node.inputs.some(input => input.name === name));
    }
    assert.ok(!node.widgets.some(w => w.name.includes("Ref2VA")));
    const values = serialize(node).widgets_values;
    assert.equal(values.length, 14);
    assert.deepEqual(values.slice(12), [layout, scope]);
}

function checkIndependentMaxHint(type) {
    const node = create(type);
    const hint = node._sparkIndependentMaxHint;
    const mode = widget(node, "mode");
    const layout = widget(node, "reblock_layout");
    assert.equal(hint.type, "button");
    assert.equal(hint.name, "spark_hint_independent_max");
    assert.equal(hint.label, "0.98MP / 2MP 保真度优先 → 试用 independent-max");
    assert.equal(hint.serialize, false);
    assert.equal(hint.options.serialize, false);
    assert.equal(hint.hidden, false);
    assert.match(layout.options.tooltip, /same Top-K.*Dense.*most 2 MP.*some 0\.98 MP/);
    extension.nodeCreated(node);
    assert.equal(node.widgets.filter(w => w.name === hint.name).length, 1);

    for (const name of ["mode", "reblock_layout"]) {
        node.inputs = [{ name, link: 0 }];
        node.onConnectionsChange();
        assert.equal(hint.hidden, true);
        hint.callback();
        check(node);
        node.inputs = [];
        node.onConnectionsChange();
        assert.equal(hint.hidden, false);
    }
    mode.value = "dense";
    mode.callback("dense");
    assert.equal(hint.hidden, true);
    hint.callback();
    check(node);
    mode.value = "custom";
    mode.callback("custom");
    layout.value = "independent";
    layout.callback(layout.value);
    assert.equal(hint.hidden, true);
    hint.callback();
    check(node, "independent");
    layout.value = "q_reuse_k";
    layout.callback(layout.value);
    assert.equal(hint.hidden, false);

    widget(node, "sparse_scope").value = "target-video";
    widget(node, "warmup_ratio").value = 0.35;
    widget(node, "topk_ratio").value = 0.15;
    const expected = serialize(node);
    expected.widgets_values[12] = "independent-max";
    const changes = [];
    node.onWidgetChanged = (name, value, old) => changes.push([name, value, old]);
    hint.callback();
    assert.deepEqual(changes, [["reblock_layout", "independent-max", "q_reuse_k"]]);
    assert.deepEqual(serialize(node), expected);
    assert.equal(hint.hidden, true);
    const restored = load(type, expected);
    check(restored, "independent-max", "target-video");
    assert.equal(restored._sparkIndependentMaxHint.hidden, true);
}

// Change languages on an open legacy graph. This must not reapply the
// presets, change links or serialize any presentation-only widgets.
function checkLanguageSwitch(type) {
    const node = load(type, {
        widgets_values_named: { sparse_scope: "target", reblock_layout: "q_reuse_k",
            warmup_steps: 7, topk_ratio: 0.15, producer_chunk: 8192 },
        inputs: [{ name: "topk_ratio", link: 91 }],
    });
    const linked = load(type, {
        widgets_values_named: { sparse_scope: "target-video" },
        inputs: [{ name: "sparse_scope", link: 0 }, { name: "reblock_layout", link: 27 }],
    });
    const hints = [node._sparkTwoStageHint, node._sparkDenseBackendHint, node._sparkIndependentMaxHint];
    const scope = widget(node, "sparse_scope");
    const state = () => JSON.stringify([node, linked].map(n => [
        serialize(n), n.widgets.map(w => [w.name, w.hidden]),
    ]));
    const original = state();
    node.onWidgetChanged = linked.onWidgetChanged = () => assert.fail("locale changed a widget value");
    extension.setup();
    extension.nodeCreated(node);
    for (const [tag, speed, kitchen, fidelity, warning, tooltip] of [
        ["en", ...englishHints, /warmup|Top-K/],
        ["zh-Hans", "双采", "Dense warmup 加速", "保真度优先", "不推荐", /预热|切换/],
        ["zh-TW", ...englishHints, /warmup|Top-K/],
        ["zh-Hant-HK", ...englishHints, /warmup|Top-K/],
        ["zh_MO", ...englishHints, /warmup|Top-K/],
        ["ja", ...englishHints, /warmup|Top-K/],
        ["zh_CN", "双采", "Dense warmup 加速", "保真度优先", "不推荐", /预热|切换/],
        ["fr-FR", ...englishHints, /warmup|Top-K/],
        ["zh", "双采", "Dense warmup 加速", "保真度优先", "不推荐", /预热|切换/],
    ]) {
        switchLocale(tag);
        assert.equal(state(), original);
        assert.ok(scope.label.includes(warning));
        assert.equal(scope.label.match(/Ref2VA/g).length, 1);
        assert.equal(widget(linked, "sparse_scope").label, undefined);
        assert.equal(linked._sparkIndependentMaxHint.hidden, true);
        assert.equal(create(type)._sparkIndependentMaxHint.label, hints[2].label);
        assert.equal(widget(node, "reblock_layout").tooltip, undefined, "leave native Tooltip localization to ComfyUI");
        for (const [i, hint] of hints.entries()) {
            assert.ok(hint.label.includes([speed, kitchen, fidelity][i]), hint.label);
            assert.match(hint.tooltip, tooltip);
            assert.equal(hint.serialize, false);
            assert.equal(hint.options.serialize, false);
        }
        check(load(type, serialize(node)), "q_reuse_k", "target-video");
    }
    switchLocale("en");
    // The Ref2VA warning decorates the existing scope selector only.
    assert.deepEqual(node.widgets.filter(w => w.type === "button").map(w => w.label), englishHints.slice(0, 3));
    assert.equal(scope.label, "sparse_scope (" + englishHints[3] + ")");
    assert.equal(scope.value, "target-video");
    const fresh = create(type);
    fresh._sparkTwoStageHint.callback();
    fresh._sparkDenseBackendHint.callback();
    fresh._sparkIndependentMaxHint.callback();
    assert.equal(widget(fresh, "mode").value, "speed");
    assert.equal(widget(fresh, "warmup_ratio").value, 0);
    assert.equal(widget(fresh, "dense_backend").value, "kitchen");
    switchLocale("zh");
    check(fresh, "independent-max");
    assert.ok(fresh.widgets.filter(w => w.type === "button").every(w => w.hidden));
}

for (const type of Object.keys(schemas).filter(t => !t.includes("Sol"))) {
    checkLanguageSwitch(type);
    checkIndependentMaxHint(type);
    const fresh = create(type);
    check(fresh);
    const prefix = serialize(fresh).widgets_values.slice(0, 12);
    const positional = (...tail) => ({ type, widgets_values: [...prefix, ...tail] });
    function roundTrip(data, layout, scope) {
        const restored = load(type, data);
        check(restored, layout, scope);
        check(load(type, serialize(restored)), layout, scope);
        return restored;
    }
    const layouts = schemas[type].optional.reblock_layout[0];
    const scopes = schemas[type].optional.sparse_scope[0];
    assert.match(schemas[type].optional.sparse_scope[1].tooltip, /target-video.*Ref2VA.*not recommended/);
    const labeled = create(type);
    const scopeWidget = widget(labeled, "sparse_scope");
    scopeWidget.label = "稀疏范围";
    scopeWidget.value = "target-video";
    scopeWidget.callback(scopeWidget.value);
    scopeWidget.callback(scopeWidget.value);
    assert.equal(scopeWidget.label, "稀疏范围（Ref2VA 高开销，不推荐）");
    switchLocale("en");
    assert.equal(scopeWidget.label, "稀疏范围 (" + englishHints[3] + ")");
    switchLocale("zh");
    assert.equal(serialize(labeled).widgets_values[13], "target-video");
    labeled.inputs = [{ name: "sparse_scope", link: 81 }];
    labeled.onConnectionsChange();
    assert.equal(scopeWidget.label, "稀疏范围");
    labeled.inputs = [];
    labeled.onConnectionsChange();
    assert.match(scopeWidget.label, /Ref2VA 高开销，不推荐/);
    scopeWidget.value = "joint-video";
    scopeWidget.callback(scopeWidget.value);
    assert.equal(scopeWidget.label, "稀疏范围");
    assert.deepEqual(layouts, ["q_reuse_k", "independent", "independent-max"]);
    assert.deepEqual([...scopes].sort(), ["joint-video", "sep-video", "target-video"]);
    for (const layout of layouts) {
        for (const scope of scopes) {
            // Set both widgets as the user would, then save and reload.
            const manual = create(type);
            for (const [name, value] of [["reblock_layout", layout], ["sparse_scope", scope]]) {
                const w = widget(manual, name);
                w.value = value;
                w.callback?.(value);
            }
            check(manual, layout, scope);
            assert.equal(!!widget(manual, "sparse_scope").label?.includes("不推荐"), scope === "target-video");
            roundTrip(serialize(manual), layout, scope);
            roundTrip(positional(layout, scope), layout, scope);
            roundTrip({ widgets_values_named: { reblock_layout: layout, sparse_scope: scope } }, layout, scope);
            roundTrip({ widgets_values: { tail_granularity: "query", reblock_layout: layout,
                producer_chunk: 8192, sparse_scope: scope } }, layout, scope);
            for (const grain of ["query", "block"]) {
                roundTrip(positional(grain, layout, scope), layout, scope);
                roundTrip(positional(grain, layout, scope, 8192), layout, scope);
                roundTrip(positional(grain, layout, 8192, scope), layout, scope);
            }
        }
    }

    const earliest = roundTrip({ widgets_values: [false, ...prefix.slice(1, 11), "query"] });
    assert.equal(widget(earliest, "mode").value, "dense");
    assert.equal(widget(earliest, "dense_backend").value, "inherit");
    const earlyLayout = roundTrip({
        widgets_values: [true, ...prefix.slice(1, 11), "block", "independent"],
    }, "independent");
    assert.equal(widget(earlyLayout, "dense_backend").value, "inherit");

    // Old examples had 14 entries, like the current schema. Other releases
    // added a scope, a chunk size, or both in either order.
    roundTrip(positional("query", "independent"), "independent");
    roundTrip(positional("block", "q_reuse_k", 16384));
    roundTrip(positional(null, null, 8192, "sep-video"), "q_reuse_k", "sep-video");
    roundTrip(positional("query", "q_reuse_k", "joint-video"));
    for (const [saved, expected] of [
        ["target-video", "target-video"], ["target", "target-video"],
        ["joint-video", "joint-video"], ["ref+target", "joint-video"],
    ]) {
        roundTrip(positional("block", "independent", saved, 8192, "none"), "independent", expected);
        roundTrip(positional("independent-max", saved), "independent-max", expected);
        const named = { widgets_values_named: {
            tail_granularity: "query", reblock_layout: "independent",
            sparse_scope: saved, producer_chunk: 8192,
        } };
        roundTrip(named, "independent", expected);
        assert.deepEqual(named.widgets_values_named, {
            reblock_layout: "independent", sparse_scope: expected,
        });
        const late = create(type);
        late.onConfigure({ widgets_values_named: { sparse_scope: saved } });
        check(late, "q_reuse_k", expected);
        widget(late, "sparse_scope").value = saved;
        extension.loadedGraphNode(late);
        check(late, "q_reuse_k", expected);
    }
    // Explicit saved names take precedence; missing names preserve positional settings.
    roundTrip({ ...positional("query", "q_reuse_k", 8192, "sep-video"),
        widgets_values_named: { reblock_layout: "independent" } }, "independent", "sep-video");
    roundTrip({ ...positional("query", "independent", 8192, "sep-video"),
        widgets_values_named: { sparse_scope: "target" } }, "independent", "target-video");
    roundTrip({ ...positional("query", "independent", "target", 8192),
        widgets_values_named: { reblock_layout: "independent-max" } }, "independent-max", "target-video");
    roundTrip({ ...positional("independent-max", "target-video"),
        widgets_values_named: { sparse_scope: "ref+target" } }, "independent-max", "joint-video");
    roundTrip(positional("independent-max", null), "independent-max");
    roundTrip({ widgets_values_named: { sparse_scope: null } });
    roundTrip({ widgets_values_named: { producer_chunk: 8192 } });
    roundTrip(positional("query", "independent", 8192, "invalid"), "independent", "invalid");

    // Removing the two obsolete input slots must not disconnect the retained ones.
    for (const [objectLinks, scopeFirst] of [[false, false], [false, true], [true, false], [true, true]]) {
        const data = scopeFirst ? positional(null, "independent", "target", null)
            : positional(null, "independent", null, "sep-video");
        data.id = 7;
        data.inputs = [
            { name: "model", link: null },
            { name: "tail_granularity", link: 41 },
            { name: "reblock_layout", link: 42 },
            { name: "sparse_scope", link: 44 },
            { name: "producer_chunk", link: 43 },
        ];
        if (!scopeFirst) [data.inputs[3], data.inputs[4]] = [data.inputs[4], data.inputs[3]];
        const links = data.inputs.slice(1).map(({ link, name }, i) =>
            [link, 1, 0, 7, i + 1, name === "producer_chunk" ? "INT" : "COMBO"]);
        const graph = {
            nodes: [data, { id: 1, type: "PrimitiveNode", outputs: [{ links: [41, 42, 43, 44] }] }],
            links: objectLinks ? links.map(([id, origin_id, origin_slot, target_id, target_slot, type]) =>
                ({ id, origin_id, origin_slot, target_id, target_slot, type })) : links,
        };
        extension.beforeConfigureGraph(graph);
        const once = JSON.stringify(graph);
        extension.beforeConfigureGraph(graph);
        assert.equal(JSON.stringify(graph), once);
        assert.deepEqual(graph.links.map(link => objectLinks ? link.target_slot : link[4]), [1, 2]);
        assert.deepEqual(graph.nodes[1].outputs[0].links, [42, 44]);
        const restored = roundTrip(data, "independent", scopeFirst ? "target-video" : "sep-video");
        assert.deepEqual(restored.inputs.map(input => input.link), [null, 42, 44]);
    }

    // Node paste can bypass the whole-graph hook. Linked null placeholders
    // from the older scope-before-chunk layout must not become numeric scopes.
    const paste = positional("query", null, null, 16384);
    paste.inputs = [
        { name: "tail_granularity", link: null }, { name: "reblock_layout", link: 42 },
        { name: "sparse_scope", link: 44 }, { name: "producer_chunk", link: 43 },
    ];
    const pasted = roundTrip(paste);
    assert.deepEqual(pasted.inputs.map(input => input.link), [42, 44]);

    const nested = positional("query", "independent-max", 16384, "target-video");
    nested.id = 7;
    nested.inputs = [{ name: "producer_chunk", link: 195 }, { name: "sparse_scope", link: 196 }];
    const subgraph = {
        nodes: [nested], inputs: [{ linkIds: [195, 197] }, { linkIds: [196] }],
        links: [{ id: 195, target_id: 7, target_slot: 0 },
                { id: 196, target_id: 7, target_slot: 1 },
                { id: 197, target_id: 8, target_slot: 0 }],
    };
    extension.beforeConfigureGraph({ definitions: { subgraphs: [subgraph] } });
    assert.deepEqual(nested.inputs, [{ name: "sparse_scope", link: 196 }]);
    assert.deepEqual(subgraph.inputs.map(pin => pin.linkIds), [[197], [196]]);
    assert.deepEqual(subgraph.links.map(link => [link.id, link.target_slot]), [[196, 0], [197, 0]]);
    roundTrip(nested, "independent-max", "target-video");
}

const solType = "MiniMaxH3SolAttentionSM120";
const gpuOom = { exception_type: "torch.OutOfMemoryError", exception_message: "Allocation on device 0" };
const sampler = {
    node_type: "KSampler",
    traceback: ['  File "/custom_nodes/my-install/comfyui_nodes.py", line 843, in _native_spark_attention\n'],
};
// Loading a Spark workflow must not cause unrelated failures to show this tip.
for (const detail of [
    { ...gpuOom, node_type: solType },
    { ...gpuOom, node_type: "VAEDecode", traceback: ["in decode"] },
    { ...gpuOom, node_type: "KSampler" },
    { ...sampler, exception_type: "MemoryError", exception_message: "CPU out of memory" },
    { ...sampler, exception_type: "RuntimeError", exception_message: "shape mismatch" },
]) onError({ detail });
assert.equal(notices.length, 0);
const englishOomTip = "Try Kijai's memory-friendly chunked Spark-Attn in comfy-kitchen.";
for (const [lang, title, expectedTip, error] of [
    ["zh-CN", "显存不足（OOM）？",
        "建议使用 Kijai 在 comfy-kitchen 中实现的显存友好型分块 Spark-Attn。", gpuOom],
    ["zh-Hant", "GPU out of memory (OOM)?", englishOomTip,
        { exception_message: "CUDA error: out of memory" }],
    ["fr", "GPU out of memory (OOM)?", englishOomTip,
        { exception_message: "CUDA out of memory. Tried to allocate 1 GiB" }],
]) {
    switchLocale(lang);
    const detail = { ...sampler, ...error };
    const before = structuredClone(detail);
    onError({ detail });
    assert.deepEqual(detail, before);
    assert.equal(notices.length, 1);
    const [heading, tip] = notices.pop();
    assert.equal(heading, "Spark-H3 · " + title);
    assert.equal(tip, expectedTip);
}
delete toast.warning;
toast.add = message => notices.push(message);
for (const type of Object.keys(schemas).filter(t => !t.includes("Sol"))) {
    onError({ detail: { ...gpuOom, node_type: type } });
    assert.equal(notices.length, 1);
    assert.equal(notices.pop().detail, englishOomTip);
}
onError({ detail: { ...gpuOom, node_type: "SamplerCustom", traceback: [
    "    output = comfy_kitchen_spark_attention(",
] } });
assert.equal(notices.pop().severity, "warn");
delete toast.add;
onError({ detail: { ...sampler, ...gpuOom } });

const sol = create(solType);
assert.equal(sol._sparkIndependentMaxHint, undefined);
assert.equal(widget(sol, "sparse_scope"), undefined);
assert.equal(widget(sol, "reblock_layout"), undefined);
widget(sol, "tau").value = 0.75;
const savedSol = { type: solType, ...serialize(sol) };
const initial = structuredClone(savedSol);
switchLocale("zh-TW");
assert.equal(sol._sparkTwoStageHint.label, englishHints[0]);
switchLocale("de");
assert.equal(sol._sparkTwoStageHint.label, englishHints[0]);
assert.deepEqual(serialize(sol), { widgets_values: initial.widgets_values, inputs: initial.inputs });
assert.equal(create(solType, register({}))._sparkTwoStageHint.label, englishHints[0]);
assert.equal(create(solType, register({}, "zh-Hant"))._sparkTwoStageHint.label, englishHints[0]);
const modern = register({ extensionManager: { setting: { get: key => key === "Comfy.Locale" && "zh" } } }, "de");
assert.match(create(solType, modern)._sparkTwoStageHint.label, /双采/);
extension.beforeConfigureGraph({ nodes: [savedSol] });
assert.deepEqual(savedSol, initial);
assert.equal(widget(load(solType, savedSol), "tau").value, 0.75);
console.log("Spark layout and scope migration passed for all Spark architectures and Sol.");
