// Exercise the shipped extension with the real Python node schemas supplied on stdin.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const schemas = JSON.parse(fs.readFileSync(0, "utf8"));
let extension;
const source = fs.readFileSync(process.argv[2], "utf8").replace(/^import .*;\n/, "");
vm.runInNewContext(source, { app: { registerExtension(value) { extension = value; } } });

function create(type) {
    const schema = schemas[type];
    const node = {
        comfyClass: type, inputs: [], widgets: [],
        configure(data) {
            this.inputs = structuredClone(data.inputs ?? []);
            (data.widgets_values ?? []).forEach((value, i) => {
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
    extension.nodeCreated(node);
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
function check(node, chunk = 8192, scope = "joint-video") {
    assert.equal(widget(node, "sparse_scope").value, scope);
    assert.notEqual(widget(node, "sparse_scope").hidden, true);
    assert.equal(widget(node, "producer_chunk").value, chunk);
    assert.ok(!node.widgets.some(w => w.name.includes("Ref2VA")));
}

for (const type of Object.keys(schemas).filter(t => !t.includes("Sol"))) {
    const fresh = create(type);
    widget(fresh, "producer_chunk").value = 8192;
    check(fresh);
    check(load(type, serialize(fresh)));
    const oldScopeIndex = fresh.widgets.findIndex(w => w.name === "producer_chunk");
    assert.equal(oldScopeIndex, 14);
    for (const saved of ["target-video", "joint-video", "target", "ref+target"]) {
        const positional = serialize(fresh);
        positional.widgets_values.pop();
        positional.widgets_values.splice(oldScopeIndex, 0, saved);
        const restored = load(type, positional);
        check(restored);
        check(load(type, serialize(restored)));
        const named = { widgets_values_named: { sparse_scope: saved, producer_chunk: 8192 } };
        check(load(type, named));
        assert.equal(named.widgets_values_named.sparse_scope, "joint-video");
    }
    const old = serialize(fresh);
    old.widgets_values = old.widgets_values.slice(0, oldScopeIndex);
    check(load(type, old), schemas[type].optional.producer_chunk[1].default);
    check(load(type, { widgets_values_named: { producer_chunk: 8192 } }));

    // Both graph formats: delete the old link and shift the subsequent input.
    for (const objectLinks of [false, true]) {
        const data = serialize(fresh);
        data.id = 7; data.type = type;
        data.widgets_values.pop();
        data.widgets_values.splice(oldScopeIndex, 0, null);
        data.inputs = [
            { name: "model", link: null },
            { name: "sparse_scope", link: 42, widget: { name: "sparse_scope" } },
            { name: "producer_chunk", link: 43, widget: { name: "producer_chunk" } },
        ];
        const links = [[42, 1, 0, 7, 1, "COMBO"], [43, 1, 0, 7, 2, "INT"]];
        const graph = {
            nodes: [data, { id: 1, type: "PrimitiveNode", outputs: [{ links: [42, 43] }] }],
            links: objectLinks ? links.map(([id, origin_id, origin_slot, target_id, target_slot, type]) =>
                ({ id, origin_id, origin_slot, target_id, target_slot, type })) : links,
        };
        extension.beforeConfigureGraph(graph);
        const once = JSON.stringify(graph);
        extension.beforeConfigureGraph(graph);
        assert.equal(JSON.stringify(graph), once);
        assert.equal(graph.links.length, 1);
        assert.equal(objectLinks ? graph.links[0].target_slot : graph.links[0][4], 1);
        assert.equal(JSON.stringify(graph.nodes[1].outputs[0].links), "[43]");
        const restored = load(type, data);
        check(restored);
        assert.equal(restored.inputs[1].link, 43);
    }
    // Node paste can bypass the whole-graph hook.
    const paste = serialize(fresh);
    paste.widgets_values.pop();
    paste.widgets_values.splice(oldScopeIndex, 0, "target-video");
    paste.inputs = [{ name: "sparse_scope", link: 42 }];
    check(load(type, paste));
    // Current sep-video is preserved, including linked scope inputs.
    widget(fresh, "sparse_scope").value = "sep-video";
    const current = serialize(fresh);
    current.inputs = [{ name: "producer_chunk", link: null }, { name: "sparse_scope", link: 42 }];
    const sep = load(type, current);
    check(sep, 8192, "sep-video");
    assert.equal(sep.inputs[1].link, 42);
    check(load(type, serialize(sep)), 8192, "sep-video");
    widget(fresh, "sparse_scope").value = "joint-video";
    // Nested subgraphs are migrated too.
    const nested = serialize(fresh);
    nested.type = type;
    nested.widgets_values.pop();
    nested.widgets_values.splice(oldScopeIndex, 0, "target-video");
    extension.beforeConfigureGraph({ definitions: { subgraphs: [{ nodes: [nested] }] } });
    check(load(type, nested));
}
const sol = create("MiniMaxH3SolAttentionSM120");
assert.equal(widget(sol, "sparse_scope"), undefined);
console.log("Scope removal/migration checks passed for all Spark architectures and Sol.");
