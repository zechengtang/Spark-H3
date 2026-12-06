const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

let extension;
const source = fs.readFileSync(
    path.join(__dirname, "../web/spark_mode_widgets.js"), "utf8",
).replace(/^import .*;\s*$/m, "");
vm.runInNewContext(source, {
    app: { registerExtension(value) { extension = value; } },
});

function makeNode(comfyClass, scopeValue) {
    const node = {
        comfyClass,
        widgets: [
            { name: "sparse_scope", value: scopeValue },
        ],
        properties: {},
        inputs: [],
        addWidget(type, name, value, callback, options) {
            const widget = { type, name, value, callback, options };
            this.widgets.push(widget);
            return widget;
        },
    };
    extension.nodeCreated(node);
    return node;
}

for (const architecture of ["SM86", "SM89", "SM120"]) {
    const comfyClass = `MiniMaxH3SparkAttention${architecture}`;
    for (const [saved, expected] of [
        [undefined, "joint-video"],
        ["joint-video", "joint-video"],
        ["target-video", "target-video"],
    ]) {
        test(`${architecture}: named workflow scope ${saved ?? "omitted"}`, () => {
            // A stale positional value must not override the named defaults.
            const node = makeNode(comfyClass, "target-video");
            const values = saved === undefined ? {} : { sparse_scope: saved };
            node.onConfigure({ widgets_values_named: values });
            assert.equal(node.widgets[0].value, expected);
            extension.loadedGraphNode(node);
            assert.equal(node.widgets[0].value, expected);
            assert.equal(node._sparkRef2VAHint, undefined);
        });
    }

    for (const [saved, expected] of [
        ["target-video", "target-video"],
        ["joint-video", "joint-video"],
    ]) {
        test(`${architecture}: positional workflow preserves scope ${saved}`, () => {
            const node = makeNode(comfyClass, "joint-video");
            // Simulate ComfyUI restoring positional values after node creation.
            node.widgets[0].value = saved;
            node.onConfigure({ widgets_values: [saved] });
            assert.equal(node.widgets[0].value, expected);
            extension.loadedGraphNode(node);
            assert.equal(node.widgets[0].value, expected);
        });

        test(`${architecture}: graph loading preserves scope ${saved}`, () => {
            const node = makeNode(comfyClass, "joint-video");
            node.widgets[0].value = saved;
            extension.loadedGraphNode(node);
            assert.equal(node.widgets[0].value, expected);
        });

        test(`${architecture}: creation and widget changes preserve scope ${saved}`, () => {
            const node = makeNode(comfyClass, saved);
            assert.equal(node.widgets[0].value, expected);
            node.widgets[0].value = saved;
            node.widgets[0].callback(saved);
            assert.equal(node.widgets[0].value, expected);
        });
    }

    for (const named of [true, false]) {
        test(`${architecture}: manual target survives ${named ? "named" : "positional"} save/reload`, () => {
            const node = makeNode(comfyClass, "joint-video");
            node.onConfigure({ widgets_values_named: { sparse_scope: "target-video" } });
            assert.equal(node.widgets[0].value, "target-video");
            // Both options remain selectable without changing saved behavior.
            node.widgets[0].value = "joint-video";
            node.widgets[0].callback("joint-video");
            assert.equal(node.widgets[0].value, "joint-video");
            node.widgets[0].value = "target-video";
            node.widgets[0].callback("target-video");
            assert.equal(node.widgets[0].value, "target-video");
            const serialized = {
                widgets_values: node.widgets.filter((widget) => widget.serialize !== false).map((widget) => widget.value),
            };
            if (named) serialized.widgets_values_named = { sparse_scope: "target-video" };
            node.onSerialize?.(serialized);
            const restored = makeNode(comfyClass, "joint-video");
            restored.widgets[0].value = serialized.widgets_values[0];
            restored.onConfigure(serialized);
            extension.loadedGraphNode(restored);
            assert.equal(restored.widgets[0].value, "target-video");
            assert.equal(serialized.widgets_values.length, 1);
            assert.deepEqual(node.properties, {});
        });
    }

    test(`${architecture}: omitted positional scope uses new default`, () => {
        const node = makeNode(comfyClass, "joint-video");
        node.onConfigure({ widgets_values: [] });
        extension.loadedGraphNode(node);
        assert.equal(node.widgets[0].value, "joint-video");
    });

    for (const unsupported of ["invalid", "target", "ref+target"]) {
        test(`${architecture}: unsupported scope ${unsupported} reaches backend validation unchanged`, () => {
            const node = makeNode(comfyClass, unsupported);
            assert.equal(node.widgets[0].value, unsupported);
            node.onConfigure({ widgets_values_named: { sparse_scope: unsupported } });
            extension.loadedGraphNode(node);
            assert.equal(node.widgets[0].value, unsupported);
            node.onConfigure({ widgets_values: [unsupported] });
            extension.loadedGraphNode(node);
            assert.equal(node.widgets[0].value, unsupported);
        });
    }

    test(`${architecture}: newly created joint scope needs no switch reminder`, () => {
        const node = makeNode(comfyClass, "joint-video");
        assert.equal(node.widgets[0].value, "joint-video");
        assert.equal(node._sparkRef2VAHint, undefined);
        assert.equal(node.widgets.filter((widget) => widget.serialize !== false).length, 1);
    });
}
