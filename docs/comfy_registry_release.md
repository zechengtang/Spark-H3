# Comfy Registry release

Spark-H3 publishes one cross-platform archive for
[`comfyui-spark-h3`](https://registry.comfy.org/nodes/comfyui-spark-h3)
under publisher `zechengtang`. The node page shows the current review status.
The Registry archive includes the installer and workflows. If no compatible
backend is already installed or available locally, the installer looks up the
pinned GitHub Release and extracts the matching `spark-h3-kitchen` wheel.
ComfyUI keeps its own `comfy-kitchen` installation.

Registry version `0.2.1` targets [`comfyui-v0.2.1`](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1).
It supports ComfyUI 0.38.x–0.40.x and 0.42.x–0.48.x. The Registry package
requires Python 3.12 or newer. The [metadata template](../comfyui/standalone/pyproject.toml.in)
contains the node description, including the historical v0.1.3 Linux benchmarks.

For current source builds, prepare fresh `.2` backend wheels for 0.2.37
and 0.2.45. The v0.2.1 release predates the dual-anchor ABI. Use a new
release tag for compatible archives before publishing a new node version.

## Build a local preview

Run this from the repository root to inspect a local development build.
This example checks packaging only and does not publish a release.

```bash
VERSION=0.2.2.dev3
python tools/build_comfyui_package.py \
  --registry \
  --version "$VERSION" \
  --publisher-id zechengtang \
  --output-dir dist/registry
```

The [builder](../tools/build_comfyui_package.py) derives the backend tag
`comfyui-v<version>` from the node version. Use `--backend-release-tag` only
when intentionally selecting a different release. Check the following files
under `dist/registry/` before preparing a new version.

- `ComfyUI-Spark-H3/pyproject.toml` contains the node ID, version, publisher
  and ComfyUI compatibility range.
- `ComfyUI-Spark-H3/spark_h3_build.json` records `backend_release_tag`.
  For this preview it should read `comfyui-v0.2.2.dev3`.
- `ComfyUI-Spark-H3-0.2.2.dev3-registry.zip` contains the package files at its
  root, with 15 workflows and no bundled wheels.

## Publish a new version

**Version 0.2.1 has already been submitted.** Use a new, unused version for
the next submission. A pending review or a withdrawn release does not make
the version available for reuse.

1. Build a local preview with the new version. Verify that its GitHub Release
   has all six `cu130` platform archives for `linux-x86_64` and `windows-x86_64`,
   each with `sm86`, `sm89` and `sm120`. See the [build and validation guide](build_test_toolkit.md)
   for the asset naming convention.
2. Configure the repository secret `REGISTRY_ACCESS_TOKEN` with a publishing
   API key for `zechengtang`.
3. Run [Publish Comfy Registry package](../.github/workflows/publish-comfy-registry.yml)
   manually on `main`. Supply the unused version and changelog. Leave the
   backend tag override empty to use the matching GitHub Release, or enter
   the same explicit override used for the preview.
4. The workflow checks the assets, builds and verifies the archive, runs
   `comfy node validate` and checks that the version is unused before publishing.
   Check the Registry version record after the run, including after a failed
   publish attempt, before considering a retry.
