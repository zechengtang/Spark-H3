# Comfy Registry release

Spark-H3 publishes one cross-platform archive for
[`comfyui-spark-h3`](https://registry.comfy.org/nodes/comfyui-spark-h3)
under publisher `zechengtang`. The node page shows the current review status.
The Registry archive includes the installer and workflows. If no compatible
backend is already installed or available locally, the installer looks up the
pinned GitHub Release and extracts the matching `spark-h3-kitchen` wheel.
ComfyUI keeps its own `comfy-kitchen` installation.

Spark-H3 v0.2.2 supports ComfyUI 0.38.x–0.50.x with Python 3.12 or newer.
The Registry build targets `comfyui-v0.2.2`. The [metadata template](../comfyui/standalone/pyproject.toml.in)
declares the full range for new builds. The original v0.2.2 ZIPs retain the
earlier metadata because compatibility was verified after release.

For v0.2.2, each platform ZIP must contain one `spark-h3-kitchen` wheel,
version `0.2.45+spark.h3.<arch>.cu130.4`. This applies even when the host
uses an older official `comfy-kitchen`. Build `.4` adds `SPARK_DIAG_MAX_ABI`
for native `independent-max` routing and keeps `exact_mask` for reference checks.
The [v0.2.1 archives](https://github.com/zechengtang/Spark-H3/releases/tag/comfyui-v0.2.1)
contain older wheels and cannot supply the v0.2.2 backend.

| Platform | GPU | GitHub Release asset |
| --- | --- | --- |
| Windows x86_64 | SM86 | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm86-cu130.zip` |
| Windows x86_64 | SM89 | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm89-cu130.zip` |
| Windows x86_64 | SM120 | `ComfyUI-Spark-H3-0.2.2-windows-x86_64-sm120-cu130.zip` |
| Linux x86_64 | SM120 | `ComfyUI-Spark-H3-0.2.2-linux-x86_64-sm120-cu130.zip` |

The Registry package includes node definitions for SM86, SM89 and SM120.
On Linux, SM86 and SM89 require a local backend build.

## Build a local preview

Run this from the repository root to inspect a local build.
This example checks packaging only and does not publish a release.

```bash
VERSION=0.2.2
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
  For this preview it should read `comfyui-v0.2.2`.
- `ComfyUI-Spark-H3-0.2.2-registry.zip` contains the package files at its
  root, with 15 workflows and no bundled wheels.

## Publish a new version

**Version 0.2.1 has already been submitted.** Use a new, unused version for
the next submission. A pending review or a withdrawn release does not make
the version available for reuse.

1. Build a local preview with the new version. For v0.2.2, verify the three
   `cu130` archives listed above on the matching GitHub Release. Check each
   ZIP's `spark_h3_build.json` against the single 0.2.45 wheel in `wheelhouse/`,
   including the architecture, platform and SHA-256 digest. Confirm that the
   publication workflow checks the same three targets.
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
