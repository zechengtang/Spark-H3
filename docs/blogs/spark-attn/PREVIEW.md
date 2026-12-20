# Preview and publish the Spark-H3 blog

[Read the article](README.md), or render its interactive animations, visual
comparisons, and distilled-model integration samples locally.

## Local preview

From the repository root (Python Markdown and Node.js are required):

```bash
python -m pip install -r docs/blogs/spark-attn/requirements.txt
python docs/blogs/spark-attn/preview.py prepare
python docs/blogs/spark-attn/preview.py check
python docs/blogs/spark-attn/preview.py serve --port 6008
```

Open http://127.0.0.1:6008/. Choose another port if it is already occupied.
The preview has no dependency on the MiniMax-H3-Sparse checkout or its gallery
server. Model weights and a GPU are not needed.

`prepare` downloads the attributed Yang Song illustration, pinned KaTeX
assets, and pinned Assistant/Newsreader WOFF2 fonts into the ignored
`.preview/` directory. KaTeX and both SIL Open Font License texts are retained
beside their assets.
Use `--runtime /path/to/cache` on each command, or set `SPARK_BLOG_RUNTIME`, to
choose another location. Rendering then works offline once media is present.

## Video assets

Large media is excluded from Git. To reproduce the full page, supply the 32
browser-preview videos and comparison posters under the runtime directory
(`.preview/` by default).

- `<runtime>/gallery/`: filenames listed in `gallery.json`.
- `<runtime>/integration/`: paths listed in `integration/media.json`.

The integration manifests beside `media.json` supply prompts, labels, and
measurements. The preview serves only allowlisted files and supports video
byte-range requests. Missing video assets do not prevent article rendering,
but their browser requests will return 404.

To rebuild the [animations](animations/README.md), run

```bash
python docs/blogs/spark-attn/animations/build.py
```

## Export a static site

Use the preview dependencies, cached assets and media described above.
Choose a new destination outside the checkout. The exporter refuses to
overwrite an existing site.

```bash
python docs/blogs/spark-attn/export_github_pages.py \
  --output /path/outside/git/new-export/site
python -m http.server 8000 --directory /path/outside/git/new-export
```

Open <http://localhost:8000/site/> to check the project path. Relative URLs
also work under `/Spark-H3/`. Keep the directory structure intact.

The exporter writes `site/`, `spark-h3-site.zip` and `export.json` locally.
The ZIP includes `index.html` at its root and needs no Python runtime.
`site/site-manifest.json` lists file sizes and hashes. The site includes
browser previews. Keep the original lossless FFV1 files in experiment storage.

## Deploy to GitHub Pages

1. Attach `spark-h3-site.zip` to a GitHub Release and record its tag.
2. Set **Settings → Pages → Source** to **GitHub Actions**.
3. Open **Actions → Deploy Spark-H3 blog → Run workflow** and enter the tag.
4. After the [deployment workflow](../../../.github/workflows/deploy-blog.yml)
   verifies the files against the manifest and publishes the site, check
   [the published article](https://zechengtang.github.io/Spark-H3/).
