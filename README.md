# SAM 3 — TensorRT Inference · Project Page

A static, single-page site for the [`sam3-trt`](https://github.com/yimin-pan/sam3-trt) project,
built for GitHub Pages.

## Files

- `index.html` — page markup and all content sections.
- `styles.css` — dark, modern theme (NVIDIA-green accents), fully responsive.
- `script.js` — sticky nav, mobile menu, and reveal-on-scroll animations.
- `.nojekyll` — tells GitHub Pages to serve files as-is (no Jekyll processing).

## Preview locally

```bash
python -m http.server 8000
# then open http://localhost:8000
```

## Deploy to GitHub Pages

1. Push these files to the repo (e.g. the `website` branch or a `gh-pages` branch, or `docs/` on `main`).
2. In the repo: **Settings → Pages → Build and deployment → Source**, pick the branch/folder.
3. The site will be served at `https://yimin-pan.github.io/sam3-trt/`.

## Notes

- The hero image loads from `assets/example.png` on the `main` branch via the raw GitHub URL.
  If the image is missing, a placeholder is shown automatically.
- The footer links to `LICENSE` in the repo — update the label if you want the license name shown explicitly.
