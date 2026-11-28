# 01: Project scaffolding & end-to-end basic PDF enhancement (CLI + core)

**What to build:** Set up the `uv`-managed Python project with strict typing, linting, formatting, and test tooling, and deliver the first complete vertical slice: enhancing a PDF via the core engine and CLI (`dark-pdf input.pdf -o output.pdf`) by lightening gray/dull page backgrounds and darkening faint text in perceptual lightness (preserving color), writing the enhanced copy safely via atomic temp-file replacement without modifying the original file.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Project is initialized and managed with `uv`, exposing the `dark-pdf` entry point, with `pytest`, `ruff`, and `mypy` (strict mode) passing cleanly.
- [x] Running the enhancement engine or CLI on a synthetic low-contrast PDF (gray background, faint dark text, and a colored shape) produces a readable enhanced PDF whose background luminance is measurably lighter, text luminance is measurably darker, and colored regions retain their color.
- [x] Export writes via a temporary file and atomic replacement so the original input PDF is never modified and failures leave no partial/corrupt file at the output path.
- [x] Configurable **Page Lightness**, **Text Darkness**, and export **DPI** (defaulting to 200 DPI) are accepted by both the core engine API and CLI.
- [x] Core enhancement and CLI behavior are verified end-to-end with automated tests using programmatically generated PDFs.
