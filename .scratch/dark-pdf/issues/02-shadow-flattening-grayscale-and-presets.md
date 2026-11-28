# 02: Shadow flattening, Grayscale mode & presets

**What to build:** Extend the image enhancement engine and CLI with uneven-lighting / shadow-flattening normalization (toggle plus strength), a Grayscale output mode, and three named presets (*Gentle*, *Standard Scan*, *High Contrast*) that configure sensible default slider values for common document types.

**Blocked by:** 01: Project scaffolding & end-to-end basic PDF enhancement (CLI + core)

**Status:** resolved

- [x] Enabling **Flatten Shadows / Uneven Lighting** measurably reduces background luminance variance across a synthetic page with a dark shadow gradient while keeping text dark and legible.
- [x] Adjusting shadow-flattening strength smoothly scales the illumination correction from subtle to strong, and disabling the toggle leaves global lightness/darkness behavior unaffected.
- [x] Enabling **Grayscale** mode produces desaturated grayscale output while Color mode continues to preserve color saturation on colored highlights and figures.
- [x] Three named presets (*Gentle*, *Standard Scan*, *High Contrast*) are defined with clear, distinct parameter sets and can be selected from both the core API and CLI (with individual parameter overrides still allowed).
- [x] All new enhancement modes and presets are verified end-to-end with automated tests on shadowed and colored synthetic PDFs, with `pytest`, `ruff`, and `mypy` passing.
