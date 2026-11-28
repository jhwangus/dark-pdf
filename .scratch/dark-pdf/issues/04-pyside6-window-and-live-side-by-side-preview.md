# 04: PySide6 desktop window with live side-by-side preview

**What to build:** Build the Windows desktop GUI in PySide6 launched when running `dark-pdf` with no arguments: let users open a PDF via file picker or drag-and-drop, navigate between pages, inspect a live side-by-side **Original | Enhanced** preview with synced zoom/pan and fit controls, and tune all enhancement controls (presets, Page Lightness, Text Darkness, Flatten Shadows toggle + strength, Color/Grayscale toggle) with smooth, non-blocking background preview updates.

**Blocked by:** 01: Project scaffolding & end-to-end basic PDF enhancement (CLI + core), 02: Shadow flattening, Grayscale mode & presets

**Status:** resolved

- [x] Running `uv run dark-pdf` with no file arguments launches the PySide6 desktop window cleanly on Windows.
- [x] Users can open a PDF via the Open action or by dragging and dropping a `.pdf` file onto the window, displaying the current page in side-by-side **Original** and **Enhanced** panes.
- [x] Zooming and panning in either preview pane stays synchronized with the other pane, and Fit-to-Page and Fit-to-Width controls work reliably.
- [x] Page navigation controls (Previous, Next, direct page number input, total page count) allow spot-checking any page in a multi-page PDF.
- [x] Changing any preset, slider (**Page Lightness**, **Text Darkness**, **Shadow Flattening** strength), or toggle (**Flatten Shadows**, **Color / Grayscale**) updates the Enhanced preview asynchronously on a worker thread with debouncing so the UI never freezes.
- [x] Offscreen `pytest-qt` integration tests verify file opening, page navigation, preset/slider interactions, and asynchronous preview updates, with `ruff` and `mypy` passing.
