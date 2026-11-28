# 06: Settings persistence & keyboard shortcuts

**What to build:** Complete v1 usability polish by persisting user preferences across sessions (window geometry, last-opened folder, and last-used enhancement and DPI settings) via native Windows `QSettings`, wiring standard keyboard shortcuts (`Ctrl+O`, `Ctrl+S`, `Left`/`Right`, `Ctrl+0`), and verifying the complete GUI and CLI workflows end-to-end.

**Blocked by:** 05: GUI export flow, DPI, page range, password prompt & cancellation

**Status:** resolved

- [x] Closing and reopening the desktop app restores window size/geometry, last-opened directory, and last-used enhancement sliders, toggles, preset, and DPI selection via `QSettings` (isolated cleanly during tests so tests never pollute real user settings).
- [x] Standard keyboard shortcuts work consistently: `Ctrl+O` (open PDF), `Ctrl+S` (export PDF), `Left`/`Right` (previous/next page when not typing in a text input), and `Ctrl+0` (fit preview to view).
- [x] Full test suite (`pytest`), linting/formatting (`ruff`), and strict type checking (`mypy`) pass across the entire codebase with zero warnings or errors.
