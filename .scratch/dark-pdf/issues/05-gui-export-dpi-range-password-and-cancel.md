# 05: GUI export flow, DPI, page range, password prompt & cancellation

**What to build:** Connect the full document-fidelity export pipeline to the PySide6 desktop window: add a Save As export workflow defaulting to `<original_name>_enhanced.pdf` in the source folder (never overwriting the original by default), an export DPI selector (`150 / 200 / 300 DPI`), an optional page-range input with validation feedback, a password dialog when opening encrypted PDFs, and non-blocking background export with a live progress bar, Cancel button, and clear success/error reporting.

**Blocked by:** 03: Selectable text layer, document fidelity, page ranges & encryption, 04: PySide6 desktop window with live side-by-side preview

**Status:** resolved

- [x] Triggering Export opens a Save As dialog pre-filled with `<original_name>_enhanced.pdf` in the source PDF's directory and prevents silent overwriting of the open input file.
- [x] Export controls expose the DPI selector (`150 DPI – Smaller`, `200 DPI – Balanced` default, `300 DPI – Print Quality`) and an optional page-range input (enhancing only selected pages while keeping all pages in the output PDF), displaying a clear error message if the page range is invalid.
- [x] Opening a password-protected PDF prompts the user with a password dialog; entering the right password loads the preview and enables unlocked export, while canceling or entering a wrong password is handled gracefully.
- [x] Exporting runs on a background worker thread with a live per-page progress indicator and a working Cancel button that aborts cleanly without leaving a partial file behind.
- [x] Offscreen `pytest-qt` integration tests verify Save As export, DPI and page-range propagation, encrypted PDF password prompting, and export cancellation, with `ruff` and `mypy` passing.
