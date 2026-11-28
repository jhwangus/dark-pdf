# Dark PDF — Desktop PDF Contrast & Lightness Enhancer

Status: ready-for-agent

## Problem Statement

Scanned documents, photographed book pages, and low-contrast digital PDFs often have gray, yellowed, or unevenly shadowed backgrounds paired with faint, washed-out ink. Reading them on screen strains the eyes, and printing them wastes toner and produces muddy pages. Existing tools either require complex photo-editing workflows page by page, silently strip out selectable text and bookmarks, destroy colored highlights and figures by forcing monochrome output, or lack a live visual preview to tune readability before exporting.

## Solution

A lightweight Windows desktop application (`dark-pdf`) that lets a user open a PDF file, compare any page side-by-side in a live **Original | Enhanced** preview, adjust intuitive lightness and darkness controls (or pick a quick preset), and save a clean, readable copy. The enhancement whitens dull or shadowed backgrounds and darkens faint text while preserving colors by default (with an optional Grayscale mode), keeping existing selectable text, bookmarks, hyperlinks, metadata, page sizes, and rotations intact, and leaving the original file untouched. The same decoupled processing engine is also accessible from a thin CLI for scripting and testing.

## User Stories

1. As a Windows user, I want to launch the application with a single command and see a clean desktop window, so that I can immediately start improving a PDF without remembering command-line flags.
2. As a reader, I want to open a PDF file via a standard file dialog or by dragging and dropping it onto the window, so that loading a document feels effortless.
3. As a reader with a protected document, I want the app to prompt me for the PDF password when opening an encrypted file, so that I can still enhance documents I have permission to view.
4. As a reader, I want to see the original page and enhanced page side-by-side at the same time, so that I can immediately judge whether the text is sharper and the background is cleaner.
5. As a reader inspecting fine print, I want zoom and pan to stay synchronized between the Original and Enhanced panes, so that I can compare the exact same paragraph or diagram closely.
6. As a reader, I want fit-to-width and fit-to-page preview controls, so that I can quickly inspect either overall page balance or small text legibility.
7. As a reader of multi-page PDFs, I want page navigation controls to jump to any page in the document, so that I can spot-check tricky pages (like faint tables or colored figures) before exporting.
8. As a user tuning a document, I want a **Page Lightness** slider that pushes gray or yellowed paper backgrounds toward pure white, so that pages look clean on screen and save ink when printed.
9. As a user with faint scans, I want a **Text Darkness** slider that deepens light gray or washed-out ink strokes, so that text becomes crisp and easy to read.
10. As a user with book scans or phone-camera PDFs, I want a **Flatten Shadows / Uneven Lighting** toggle with a strength slider, so that dark spine gutters and uneven lighting gradients disappear without washing out the bright side of the page.
11. As a user reading documents with colored highlights, charts, or diagrams, I want color to be preserved by default while only lightness/contrast is adjusted, so that colored information is never lost.
12. As a user reading black-and-white text scans, I want a **Grayscale** mode toggle, so that color speckles and paper tint are completely removed for crisp monochrome text.
13. As a user who wants fast results, I want three quick presets (*Gentle*, *Standard Scan*, *High Contrast*) that update the sliders as a starting point, so that I rarely have to tune from scratch.
14. As a user adjusting sliders, I want the preview to update smoothly in the background without freezing the window, so that tuning feels responsive even on high-resolution scans.
15. As a reader who searches and copies quotes from PDFs, I want any existing selectable text layer to remain selectable and searchable in the exported PDF, so that enhancing visuals never ruins text search or copy-paste.
16. As a reader of long textbooks or reports, I want existing bookmarks (table of contents), hyperlinks, and document metadata to be preserved in the exported PDF, so that navigation continues to work as before.
17. As a reader of PDFs with mixed portrait/landscape or rotated pages, I want every page to preserve its original size and orientation in the exported PDF, so that nothing ends up sideways or cropped.
18. As a user processing a document with dark front/back covers, I want to enter an optional page range (such as `2-49`) so that only those pages are enhanced while all other pages remain untouched in the full exported document.
19. As a user balancing sharpness against disk space, I want to choose the export resolution (`150 DPI – Smaller`, `200 DPI – Balanced` by default, or `300 DPI – Print Quality`), so that I can optimize for screen reading or high-resolution printing.
20. As a user exporting large documents, I want exported pages to use sensible compression so that file sizes stay reasonable without introducing distracting artifacts around text.
21. As a cautious user, I want exporting to open a Save As dialog defaulting to `<original_name>_enhanced.pdf` in the source folder, so that I never accidentally overwrite my original file.
22. As a user exporting a long 300-page PDF, I want a live progress bar and a Cancel button during export, so that I know how far along it is and can abort cleanly without leaving a corrupt half-written file on disk.
23. As a returning user, I want the app to remember my window size, last-opened folder, and last-used enhancement and DPI settings between sessions, so that I don't have to reconfigure my preferences every time.
24. As a keyboard-focused user, I want standard shortcuts (`Ctrl+O` to open, `Ctrl+S` to export, `Left`/`Right` to step through pages, `Ctrl+0` to fit view), so that routine actions are fast.
25. As a developer or power user, I want to invoke the same enhancement engine from the command line with explicit input, output, and enhancement options, so that I can script or verify conversions without opening the GUI.

## Implementation Decisions

- **Language & Environment:** Python 3.10+ desktop application managed with `uv`, adhering to `mypy` strict static typing, `ruff` linting and formatting, and Google-style docstrings.
- **Decoupled Architecture:** Separate the project into three clear layers with minimal coupling:
  - **Image Enhancement Module:** Pure array/image transformation operating on perceptual lightness (LAB / luminance channel) so hue and saturation remain intact in Color mode, with Grayscale conversion when requested. Supports white-point background whitening (**Page Lightness**), ink/midtone darkening (**Text Darkness**), and optional local illumination normalization (**Flatten Shadows / Uneven Lighting** via large-kernel background estimation and division). Exposes immutable configuration and named presets (*Gentle*, *Standard Scan*, *High Contrast*).
  - **PDF Pipeline Module:** Handles opening documents (including password authentication), rendering preview frames at fast interactive resolution, parsing page-range expressions, and streaming page-by-page export at the selected DPI (default 200 DPI; options 150 / 200 / 300 DPI). Uses a consistent **render-and-enhance + invisible selectable text layer** strategy so visual output matches the preview reliably across both scanned and born-digital PDFs. Copies bookmarks/TOC, hyperlinks, document metadata, and exact page dimensions/rotations. Leaves pages outside an optional page range completely untouched in the output document. Encodes enhanced page images with high-quality JPEG (quality 88), falling back to lossless compression only when lossless produces a smaller byte payload. Writes output safely via a temporary file in the target directory and atomic replace, cleaning up cleanly on cancellation or failure.
  - **Desktop UI & Entry Point Module:** Built with PySide6 (Qt 6) for native Windows appearance, crisp high-DPI preview rendering, drag-and-drop, background worker threads for debounced preview rendering and cancellable export, and native settings persistence via `QSettings`. The single command entry point launches the GUI when called with no file arguments and runs the thin CLI wrapper when invoked with CLI arguments.
- **Encrypted Output Behavior:** Password-protected PDFs prompt for the user's password on open and are exported unlocked.
- **Single-Document Focus (v1):** One PDF open at a time with document-wide enhancement settings, keeping the processing engine stateless and ready for future batch-folder extensions.

## Testing Decisions

- **What makes a good test:** Tests verify observable, external behavior rather than private helpers or internal pixel-math implementation details. Assertions check measurable user-facing outcomes: background brightness increases toward white, dark text ink becomes darker, colored regions retain chroma in Color mode and lose chroma in Grayscale mode, uneven shadows flatten, selectable text/TOC/links/rotations survive export, excluded pages remain untouched, cancellation cleans up temporary files, and GUI actions reflect properly in visible widget state.
- **Testing Seams:**
  1. **Core PDF Pipeline & CLI Seam (primary):** Generate lightweight synthetic PDFs programmatically during tests (gray/yellowed scan backgrounds, simulated uneven shadow gradients, colored highlights/shapes, embedded text layers, bookmarks, hyperlinks, rotated/mixed-size pages, and password-protected PDFs). Exercise the public enhancement/export API and CLI directly against real files in temporary directories.
  2. **Desktop Window Integration Seam (PySide6 offscreen):** Run the real PySide6 main window headlessly in offscreen mode with `pytest-qt` to test opening files, switching presets and sliders, asynchronous preview rendering, page navigation, page-range and DPI selection, encrypted-PDF password prompting, export progress/cancellation, shortcuts, and `QSettings` persistence.
- **Prior Art:** Greenfield repository; establishing `pytest` (with `pytest-qt`) alongside `ruff` and `mypy` strict from the first ticket.

## Out of Scope

- Batch / multi-file or whole-folder processing (deferred past v1; engine stays decoupled to enable it later).
- Running full OCR to generate new text layers on image-only scans that have no existing text.
- Page cropping, border trimming, automatic deskewing/straightening, or manual page deletion/reordering.
- Per-page custom slider overrides (one set of settings applies to all enhanced pages in the document).
- Re-encrypting exported PDFs with a password.
- Standalone Windows `.exe` installer/packaging (PyInstaller/Nuitka deferred until after validating real-world PDF quality locally via `uv`).

## Further Notes

- Standalone `.exe` packaging is an explicit follow-up milestone once real-world testing confirms visual quality and performance.
- Preview rendering should run at a fast interactive resolution with light debouncing so dragging sliders feels immediate while full-resolution rendering is reserved for export.
