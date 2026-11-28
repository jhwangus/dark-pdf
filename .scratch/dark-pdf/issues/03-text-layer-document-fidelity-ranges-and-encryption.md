# 03: Selectable text layer, document fidelity, page ranges & encryption

**What to build:** Upgrade the PDF export pipeline so exported PDFs remain first-class searchable, navigable documents: preserve existing selectable text as an aligned invisible text layer over each enhanced page, preserve bookmarks/TOC, hyperlinks, document metadata, and mixed page sizes/rotations, compress enhanced pages with quality-88 JPEG (falling back to lossless only if smaller), support optional page-range filtering that keeps excluded pages untouched in the full exported PDF, and support unlocking password-protected PDFs.

**Blocked by:** 01: Project scaffolding & end-to-end basic PDF enhancement (CLI + core)

**Status:** resolved

- [x] Existing selectable text from the source PDF remains extractable and searchable at matching positions in the exported PDF without double-rendering visible text.
- [x] Source PDF bookmarks (table of contents), internal/external hyperlinks, document metadata, page dimensions, and page rotations (0°, 90°, 180°, 270°) are preserved in the exported PDF.
- [x] Enhanced page images are stored with quality-88 JPEG compression, falling back to lossless compression only when lossless yields a smaller encoded size.
- [x] Providing a page-range expression (e.g., `2-4, 7`) enhances only the specified 1-based pages while retaining all other pages untouched in the exported PDF, and invalid page ranges raise a clear validation error.
- [x] Opening an encrypted PDF with the correct password succeeds and exports an unlocked PDF; an incorrect or missing password raises a distinct, actionable authentication error.
- [x] Export supports streaming page-by-page progress reporting and clean cancellation that aborts promptly and removes any temporary output file.
- [x] All document-fidelity, page-range, compression, encryption, and cancellation behaviors are covered by automated end-to-end tests with `pytest`, `ruff`, and `mypy` passing.
