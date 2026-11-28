# Session Summary — 2026-11-28

This document summarizes the engineering work, key investigations, decisions, and verified outcomes from the `dark-pdf` development session culminating in codec-preserving Mixed Raster Content (MRC) enhancement and multi-process performance optimization.

## 1. Starting Point & Earlier Milestones (Committed)

Prior commits established the full v1 `dark-pdf` application (`410da9a`, `b8a3f04`, `4df1c26`):

- **Core enhancement engine (`src/dark_pdf/enhancer.py`):** Perceptual white-point / black-point luminance adjustment, uneven-lighting shadow flattening (22% elliptical dilation normalized to the 90th-percentile background), grayscale mode, and named presets.
- **PDF export pipeline (`src/dark_pdf/pipeline.py`):** Lossless preservation of selectable OCR text (batched via `TextWriter` + `garbage=1` to avoid XRef explosion), bookmarks/TOC, hyperlinks, page rotations (`0/90/180/270`), mixed page sizes, encryption handling, and periodic `pymupdf.TOOLS.store_shrink(100)` calls to prevent MuPDF C-store memory leaks across consecutive exports.
- **Desktop GUI & CLI (`src/dark_pdf/gui/`, `src/dark_pdf/cli.py`):** Side-by-side live preview, synced zoom/fit controls, persistent `QSettings`, keyboard shortcuts, Original DPI detection (`72–600 DPI`), compression modes (`match`, `high`, `balanced`, `compact`, `gray4`, `bw1`), auto-grayscale for monochrome pages, and live per-page KB estimates.

## 2. MRC Discovery & Investigation

Testing on a real-world 480-page scanned book (`data/book.pdf`, 28.15 MB, Internet Archive MRC format) uncovered three interconnected issues:

1. **Multi-layer DPI and size misreporting:** Each MRC page stacks a low-resolution background (`854 × 1419`, 100 DPI, ~3 KB `/JPXDecode`), a high-resolution foreground (`2561 × 4255`, 300 DPI, ~39 KB `/JPXDecode`), and a 1-bit `/JBIG2Decode` stencil mask (`5.54 MB` across 476 pages) plus `/FlateDecode` OCR text (`2.24 MB`). Inspecting only the first image XObject reported `100 DPI, 3 KB` instead of `300 DPI` and the combined layer + mask byte size.
2. **Full-page re-rasterization bloat:** Flattening MRC pages destroyed JBIG2 symbol-dictionary compression and raised edge entropy, expanding a 28.15 MB PDF to 76–87 MB (even 47 MB at 4-level grayscale).
3. **JPEG vs. JPEG2000 codec bloat on in-place updates:** Initial in-place MRC enhancement preserved JBIG2 masks and OCR streams verbatim, but re-encoded 10.9-MP `/JPXDecode` layers as `/DCTDecode` (JPEG), inflating the 955 continuous-tone layers from 19.94 MB → 111.06 MB (119.38 MB total).

### Architectural Decision

All findings and strategy choices were documented in [ADR-0001](adr/0001-mrc-in-place-enhancement-and-codec-preservation.md):

- **Multi-layer inspection:** `detect_page_original_dpi()` takes the maximum effective DPI across dominant layers; `detect_page_original_image_bytes()` sums all unique dominant image xrefs and their referenced `/Mask` / `/SMask` xrefs.
- **Automatic per-page dispatch:** MRC pages automatically use in-place layer enhancement when `dpi=original` and `compression in ("match", "high", "balanced", "compact")`, leaving `/Mask`, `/SMask`, `/JBIG2Decode` + `/JBIG2Globals`, `/CCITTFaxDecode`, OCR text, TOC, links, rotations, and PDF metadata untouched. Non-MRC pages, numeric DPI overrides, and `gray4`/`bw1` modes continue using the standard render-and-enhance pipeline.
- **Codec preservation:** `/JPXDecode` layers re-encode via Pillow OpenJPEG (`quality_mode="rates"`), `/FlateDecode` compares zlib vs. JPEG and keeps the smaller stream, and `/DCTDecode` matches the original layer byte budget (`Q50–Q88`). Stale `/DecodeParms` and `/Decode` arrays are cleared on updated XObjects, and mask xrefs (`bpc == 1`, `/Mask`, `/SMask`) are never re-encoded.

**Result after ADR-0001 implementation:** Output size dropped from **119.38 MB** down to **28.32 MB** (`1.006×` of the 28.15 MB original) while preserving crisp text and untouched masks.

## 3. Performance Profiling & Optimization

With size and quality solved, single-process MRC export still took **~1,234 ms/page** (~10 minutes for 480 pages). Profiling on `data/book.pdf` identified three root causes and led to a 3-part optimization (detailed in [mrc-performance-optimization.md](mrc-performance-optimization.md)):

1. **Metadata-only MRC detection (`is_mrc_page`):** Replaced `page.get_image_info()` (which triggered full 10.9-MP JP2 decoding at ~425 ms/page) with `page.get_images(full=True)` + `doc.xref_get_key(xref, "Mask")` (< 1 ms/page).
2. **Single-pass 1-channel grayscale LUT path:** Added `_build_srgb_gray_lut()`, `enhance_gray_image()`, and `encode_mrc_gray_layer()` to avoid 4 redundant 10.9-MP RGB/BGR/LAB color conversions when `grayscale=True` and `flatten_shadows=False`.
3. **Bounded multi-process MRC export:** Added `_process_mrc_stream_worker()` and a chunked `ProcessPoolExecutor` (`min(8, os.cpu_count())` workers, `chunk_limit = worker_count * 2`) in `enhance_pdf()` to bypass OpenJPEG's Python GIL contention while keeping all PyMuPDF calls serialized on the main thread and memory flat.

## 4. Verification & Final Results

### Automated Checks
- `pytest -v`: **44 passed** (including new unit/integration tests for MRC detection, untouched mask preservation, `/JPXDecode` & `/FlateDecode` codec preservation, and size bounds in `tests/test_compression.py`).
- `ruff check .` & `ruff format --check .`: **0 issues** across 29 files.
- `mypy src tests`: **0 issues** in strict mode across 16 source files.

### Full 480-Page End-to-End Test (`data/book.pdf`)
Settings: `lightness=0%`, `darkness=100%`, `flatten_shadows=off`, `grayscale=on`, `dpi=original`, `compression=match`, `auto_grayscale=on`.

| Metric | Before Optimization | After Optimization |
| --- | --- | --- |
| Wall time (480 pages) | ~592 s (~9.9 min, ~1,234 ms/page) | **124.48 s** (~2.1 min, **259 ms/page**, **~4.8× faster**) |
| Output file size | 28.32 MB (`28,315,440` B) | **28.32 MB** (`28,321,129` B, **1.006×** of 28.15 MB original) |
| Peak RSS (32-page benchmark) | — | **66 → 78 MB** (flat, bounded) |
| OCR text & structure | Preserved | **Exact match** on all sampled pages; 480/480 pages valid |
| Visual diff vs. single-process ref | — | Mean abs diff **0.26–0.92 / 255** across sampled pages |

## 5. Files Modified / Added

- `docs/adr/0001-mrc-in-place-enhancement-and-codec-preservation.md`
- `docs/mrc-performance-optimization.md`
- `docs/session-summary-2026-11-28.md`
- `src/dark_pdf/__init__.py`
- `src/dark_pdf/compression.py`
- `src/dark_pdf/enhancer.py`
- `src/dark_pdf/pipeline.py`
- `src/dark_pdf/gui/main_window.py`
- `src/dark_pdf/gui/workers.py`
- `tests/test_compression.py`
