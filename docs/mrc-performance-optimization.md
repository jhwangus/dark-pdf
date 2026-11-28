# MRC Export Performance Optimization Report

This document details the profiling findings, root-cause bottlenecks, implemented optimizations, and measured before/after benchmarks for in-place Mixed Raster Content (MRC) PDF enhancement in `dark-pdf`.

## 1. Problem Statement

After implementing codec-preserving in-place MRC enhancement ([ADR-0001](adr/0001-mrc-in-place-enhancement-and-codec-preservation.md)), exporting a 480-page Internet Archive MRC book (`data/book.pdf`, 28.15 MB) preserved compact file size (28.32 MB) and untouched 1-bit `/JBIG2Decode` masks, but ran at **~1,234 ms/page** (~9.9 minutes for the full 480-page document).

Each MRC page in `data/book.pdf` contains two continuous-tone `/JPXDecode` (JPEG2000) layers and one 1-bit mask:

- **Foreground layer:** `2561 × 4255` (10.9 megapixels, ~39 KB `/JPXDecode`) with a 1-bit `/JBIG2Decode` `/Mask`
- **Background layer:** `854 × 1419` (1.2 megapixels, ~3 KB `/JPXDecode`)

## 2. Profiling Root-Cause Analysis

Timing each stage of a single MRC page revealed three distinct bottlenecks accounting for nearly the entire 1,234 ms/page runtime:

| Stage | Baseline Cost | Root Cause |
| --- | --- | --- |
| MRC page detection (`is_mrc_page`) | **~425 ms/page** | Calling `page.get_image_info(xrefs=True)` (and `page.get_image_rects(xref)`) forces MuPDF to decode every image stream on the page—decoding the 10.9-MP JP2 foreground just to read its dimensions and mask metadata. |
| Color-space conversions in grayscale enhancement | **~120–160 ms/page** | Decoding a 10.9-MP JP2 to 3-channel RGB, converting RGB → BGR → CIE LAB, applying tone curves to `L*`, converting back to 3-channel grayscale RGB, and converting again to 1-channel `"L"` before JPEG2000 encoding performed 4 redundant 10.9-MP conversions whenever `grayscale=True` and `flatten_shadows=False`. |
| Single-threaded OpenJPEG decode + encode (GIL-bound) | **~650 ms/page** | Pillow's OpenJPEG (`JPEG2000`) decode and encode dominate remaining CPU time and hold the Python GIL during part of execution (`ThreadPoolExecutor(8)` only reached `~564 ms/page`), preventing linear scaling across CPU cores with threads alone. |

## 3. Implemented Optimizations

### Optimization 1: Metadata-Only MRC Detection (`< 1 ms/page`)

- **File:** `src/dark_pdf/pipeline.py` (`is_mrc_page`)
- **Change:** Replaced `page.get_image_info(xrefs=True)` with `page.get_images(full=True)` combined with `doc.xref_get_key(xref, "Mask")` / `doc.xref_get_key(xref, "SMask")` and stream metadata lookups.
- **Effect:** Eliminated ~425 ms/page of wasted JP2 decoding; detection now runs in **~0.37 ms/page** without touching pixel data.

### Optimization 2: Single-Pass 1-Channel Grayscale LUT Path

- **Files:** `src/dark_pdf/enhancer.py` (`_build_srgb_gray_lut`, `enhance_gray_image`), `src/dark_pdf/compression.py` (`encode_mrc_gray_layer`), `src/dark_pdf/__init__.py`
- **Change:**
  - Built a 256-entry lookup table (`_build_srgb_gray_lut`) that maps sRGB grayscale values `[0..255]` through the exact OpenCV `RGB → LAB → L* tone curve → Gray` pipeline once per enhancement call, producing bit-equivalent tone mapping to `enhance_page_image`.
  - When `grayscale=True` and `flatten_shadows=False`, MRC layers decode directly to 1-channel `"L"` grayscale, apply the 256-byte LUT via `cv2.LUT` in a single pass, and encode directly as 1-channel `/DeviceGray` via `encode_mrc_gray_layer()`.
  - Also fast-pathed `enhance_page_image()` to use the same LUT when `grayscale=True` and `flatten_shadows=False`.
- **Effect:** Eliminates 4 redundant 10.9-MP 3-channel allocations and color conversions per foreground layer, cutting per-layer enhancement memory and CPU cost substantially.

### Optimization 3: Bounded Multi-Process MRC Export Pipeline

- **File:** `src/dark_pdf/pipeline.py` (`_process_mrc_stream_worker`, `_collect_mrc_page_layers`, `_apply_mrc_layer_update`, `enhance_pdf`)
- **Change:**
  - Extracted a top-level, picklable worker function `_process_mrc_stream_worker()` (Windows `spawn`-safe) that receives raw compressed layer bytes and enhancement/compression settings, performs Pillow decode → enhance → encode in an isolated worker process, and returns the encoded stream bytes and metadata.
  - Inside `enhance_pdf()`, exports with `>= 4` MRC pages automatically spin up a bounded `ProcessPoolExecutor` with `min(8, os.cpu_count())` workers and submit MRC pages in chunks of `worker_count * 2` pages.
  - **Thread/process safety & memory bounds:**
    - All PyMuPDF (`pymupdf`) reads and XObject stream writes remain strictly serialized on the main thread (MuPDF documents are not thread- or process-safe).
    - Because chunk size is bounded to `worker_count * 2` pages and each compressed JP2 stream is only ~3–40 KB, IPC overhead is negligible and process memory remains flat regardless of document length.
    - Cancellation callbacks are checked between chunks, and `pymupdf.TOOLS.store_shrink(100)` continues to reclaim MuPDF's C cache periodically and on exit.
    - Small jobs (`< 4` MRC pages) stay in-process to avoid worker startup overhead.

## 4. Benchmark Results (`data/book.pdf`)

Tested on Windows 11 (CPython 3.14.3, Pillow 13.0.0 with OpenJPEG, PyMuPDF 2.2) using `lightness=0%`, `darkness=100%`, `flatten_shadows=off`, `grayscale=on`, `dpi=original`, `compression=match`, `auto_grayscale=on`:

| Run | Scope | Elapsed Time | Per-Page Time | Speedup | Output Size | RSS |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline (single-process, pre-opt) | 480 pages (est. from profile) | ~592 s | ~1,234 ms/page | 1.0× | 28.32 MB | — |
| ThreadPool experiment (8 threads) | 16 pages | — | ~564 ms/page | 2.2× | — | — |
| **Optimized (ProcessPool, cold start)** | **32 pages (pp. 11–42)** | **11.04 s** | **345 ms/page** | **3.6×** | **1,508 → 1,655 KB (1.10×)** | **66 → 78 MB** |
| **Optimized (ProcessPool, full book)** | **480 pages (all)** | **124.48 s** | **259 ms/page** | **4.76×** | **28.15 → 28.32 MB (1.006×)** | **Flat** |

### Quality & Fidelity Parity

Comparing the full 480-page optimized output (`data/export_mrc_fast.pdf`) against both the source (`data/book.pdf`) and the single-process reference (`data/export_mrc_preserve.pdf`):

- **Pages:** 480 / 480 intact.
- **OCR selectable text:** 100% exact match across sampled pages (`1, 2, 11, 51, 151, 301, 480`).
- **MRC layer integrity:** Foreground (`2561 × 4255`) and background (`854 × 1419`) layers preserved as `/JPXDecode` + `/DeviceGray`; 1-bit `/JBIG2Decode` masks remain completely untouched.
- **Visual parity vs. single-process reference:** Mean absolute pixel difference of **0.26–0.92 / 255** across sampled pages (minor OpenJPEG 1-channel vs. 3-channel wavelet rounding only).

## 5. Future Optimization Opportunities (Not Yet Needed)

If further speedup beyond ~260 ms/page is desired in the future:

- **Skip enhancement on already-neutral background layers** when `page_lightness == 0` and `flatten_shadows == False` (the low-res background is only ~3 KB / ~15 ms, so savings would be modest, ~5–8%).
- **Hardware/SIMD JPEG2000 codecs** (e.g., `glymur`/OpenJPEG multithreaded HTJ2K or Grok) if OpenJPEG single-layer decode latency becomes a bottleneck on ultra-high-DPI (> 600 DPI) color scans.
