# ADR-0002: Parallel Self-Contained MRC and Resolution PDF Compression

## Status

Accepted

## Context

[ADR-0001](0001-mrc-in-place-enhancement-and-codec-preservation.md) introduced codec-preserving in-place enhancement for PDFs that were *already* in Mixed Raster Content (MRC) format. However, users also need a dedicated, standalone compression workflow parallel to enhancement that:

1. Compresses flat scanned PDFs into genuine MRC format from scratch so file size shrinks drastically while text edges remain razor-sharp at high resolution.
2. Compresses existing MRC PDFs further by downsampling and re-encoding bloated continuous-tone foreground/background layers while keeping 1-bit JBIG2/CCITT masks intact.
3. Supports resolution/downsampling compression with explicit target DPIs and codecs.
4. Preserves native vector text on born-digital pages and all embedded/OCR text layers, bookmarks/TOC, hyperlinks, metadata, page dimensions, and rotations—without requiring external binaries such as `jbig2enc` or Ghostscript.

## Decision

### 1. Parallel Entry Points
- **Python API:** `compress_pdf(input_path, output_path, options)` returning `CompressionStats` alongside `enhance_pdf()`, implemented in `src/dark_pdf/compressor.py` with core MRC segmentation/encoding in `src/dark_pdf/mrc.py`.
- **CLI:** Backwards-compatible `dark-pdf compress <input> [options]` subcommand while keeping `dark-pdf <input>` (enhance) and no-arg GUI launch unchanged.
- **Desktop GUI:** Tabbed `Enhance | Compress` left sidebar in `MainWindow` sharing the toolbar and side-by-side preview pane (`Original | Compressed` with live WYSIWYG round-trip preview, exact KB / `%` savings, and an optional **Show MRC Text Mask** inspection overlay).

### 2. Automatic Per-Page Classification & Size Guard
Each page within `page_range` is classified by `classify_page(doc, page)`:
- **Born-digital vector (`"vector"`):** Copied verbatim via `insert_pdf`; vector text and paths remain untouched while embedded raster images exceeding the target DPI are downsampled and re-encoded (preserving `/SMask` transparency).
- **Existing MRC (`"mrc"`):** Under `strategy="mrc"`, copied verbatim via `insert_pdf` with 1-bit `/Mask`/`/SMask` streams untouched while non-mask foreground/background streams are downsampled to `layer_dpi` and re-encoded. Under `strategy="resolution"`, flattened and re-encoded at the requested DPI.
- **Flat raster scan (`"flat_raster"`):** Under `strategy="mrc"`, segmented into **2-layer MRC** (low-res background + high-res 1-bit solid-ink `/ImageMask` stencil for uniform monochrome ink or Grayscale mode), **3-layer MRC** (low-res color foreground + 1-bit `/Mask` + low-res background for colored ink), or **single-layer continuous-tone fallback** on photo/cover-dominated pages.
- **Never-inflate guard:** Any page whose compressed payload is larger than its source page is kept verbatim from the original document (except when the user explicitly checks **Grayscale** on a colored page).

### 3. Self-Contained MRC Segmentation & Codecs
- **Segmentation:** Local Sauvola-style adaptive thresholding via fast OpenCV box filters, local-mean dark/inverted banner detection (keeping white-on-dark headers safely in the smooth background layer), connected-component & stroke-thickness filtering (excluding photos/halftones from the 1-bit mask), and normalized area-weighted downsampling + low-res inpainting for halo-free background construction (with light paper-grain smoothing and flat-background collapsing without shifting page tone).
- **1-bit mask codec:** Compares lossless single-strip CCITT Group 4 (`/CCITTFaxDecode` via Pillow `libtiff`, `RowsPerStrip = height`) against 1-bit `/FlateDecode` and stores the smaller stream, with a private `_encode_jbig2_mask` hook for optional future external JBIG2 support.
- **Continuous-tone layer codec:** Compares OpenJPEG `/JPXDecode` against optimized JPEG `/DCTDecode` (and `/FlateDecode` for tiny uniform backgrounds) and stores the smallest stream, with a `universal_jpeg` toggle to force `/DCTDecode` for legacy viewers.
- **Document-level optimization:** Runs `subset_fonts()` and saves with `garbage=4`, `deflate=True`, `deflate_images=True`, and `deflate_fonts=True` via atomic temp-file replacement.

## Consequences

- **Zero external binaries:** Works immediately in standard `uv` environments and future standalone Windows `.exe` bundles.
- **Sharp text at small sizes:** Flat 300 DPI text scans compress dramatically into 2-layer or 3-layer MRC while keeping crisp 300 DPI letter edges, and existing MRC books shrink further without touching their JBIG2 masks.
- **Full document fidelity:** Embedded/OCR text layers, bookmarks/TOC, hyperlinks, metadata, page dimensions, and rotations survive compression intact.
