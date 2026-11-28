# ADR-0001: Per-Page MRC In-Place Enhancement and Codec Preservation

## Status

Accepted

## Context

Many real-world scanned book PDFs (notably Internet Archive, ABBYY FineReader, Acrobat ClearScan, and LuraTech outputs) use **Mixed Raster Content (MRC)** rather than a single flat raster scan per page. Each MRC page stacks multiple image layers:

- A low-resolution background layer (e.g., 100 DPI, ~3 KB `/JPXDecode`) for paper tone.
- A foreground layer (e.g., 300 DPI, ~39 KB `/JPXDecode`) for ink color.
- A high-resolution 1-bit stencil mask (`/Mask` or `/SMask`, typically 300–600 DPI `/JBIG2Decode` or `/CCITTFaxDecode`) that defines every letter edge using symbol-dictionary or run-length compression.

### Measured Findings (480-page Internet Archive MRC PDF: 27.7 MB)

1. **Multi-layer DPI and size reporting:** Inspecting only the first full-page image picked the 100 DPI, 3 KB background layer and ignored the 300 DPI foreground (`39 KB`) and mask (`~10–15 KB`), causing the UI to report `Original (100 DPI, 3 KB)` and exports to downsample to 100 DPI.
2. **Full-page re-rasterization bloat:** Flattening MRC pages into a single raster image destroys JBIG2 symbol-dictionary compression and raises edge entropy, inflating file size ~3–4× even at 1-bit PNG.
3. **Codec mismatch on in-place updates:** Replacing 10.9-megapixel (`2561 × 4255`) `/JPXDecode` (JPEG2000) MRC layers with `/DCTDecode` (standard JPEG) preserved the JBIG2 masks (`5.54 MB → 5.54 MB`) and OCR text streams (`2.24 MB → 2.24 MB`) verbatim, but inflated the 955 continuous-tone layers from **19.94 MB → 111.06 MB** (`27.7 MB → 118.9 MB` total), because standard JPEG has a ~200 KB floor at 10.9 MP even at Q50. Re-encoding those layers with OpenJPEG `/JPXDecode` matched the original byte budget (`39.8 KB → 39.6 KB` and `3.08 KB → 3.09 KB`) with deep black ink (`0`) and pure white paper (`255`).

## Decision

### 1. Multi-layer DPI and page-size detection

- `detect_page_original_dpi(page)` evaluates all dominant image layers (covering ≥ 15% of page area) and reports the **maximum** effective DPI (clamped to `72–600 DPI`).
- `detect_page_original_image_bytes(doc, page)` sums `xref_stream_raw` lengths across all unique dominant image xrefs **and** their referenced `/Mask` / `/SMask` xrefs.

### 2. Automatic per-page strategy dispatch

Each enhanced page independently selects the best processing path:

- **In-Place MRC Layer Enhancement** — used automatically when `is_mrc_page(doc, page)` is `True` (a dominant raster image carries an image xref `/Mask` or `/SMask`, not a color-key array), `options.dpi is None` (`Original DPI`), and `options.compression in ("match", "high", "balanced", "compact")`.
  - Copies the page verbatim into `out_doc` via `insert_pdf`, leaving all mask layers (`/Mask`, `/SMask`, `/JBIG2Decode` + `/JBIG2Globals`, `/CCITTFaxDecode`), OCR text layers, bookmarks/TOC, hyperlinks, rotations, `/Interpolate`, `/OC`, and `/StructParent` completely untouched.
  - Enhances only non-mask, non-1-bit foreground and background image xrefs in-place (disabling `flatten_shadows` on masked foreground ink layers while keeping it active on unmasked background layers).
- **Standard Render-and-Enhance Pipeline** — used for all non-MRC pages (single-layer scans and born-digital vector pages), and for MRC pages whenever the user explicitly chooses a numeric DPI (`72–300`) or quantized monochrome compression (`gray4` / `bw1`).

### 3. Codec-preserving MRC stream encoding

When updating an MRC layer xref in-place, preserve the layer's original compression codec:

- **`/JPXDecode`** → re-encode as JPEG2000 (`/JPXDecode`) via Pillow OpenJPEG (`quality_mode="rates"` targeting `1.0×` for `match`, `1.4×` for `high`, `0.85×` for `balanced`, `0.60×` for `compact`, with `dB` fallback if original size is unknown).
- **`/FlateDecode`** → compress raw pixels with `zlib` (`/FlateDecode`) and compare against JPEG (`/DCTDecode`), storing whichever is smaller.
- **`/DCTDecode` (and other codecs)** → re-encode as JPEG (`/DCTDecode`), matching the original layer's byte budget in `match` mode (`Q50–Q88`).

Update only stream-dependent XObject keys (`/Filter`, `/ColorSpace`, `/BitsPerComponent`, `/Width`, `/Height`) and clear stale `/DecodeParms` and `/Decode` arrays so all PDF viewers render the updated stream accurately. Never modify xrefs referenced as `/Mask` or `/SMask` (including 8-bit soft masks).

## Consequences

- **File size:** MRC books retain ~`0.7×–1.0×` of their original file size at native 300–600 DPI sharpness instead of bloating 3–4×.
- **Compatibility:** Preserving original codecs and clearing stale decode parameters ensures valid PDF streams across Adobe Acrobat, Chrome/Edge, Preview, and MuPDF.
- **Mixed documents:** Because dispatch is per page, hybrid PDFs containing regular JPEG covers, MRC body pages, and vector pages automatically use the optimal path on every page.
- **Dependency note:** `/JPXDecode` re-encoding relies on Pillow's OpenJPEG codec (`features.check("jpg_2000")`), gracefully falling back to `/DCTDecode` if OpenJPEG is unavailable in a given environment.
