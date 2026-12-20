# Dark PDF

A Windows desktop (PySide6) and CLI tool for lightening dark or yellowed PDF page backgrounds, darkening faint text, compressing PDFs, and converting flat scanned PDFs into Mixed Raster Content (MRC) layers.

All operations are **non-destructive** (source PDFs are never overwritten) and preserve embedded/OCR selectable text layers, bookmarks/TOC, hyperlinks, metadata, page dimensions, and rotations—with zero external binaries required (no Ghostscript or `jbig2enc`).

---

## Key Features

- **Background Cleanup & Text Darkening:** Whiten gray/yellowed scans, flatten uneven lighting/shadows, darken faint ink, and optionally convert to grayscale.
- **Self-Contained MRC Conversion:** Segments flat raster scans into crisp high-DPI 1-bit text masks (CCITT G4 / Flate) plus compact low-DPI background/foreground layers (JPEG2000 / JPEG).
- **In-Place Existing-MRC Handling:** Preserves existing 1-bit JBIG2/CCITT masks on already-MRC PDFs while enhancing or recompressing their continuous-tone layers.
- **Born-Digital Vector Preservation:** Keeps native vector text and graphics intact while optionally optimizing oversized embedded images.
- **Live Side-by-Side Desktop Preview & Batch Queue:** Compare Original vs. Enhanced/Compressed pages in real time, inspect estimated byte savings, toggle **Show MRC Text Mask**, and stage multiple books with custom per-book settings in the **Queue** tab.
- **Directory Inspection:** Classify mixed folders (`flat_raster`, `mrc`, `vector`) and recommend MRC, compression, enhancement, or skip for each PDF.

---

## Requirements & Installation

- **Python:** 3.11+
- **Dependencies:** `PySide6`, `PyMuPDF`, `OpenCV`, `Pillow`, `NumPy`

### Using `uv` (Recommended)

```powershell
# Clone and install into a local virtual environment
uv sync

# Run via the virtual environment
uv run dark-pdf --help
```

To make `dark-pdf` available from any directory on your machine:

```powershell
uv tool install --editable .
```

### Using `venv` + `pip`

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

---

## Desktop GUI

Launch the desktop app by running `dark-pdf` with no arguments:

```powershell
dark-pdf
```

- **Enhance Tab:** Named presets (`Light Cleanup`, `Standard Scan`, `High Contrast`, `Grayscale Print`), Page Lightness / Text Darkness / Shadow Strength sliders, resolution/compression controls, **Preserve first page (book cover)** (checked by default), and optional page ranges (`2-49, 110, 115-399`). Defaults to `<name>_enhanced.pdf`.
- **Compress Tab:**
  - **MRC** (default) or **Resolution / Downsample** strategy with `Smallest`, `Balanced`, `Sharpest`, and `Original` presets.
  - Optional **Background Cleanup & Text Darkening** panel (same engine as Enhance).
  - **MRC Settings:** Text Mask DPI, Background/Foreground DPI, **Show MRC Text Mask** overlay, and **Force MRC even if larger**.
  - **Preserve first page (book cover)** (checked by default) keeps page 1 untouched on multi-page PDFs.
  - Defaults Save As to `<name>_mrc.pdf` (MRC strategy) or `<name>_compressed.pdf` (Resolution strategy).
- **Queue Tab:** Stage multiple PDFs with their tuned Enhance or Compress settings via **Add to Queue** / **Update Queue** (no duplicates; double-click or click **Edit** to tweak any queued book), save/load queues as JSON, enforce an optional **"Discard if > 80% of original"** size guard, and execute sequentially with per-book/per-page progress and cancellation.
- **Shortcuts:** `Ctrl+O` (Open), `Ctrl+S` (Export/Compress), `Ctrl+0` (Fit Page), `Left` / `Right` (Previous/Next Page), drag-and-drop PDF onto the window.

---

## CLI Reference

### 1. Enhance a PDF (`dark-pdf <input>`)

Writes `<input>_enhanced.pdf` by default.

```powershell
# Standard scan cleanup at original DPI
dark-pdf scan.pdf --preset standard-scan

# Custom sliders, shadow flattening, specific/open-ended/skipped pages, discard if > 80% of input
dark-pdf scan.pdf --lightness 0.5 --darkness 0.6 --flatten-shadows --pages "-10, 20-49, 115-" --skip-pages "1, 25" --max-size-percent 80
```

### 2. Convert Non-MRC Scans to MRC (`dark-pdf mrc <input>`)

Writes `<input>_mrc.pdf` by default.

```powershell
# Convert flat raster scan to balanced MRC
dark-pdf mrc scan.pdf

# Clean up dark/yellowed paper and convert to MRC, skipping pages 1 and 10-12, discard if > 80%
dark-pdf mrc scan.pdf --enhance-preset standard-scan --skip-pages "1, 10-12" --max-size-percent 80

# Force MRC conversion on non-photo raster pages even if a page grows
dark-pdf mrc scan.pdf --preset original --force-mrc
```

### 3. Compress a PDF (`dark-pdf compress <input>`)

Writes `<input>_compressed.pdf` by default. Supports `--strategy mrc` (default) and `--strategy resolution`.

```powershell
# Balanced MRC compression, discarding output if larger than 80% of original
dark-pdf compress book.pdf --strategy mrc --preset balanced --max-size-percent 80

# Resolution downsampling with 1-bit B&W CCITT G4 codec
dark-pdf compress book.pdf --strategy resolution --dpi 150 --codec bw1 --discard-if-larger
```

### 4. Inspect PDFs (`dark-pdf inspect [path]`)

Samples up to 10 evenly spaced pages per PDF, classifies page types (`flat_raster`, `mrc`, `vector`), checks paper brightness, and recommends `MRC`, `COMPRESS`, or `SKIP`.

```powershell
# Inspect all PDFs in the current directory
dark-pdf inspect

# Inspect a specific directory recursively as JSON
dark-pdf inspect "D:\Books" --recursive --json
```

**Size-guard options (available on `enhance`, `mrc`, and `compress`):**
- `--discard-if-larger`: Discard the output PDF if its size is ≥ 100% of the input PDF.
- `--max-size-percent <PCT>`: Discard the output PDF if its size exceeds `<PCT>%` of the input PDF (e.g., `--max-size-percent 80`).

---

## Development & Testing

```powershell
# Run the test suite
.venv\Scripts\pytest.exe

# Lint and format checks
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\ruff.exe format --check src tests

# Strict type checking
.venv\Scripts\mypy.exe src tests
```
