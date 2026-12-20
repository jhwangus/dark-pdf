# Dark PDF

A Windows desktop (PySide6) and CLI tool for lightening dark or yellowed PDF page backgrounds, darkening faint text, compressing PDFs, and converting flat scanned PDFs into Mixed Raster Content (MRC) layers.

All operations are **non-destructive** (source PDFs are never overwritten) and preserve embedded/OCR selectable text layers, bookmarks/TOC, hyperlinks, metadata, page dimensions, and rotations—with zero external binaries required (no Ghostscript or `jbig2enc`).

---

## Key Features

- **Background Cleanup & Text Darkening:** Whiten gray/yellowed scans, flatten uneven lighting/shadows, darken faint ink, and optionally convert to grayscale.
- **Self-Contained MRC Conversion:** Segments flat raster scans into crisp high-DPI 1-bit text masks (CCITT G4 / Flate) plus compact low-DPI background/foreground layers (JPEG2000 / JPEG).
- **In-Place Existing-MRC Handling:** Preserves existing 1-bit JBIG2/CCITT masks on already-MRC PDFs while enhancing or recompressing their continuous-tone layers.
- **Born-Digital Vector Preservation:** Keeps native vector text and graphics intact while optionally optimizing oversized embedded images.
- **Live Side-by-Side Desktop Preview:** Compare Original vs. Enhanced/Compressed pages in real time, inspect estimated byte savings, and toggle **Show MRC Text Mask**.
- **Smart Directory Inspection & Batch Processing:** Classify mixed folders (`flat_raster`, `mrc`, `vector`) and automatically route each PDF to MRC, compression, or skip, discarding outputs that don't shrink.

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
- **Shortcuts:** `Ctrl+O` (Open), `Ctrl+S` (Export/Compress), `Ctrl+0` (Fit Page), `Left` / `Right` (Previous/Next Page), drag-and-drop PDF onto the window.

---

## CLI Reference

### 1. Enhance a PDF (`dark-pdf <input>`)

Writes `<input>_enhanced.pdf` by default.

```powershell
# Standard scan cleanup at original DPI
dark-pdf scan.pdf --preset standard-scan

# Custom sliders, shadow flattening, specific/open-ended/skipped pages, discard if larger
dark-pdf scan.pdf --lightness 0.5 --darkness 0.6 --flatten-shadows --pages "-10, 20-49, 115-" --skip-pages "1, 25" --discard-if-larger
```

### 2. Convert Non-MRC Scans to MRC (`dark-pdf mrc <input>`)

Writes `<input>_mrc.pdf` by default.

```powershell
# Convert flat raster scan to balanced MRC
dark-pdf mrc scan.pdf

# Clean up dark/yellowed paper and convert to MRC, skipping pages 1 and 10-12
dark-pdf mrc scan.pdf --enhance-preset standard-scan --skip-pages "1, 10-12" --discard-if-larger

# Force MRC conversion on non-photo raster pages even if a page grows
dark-pdf mrc scan.pdf --preset original --force-mrc
```

### 3. Compress a PDF (`dark-pdf compress <input>`)

Writes `<input>_compressed.pdf` by default. Supports `--strategy mrc` (default) and `--strategy resolution`.

```powershell
# Balanced MRC compression
dark-pdf compress book.pdf --strategy mrc --preset balanced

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

### 5. Batch Process a Directory (`dark-pdf batch [directory]`)

Automatically inspects and routes every PDF in a folder (`flat_raster` → `_mrc.pdf`, existing `mrc` → `_compressed.pdf`, small `vector` → skipped), skipping already-generated `*_mrc.pdf`, `*_compressed.pdf`, and `*_enhanced.pdf` files. Discards larger outputs by default (`--discard-if-larger`).

```powershell
# Preview planned actions without writing files
dark-pdf batch "D:\Books" --dry-run

# Process current directory (auto-enhance dingy scans, discard larger outputs)
dark-pdf batch

# Skip PDFs smaller than 5 MB, scan subdirectories, write into a separate folder
dark-pdf batch "D:\Books" --recursive --min-size-mb 5 --output-dir "D:\Books_Processed"

# Force enhancement off and emit machine-readable JSON summary
dark-pdf batch "D:\Books" --enhance never --json
```

**Common `batch` options:**
- `--recursive` / `-r`: Scan subdirectories recursively.
- `--dry-run`: Inspect and print planned actions without writing files.
- `--output-dir <dir>`: Write outputs to a separate folder (mirroring subfolder layout).
- `--min-size-mb <MB>`: Skip any PDF file smaller than this size in MB (default: `0.0`).
- `--min-vector-mb <MB>`: Minimum size in MB before optimizing embedded images in vector PDFs (default: `2.0`).
- `--enhance {auto,always,never}`: Enhancement policy (default: `auto` when paper luminance `< 235`).
- `--enhance-preset <name>`: Preset used when enhancement runs (default: `standard-scan`).
- `--preset {smallest,balanced,sharpest,original}`: MRC/compression preset (default: `balanced`).
- `--force-mrc`: Force MRC conversion on non-photo raster pages even if a page grows.
- `--preserve-first-page` / `--no-preserve-first-page`: Keep page 1 (book cover) verbatim on multi-page PDFs (default: enabled in `batch`).
- `--preserve-photo-pages` / `--no-preserve-photo-pages`: Keep photo-dominated pages verbatim without downsampling, enhancement, or recompression (default: disabled; also available on `mrc` and `compress`).
- `--max-size-percent <percent>`: Maximum allowed output size as a percentage of the original PDF size; outputs larger than this threshold are discarded (default: `80`).
- `--discard-if-larger` / `--no-discard-if-larger`: Enable/disable discarding outputs above `--max-size-percent` (default: enabled).
- `--json`: Print a JSON summary for scripting.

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
