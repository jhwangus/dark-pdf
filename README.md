# Dark PDF

A cross-platform desktop (Windows, macOS, Linux via PySide6) and CLI tool for lightening dark or yellowed PDF page backgrounds, darkening faint text, compressing PDFs, and converting flat scanned PDFs into Mixed Raster Content (MRC) layers.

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

- **Platforms:** Windows 10/11, macOS (Apple Silicon & Intel), and modern Linux (`glibc >= 2.28`, e.g., Ubuntu 22.04+, Fedora, RHEL 9+).
- **Python:** 3.11+
- **Dependencies:** `PySide6`, `PyMuPDF`, `OpenCV`, `Pillow`, `NumPy`

### Using `uv` (Recommended — Windows, macOS, Linux)

```sh
# Clone and install into a local virtual environment
uv sync

# Run via the virtual environment
uv run dark-pdf --help
```

To make `dark-pdf` available from any directory on your machine:

```sh
uv tool install --editable .
```

### Using `venv` + `pip`

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

```sh
# macOS / Linux
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

### Linux Notes
- **CLI-only / headless servers:** `PySide6` is imported lazily only when launching the GUI, so all CLI commands (`dark-pdf <file>`, `compress`, `mrc`, `inspect`) run cleanly without a display server.
- **Desktop GUI on Linux:** Ensure standard Qt/GL libraries are installed (e.g., on Ubuntu/Debian: `sudo apt install libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0`).

---

## Desktop GUI

Launch the desktop app by running `dark-pdf` with no arguments:

```powershell
dark-pdf
```

- **Enhance Tab:** Named presets (`Gentle`, `Standard Scan`, `High Contrast`), Page Lightness / Text Darkness / Shadow Strength sliders, `Flatten Shadows` & `Grayscale` toggles, resolution/compression controls, **Preserve first page (book cover)** (checked by default), and optional **Pages** / **Skip** ranges (`2-49, 110, 115-399`). Defaults to `<name>_enhanced.pdf`.
- **Compress Tab:**
  - **MRC** (default) or **Resolution / Downsample** strategy with `Smallest`, `Balanced`, `Sharpest`, and `Original` presets.
  - Optional **Background Cleanup & Text Darkening** panel (same engine as Enhance).
  - **MRC Settings:** Text Mask DPI, Background/Foreground DPI, **Show MRC Mask** overlay, and **Force MRC**.
  - **Preserve first page (book cover)** (checked by default) keeps page 1 untouched on multi-page PDFs.
  - Defaults Save As to `<name>_mrc.pdf` (MRC strategy) or `<name>_compressed.pdf` (Resolution strategy).
- **Queue Tab:** Stage multiple PDFs with their tuned Enhance or Compress settings via **Add to Queue** / **Update Queue** (no duplicates; double-click or click **Edit** to tweak any queued book), save/load queues as JSON, enforce an optional **"Discard if > 80% of original"** size guard, and execute sequentially with per-book/per-page progress and cancellation.
- **Shortcuts:** `Ctrl+O` / `⌘O` (Open), `Ctrl+S` / `⌘S` (Export/Compress), `Ctrl+0` / `⌘0` (Fit Page), `Left` / `Right` (Previous/Next Page), drag-and-drop PDF onto the window.

### Why Queue Mode? (Balancing Interactive Tuning & Batch Processing)

Fully automatic batch scripts apply one-size-fits-all settings across an entire folder, which often hurts books with mixed scan quality, colored covers, or photo plates. Conversely, processing books one by one interactively means waiting for each export to finish before opening the next PDF.

**Queue mode** bridges the two: you review and tune each book interactively in a few seconds, stage it in the queue, and run the entire batch unattended when you are ready.

#### Typical Queue Workflow
1. **Inspect & Preview:** Open a PDF (`Ctrl+O` / `⌘O` or drag-and-drop) and skim representative pages using `Prev` / `Next` / `Prev 10` / `Next 10` or the page box.
2. **Tune Per-Book Settings:** Pick **Enhance** or **Compress** (MRC or Resolution), adjust presets/sliders using the live side-by-side preview and estimated size delta, and optionally toggle **Show MRC Mask** to check text-vs-background separation.
3. **Select or Skip Pages:** Use **Pages** and **Skip** to target specific sections or leave photo plates, color illustrations, and covers untouched (e.g., `Skip: 1, 45-52, 210-`). Keep **Preserve first page (book cover)** checked to copy page 1 verbatim on multi-page PDFs.
4. **Stage the Book:** Click **Add to Queue**. Dark PDF automatically assigns the output filename (`<name>_enhanced.pdf`, `<name>_mrc.pdf`, or `<name>_compressed.pdf`) beside the source file without interrupting you with a Save dialog.
5. **Accumulate & Refine:** Repeat for additional books. Re-adding an already-queued PDF updates its entry in place (**Update Queue** — no duplicates). In the **Queue (N)** tab, double-click any entry (or click **Edit**) to reload that PDF and its exact queued settings for tweaking.
6. **Save/Load & Run Unattended:** Optionally use **Save Queue...** / **Load Queue...** to persist a queue as JSON across sessions (PDF passwords are never written to disk). Confirm the **"Discard if > 80% of original"** size guard, then click **Run Queue**. Jobs execute sequentially with per-book and per-page progress; errors on one PDF do not stop later books, **Cancel Queue** stops cleanly leaving remaining books `Pending`, and re-running skips already-finished jobs.

---

## CLI Reference

Run `dark-pdf <subcommand> --help` (for example, `dark-pdf mrc --help` or `dark-pdf compress --help`) to view all options for any subcommand.

### Page Range & Skip Calculation (GUI & CLI)

Both GUI (**Pages** / **Skip** / **Preserve first page**) and CLI (`--pages` / `--skip-pages` / `--preserve-first-page`) accept comma-separated 1-based page numbers, inclusive ranges (`2-49, 110, 115-399`), and open bounds (`-10` for pages 1–10, `2-` or `200-` through the last page).

The final set of pages to process is calculated in order:
1. **Start with included pages** (`Pages` / `--pages`; default: all pages `1..N`).
2. **Subtract skipped pages** (`Skip` / `--skip-pages`; default: none).
3. **Exclude page 1** if **Preserve first page (book cover)** / `--preserve-first-page` is enabled and the PDF has more than 1 page.
4. *(Optional, CLI `mrc` / `compress`)* If `--preserve-photo-pages` is enabled, photo-dominated pages within the remaining set are also kept verbatim.

Every excluded or skipped page is copied verbatim into the output PDF without re-encoding.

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
# Windows (PowerShell)
$env:QT_QPA_PLATFORM='offscreen'; .venv\Scripts\pytest.exe
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\ruff.exe format --check src tests
.venv\Scripts\mypy.exe src tests
```

```sh
# macOS / Linux (POSIX shell)
sh scripts/check_posix.sh
```
