# Disk Index & Working-List Search Tools (Windows 11)

Zero-dependency **pure Python 3.10+ stdlib** and **Windows PowerShell 5.1+** scripts for:
1. Snapshotting a disk/directory tree (`pip-index-YYYY-MM-DD.txt`).
2. Diffing a disk against a prior snapshot to build a working list of new or modified files (`working-list-YYYY-MM-DD.txt`).
3. Scanning files from the working list by filename and document content (plain text, `.docx`, `.xlsx`, `.pptx`, `.odt`, `.ods`, `.odp`, and best-effort `.pdf`) in both Python and PowerShell, plus benchmarking their speed side-by-side.

## Files

| File | Purpose |
|---|---|
| `index_common.py` | Shared stdlib traversal, Win11 `\\?\` long-path, junction-skipping, UTC timestamp, and atomic UTF-8 TSV helpers. |
| `snapshot_disk.py` | **Part 1 (Python)**: Traverses a drive/folder and writes `pip-index-YYYY-MM-DD.txt`. |
| `diff_index.py` | **Part 2 (Python)**: Compares a live drive/folder against a prior `pip-index-*.txt` and writes `working-list-YYYY-MM-DD.txt`. |
| `search_working_list.py` | **Part 3 (Pure Python)**: Standalone scanner for working lists (sequential or `--workers N`). |
| `Search-WorkingList.ps1` | **Part 3 (PowerShell 5.1+)**: Standalone parity scanner (sequential or `-ThrottleLimit N`). |
| `benchmark_search.py` | Automated speed & parity benchmark harness for Python vs. PowerShell Part 3. |

## File Formats

- **Snapshot (`pip-index-YYYY-MM-DD.txt`)**: UTF-8 (no BOM), tab-separated:
  ```text
  2026-12-09T20:35:23Z	D:\Projects\report.docx
  ```
- **Working List (`working-list-YYYY-MM-DD.txt`)**: UTF-8 (no BOM), tab-separated:
  ```text
  2026-12-09T20:40:10Z	D:\Projects\new_budget.xlsx	NEW
  2026-12-09T20:41:02Z	D:\Projects\report.docx	MODIFIED
  ```
  *(Part 3 accepts 1-, 2-, or 3-column lists.)*
- **Search Results (`search-results-YYYY-MM-DD.txt`)**: UTF-8 (no BOM), one matching full pathname per line. Only created when at least 1 match is found.

## Usage (Windows 11 PowerShell)

### Part 1 — Take a Snapshot
```powershell
python disk-tools\snapshot_disk.py D:\
python disk-tools\snapshot_disk.py D:\Archive --output-dir C:\Snapshots --exclude-dir .git --exclude-dir node_modules
```

### Part 2 — Diff Against a Previous Index
```powershell
python disk-tools\diff_index.py D:\ C:\Snapshots\pip-index-2025-01-15.txt
# Only paths absent from the index (ignore modified timestamps):
python disk-tools\diff_index.py D:\ C:\Snapshots\pip-index-2025-01-15.txt --new-only
```

### Part 3 — Scan the Working List

**Pure Python:**
```powershell
python disk-tools\search_working_list.py working-list-2026-12-09.txt "quarterly budget" -o matches-py.txt
python disk-tools\search_working_list.py working-list-2026-12-09.txt "quarterly budget" -o matches-py.txt --workers 4
```

**Windows PowerShell 5.1+:**
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File disk-tools\Search-WorkingList.ps1 working-list-2026-12-09.txt "quarterly budget" -OutputPath matches-ps.txt
powershell -NoProfile -ExecutionPolicy Bypass -File disk-tools\Search-WorkingList.ps1 working-list-2026-12-09.txt "quarterly budget" -OutputPath matches-ps.txt -ThrottleLimit 4
```

### Speed Comparison Benchmark
```powershell
# Run on a generated mixed-document test corpus (plain text, UTF-16, docx, xlsx, pptx, pdf, binary):
python disk-tools\benchmark_search.py --generate-sample --sample-files 300 --workers 1,4

# Run on your real working list:
python disk-tools\benchmark_search.py --working-list working-list-2026-12-09.txt --query "quarterly budget" --workers 1,4
```

## Notes & Limitations

- **Win11 Traversal Safeguards**: Skips symlinks and NTFS directory junctions (preventing loops while still indexing OneDrive Files On-Demand), skips `$RECYCLE.BIN` and `System Volume Information` by default, logs-and-continues on `AccessDenied`, and uses `\\?\` internally for >260-character paths.
- **Timestamps**: Stored in whole-second UTC ISO-8601 (`...Z`) and compared with a default `> 2s` tolerance to eliminate DST shifts and FAT32/exFAT rounding false positives.
- **PDF Extraction**: Both Part 3 scripts use pure-code best-effort extraction for plain and FlateDecode PDF text streams (`BT ... ET`) to remain 100% dependency-free and directly comparable. Scanned/image-only PDFs or PDFs using custom ToUnicode CMap font tables may not match text content (though filenames still match).
