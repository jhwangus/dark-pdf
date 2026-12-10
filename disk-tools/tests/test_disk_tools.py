"""End-to-end tests for disk-tools (Parts 1, 2, 3 in Python & PowerShell 5.1)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

DISK_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(DISK_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(DISK_TOOLS_DIR))

import benchmark_search  # noqa: E402
import diff_index  # noqa: E402
import search_working_list  # noqa: E402
import snapshot_disk  # noqa: E402

PS_SCANNER = DISK_TOOLS_DIR / "Search-WorkingList.ps1"


def _make_docx_split_runs(path: Path) -> None:
    """Create a .docx where the word 'Quarterly' is split across two <w:t> runs."""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p>"
        "<w:r><w:t>Quart</w:t></w:r>"
        "<w:r><w:t>erly Budget Review</w:t></w:r>"
        "</w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
        # Styles XML should NOT trigger content matches
        styles_xml = (
            b'<?xml version="1.0"?>'
            b'<w:styles xmlns:w="http://schemas.openxmlformats.org/'
            b'wordprocessingml/2006/main">'
            b"<w:style><w:name>Quarterly Budget</w:name></w:style></w:styles>"
        )
        zf.writestr("word/styles.xml", styles_xml)


def _make_odt(path: Path, text: str) -> None:
    """Create a minimal .odt ZIP archive with content.xml."""
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content xmlns:office="urn:oasis:names:tc:'
        'opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        f"<office:body><office:text><text:p>{text}</text:p></office:text></office:body>"
        "</office:document-content>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("content.xml", xml.encode("utf-8"))


def _make_tj_array_pdf(path: Path) -> None:
    """Create a compressed PDF using a TJ kerning array with escaped parens."""
    stream = b"BT /F1 12 Tf [(Quart) -15 (erly) ( ) (Budget) ( \\(2026\\))] TJ ET\n"
    compressed = zlib.compress(stream)
    pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Length "
        + str(len(compressed)).encode("ascii")
        + b" /Filter /FlateDecode >>\nstream\n"
        + compressed
        + b"\nendstream\nendobj\n%%EOF\n"
    )
    path.write_bytes(pdf)


def test_part1_snapshot_and_part2_diff(tmp_path: Path) -> None:
    """Snapshot a tree, mutate files, and verify NEW/MODIFIED/tolerance logic."""
    tree = tmp_path / "disk"
    (tree / "alpha").mkdir(parents=True)
    (tree / "$RECYCLE.BIN").mkdir(parents=True)
    (tree / "skip_me").mkdir(parents=True)

    f_unchanged = tree / "alpha" / "unchanged.txt"
    f_within_tol = tree / "alpha" / "within_tolerance.txt"
    f_modified = tree / "alpha" / "modified.txt"
    f_recycled = tree / "$RECYCLE.BIN" / "deleted.txt"
    f_excluded = tree / "skip_me" / "ignored.txt"

    for f in (f_unchanged, f_within_tol, f_modified, f_recycled, f_excluded):
        f.write_text("hello", encoding="utf-8")

    base_ts = 1_700_000_000
    for f in (f_unchanged, f_within_tol, f_modified):
        os.utime(f, (base_ts, base_ts))

    snap_dir = tmp_path / "snaps"
    rc = snapshot_disk.main(
        [
            str(tree),
            "--output-dir",
            str(snap_dir),
            "--date",
            "2025-06-01",
            "--exclude-dir",
            "skip_me",
        ]
    )
    assert rc == 0
    index_file = snap_dir / "pip-index-2025-06-01.txt"
    assert index_file.is_file()

    snap_lines = index_file.read_text(encoding="utf-8").splitlines()
    assert len(snap_lines) == 3
    assert all(line.startswith("2023-11-14T22:13:20Z\t") for line in snap_lines)
    assert not any("$RECYCLE.BIN" in line or "skip_me" in line for line in snap_lines)

    # Mutate disk: 1 file +2s (within tolerance), 1 file +10s (MODIFIED), 1 NEW file
    os.utime(f_within_tol, (base_ts + 2, base_ts + 2))
    os.utime(f_modified, (base_ts + 10, base_ts + 10))
    f_new = tree / "alpha" / "brand new file.txt"
    f_new.write_text("fresh content", encoding="utf-8")

    wl_all = tmp_path / "working-all.txt"
    rc_diff = diff_index.main(
        [
            str(tree),
            str(index_file),
            "--output",
            str(wl_all),
            "--exclude-dir",
            "skip_me",
        ]
    )
    assert rc_diff == 0
    wl_lines = wl_all.read_text(encoding="utf-8").splitlines()
    assert len(wl_lines) == 2
    by_status = {line.split("\t")[2]: line.split("\t")[1] for line in wl_lines}
    assert Path(by_status["NEW"]).resolve() == f_new.resolve()
    assert Path(by_status["MODIFIED"]).resolve() == f_modified.resolve()

    # --new-only omits MODIFIED
    wl_new_only = tmp_path / "working-new-only.txt"
    rc_new = diff_index.main(
        [
            str(tree),
            str(index_file),
            "--output",
            str(wl_new_only),
            "--new-only",
            "--exclude-dir",
            "skip_me",
        ]
    )
    assert rc_new == 0
    new_lines = wl_new_only.read_text(encoding="utf-8").splitlines()
    assert len(new_lines) == 1
    assert new_lines[0].endswith("\tNEW")


def test_part3_python_and_powershell_parity(tmp_path: Path) -> None:
    """Verify Python and PowerShell 5.1 produce identical results across formats."""
    docs = tmp_path / "Quarterly_Folder"
    docs.mkdir()

    # 1. Parent folder contains 'Quarterly', filename & content do NOT -> no match
    f_parent_only = docs / "ordinary.txt"
    f_parent_only.write_text("just normal text", encoding="utf-8")

    # 2. Filename hit (content has nothing)
    f_name_hit = docs / "Quarterly Budget 2026.dat"
    f_name_hit.write_bytes(b"\x00\x01\x02binary")

    # 3. UTF-8 content hit
    f_utf8 = docs / "notes.txt"
    f_utf8.write_text("Approved quarterly budget for Q4.", encoding="utf-8")

    # 4. UTF-16 LE with BOM hit
    f_utf16 = docs / "win16.txt"
    f_utf16.write_bytes(b"\xff\xfe" + "Win11 QUARTERLY BUDGET log".encode("utf-16-le"))

    # 5. DOCX split <w:t> runs hit
    f_docx = docs / "split_runs.docx"
    _make_docx_split_runs(f_docx)

    # 6. DOCX with query ONLY in styles.xml -> should NOT match
    f_docx_styles_only = docs / "styles_only.docx"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(f_docx_styles_only, "w") as zf:
        zf.writestr(
            "word/document.xml",
            (
                f'<?xml version="1.0"?><w:document xmlns:w="{w_ns}">'
                "<w:body><w:p><w:r><w:t>Hello world</w:t></w:r></w:p></w:body>"
                "</w:document>"
            ).encode(),
        )
        zf.writestr(
            "word/styles.xml",
            (
                f'<?xml version="1.0"?><w:styles xmlns:w="{w_ns}">'
                "<w:style><w:name>Quarterly Budget</w:name></w:style></w:styles>"
            ).encode(),
        )

    # 7. XLSX hit
    f_xlsx = docs / "plan.xlsx"
    benchmark_search._build_minimal_xlsx(f_xlsx, ["Row1", "Quarterly Budget Plan"])

    # 8. PPTX hit
    f_pptx = docs / "deck.pptx"
    benchmark_search._build_minimal_pptx(f_pptx, ["Title", "Quarterly Budget Slide"])

    # 9. ODT hit
    f_odt = docs / "letter.odt"
    _make_odt(f_odt, "OpenDocument Quarterly Budget memo")

    # 10. FlateDecode PDF with TJ kerning array hit
    f_pdf = docs / "report.pdf"
    _make_tj_array_pdf(f_pdf)

    # 11. Unknown extension containing NUL bytes + target ASCII -> skipped as binary
    f_nul_bin = docs / "blob.custom"
    f_nul_bin.write_bytes(b"\x00\x00\x00quarterly budget\x00")

    # 12. Vanished file (does not exist on disk) -> warns and continues
    f_missing = docs / "vanished.txt"

    all_files = [
        f_parent_only,
        f_name_hit,
        f_utf8,
        f_utf16,
        f_docx,
        f_docx_styles_only,
        f_xlsx,
        f_pptx,
        f_odt,
        f_pdf,
        f_nul_bin,
        f_missing,
    ]
    wl = tmp_path / "working-list.txt"
    wl.write_text(
        "\n".join(f"2026-12-09T00:00:00Z\t{p}\tNEW" for p in all_files) + "\n",
        encoding="utf-8",
    )

    expected = [
        str(f_name_hit),
        str(f_utf8),
        str(f_utf16),
        str(f_docx),
        str(f_xlsx),
        str(f_pptx),
        str(f_odt),
        str(f_pdf),
    ]

    for workers in (1, 4):
        py_out = tmp_path / f"py_w{workers}.txt"
        ps_out = tmp_path / f"ps_w{workers}.txt"

        rc_py = search_working_list.main(
            [
                str(wl),
                "quarterly budget",
                "--output",
                str(py_out),
                "--workers",
                str(workers),
                "--quiet",
            ]
        )
        assert rc_py == 0
        py_matches = py_out.read_text(encoding="utf-8").splitlines()
        assert py_matches == expected

        ps_proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(PS_SCANNER),
                "-WorkingList",
                str(wl),
                "-Query",
                "quarterly budget",
                "-OutputPath",
                str(ps_out),
                "-ThrottleLimit",
                str(workers),
                "-Quiet",
                "-JsonStats",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert ps_proc.returncode == 0, ps_proc.stderr
        ps_stats = json.loads(ps_proc.stdout.strip().splitlines()[-1])
        assert ps_stats["errors"] == 1
        ps_matches = ps_out.read_text(encoding="utf-8").splitlines()
        assert ps_matches == py_matches


def test_part3_zero_matches_creates_no_output_file(tmp_path: Path) -> None:
    """When 0 matches are found, neither Python nor PowerShell writes an output file."""
    f = tmp_path / "sample.txt"
    f.write_text("nothing relevant here", encoding="utf-8")
    wl = tmp_path / "wl.txt"
    wl.write_text(f"2026-12-09T00:00:00Z\t{f}\n", encoding="utf-8")

    py_out = tmp_path / "py_none.txt"
    ps_out = tmp_path / "ps_none.txt"

    rc = search_working_list.main(
        [str(wl), "NONEXISTENT_NEEDLE_XYZ", "--output", str(py_out)]
    )
    assert rc == 0
    assert not py_out.exists()

    ps_proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PS_SCANNER),
            "-WorkingList",
            str(wl),
            "-Query",
            "NONEXISTENT_NEEDLE_XYZ",
            "-OutputPath",
            str(ps_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_proc.returncode == 0, ps_proc.stderr
    assert not ps_out.exists()


def test_part3_match_full_path_and_regex_parity(tmp_path: Path) -> None:
    """Verify --match-full-path and --regex flags behave identically in both engines."""
    folder = tmp_path / "Invoices_2026"
    folder.mkdir()
    f1 = folder / "a.txt"
    f1.write_text("Order ID: INV-9876", encoding="utf-8")
    f2 = folder / "b.txt"
    f2.write_text("Order ID: none", encoding="utf-8")

    wl = tmp_path / "wl.txt"
    wl.write_text(
        f"2026-12-09T00:00:00Z\t{f1}\n2026-12-09T00:00:00Z\t{f2}\n",
        encoding="utf-8",
    )

    # Regex match on content
    py_rx = tmp_path / "py_rx.txt"
    ps_rx = tmp_path / "ps_rx.txt"
    assert (
        search_working_list.main(
            [str(wl), r"INV-\d{4}", "--regex", "--case-sensitive", "-o", str(py_rx)]
        )
        == 0
    )
    ps_proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PS_SCANNER),
            "-WorkingList",
            str(wl),
            "-Query",
            r"INV-\d{4}",
            "-Regex",
            "-CaseSensitive",
            "-OutputPath",
            str(ps_rx),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_proc.returncode == 0, ps_proc.stderr
    assert py_rx.read_text(encoding="utf-8").splitlines() == [str(f1)]
    assert ps_rx.read_text(encoding="utf-8").splitlines() == [str(f1)]

    # Full-path match matches both files inside Invoices_2026
    py_fp = tmp_path / "py_fp.txt"
    ps_fp = tmp_path / "ps_fp.txt"
    assert (
        search_working_list.main(
            [str(wl), "Invoices_2026", "--match-full-path", "-o", str(py_fp)]
        )
        == 0
    )
    ps_fp_proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(PS_SCANNER),
            "-WorkingList",
            str(wl),
            "-Query",
            "Invoices_2026",
            "-MatchFullPath",
            "-OutputPath",
            str(ps_fp),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ps_fp_proc.returncode == 0, ps_fp_proc.stderr
    assert py_fp.read_text(encoding="utf-8").splitlines() == [str(f1), str(f2)]
    assert ps_fp.read_text(encoding="utf-8").splitlines() == [str(f1), str(f2)]
