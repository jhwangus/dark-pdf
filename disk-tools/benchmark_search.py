"""Automated benchmark and parity harness for Part 3 (Python vs. PowerShell 5.1).

Runs both ``search_working_list.py`` and ``Search-WorkingList.ps1`` against the
exact same working list and query, verifies 100% match-output parity, and
compares both end-to-end wall-clock speed and internal scan-only speed across
sequential and parallel worker configurations.

Example:
    python disk-tools/benchmark_search.py --generate-sample --sample-files 300
    python disk-tools/benchmark_search.py --working-list wl.txt --query "budget"
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCRIPT_DIR = Path(__file__).resolve().parent
_PY_SCANNER = _SCRIPT_DIR / "search_working_list.py"
_PS_SCANNER = _SCRIPT_DIR / "Search-WorkingList.ps1"


@dataclass(frozen=True, slots=True)
class SingleRunMetrics:
    """Timing and result metrics from one invocation of a scanner."""

    engine: str
    workers: int
    wall_seconds: float
    scan_seconds: float
    files_per_sec: float
    mb_per_sec: float
    matches_found: int
    total_entries: int
    bytes_read: int
    matched_paths: tuple[str, ...]


def _build_minimal_pdf(text: str, *, compress: bool = True) -> bytes:
    """Create a valid minimal single-page PDF containing ``text``."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("cp1252")
    if compress:
        payload = zlib.compress(stream_body)
        stream_dict = f"<< /Length {len(payload)} /Filter /FlateDecode >>".encode(
            "ascii"
        )
    else:
        payload = stream_body
        stream_dict = f"<< /Length {len(payload)} >>".encode("ascii")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R >>\nendobj\n"
        ),
        (
            b"4 0 obj\n"
            + stream_dict
            + b"\nstream\n"
            + payload
            + b"\nendstream\nendobj\n"
        ),
    ]
    return b"%PDF-1.4\n" + b"".join(objects) + b"%%EOF\n"


def _build_minimal_docx(path: Path, paragraphs: Sequence[str]) -> None:
    """Create a minimal valid ``.docx`` ZIP archive containing ``paragraphs``."""
    p_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))


def _build_minimal_xlsx(path: Path, strings: Sequence[str]) -> None:
    """Create a minimal valid ``.xlsx`` ZIP archive with shared strings."""
    si_xml = "".join(f"<si><t>{s}</t></si>" for s in strings)
    shared_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{si_xml}</sst>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sharedStrings.xml", shared_xml.encode("utf-8"))


def _build_minimal_pptx(path: Path, lines: Sequence[str]) -> None:
    """Create a minimal valid ``.pptx`` ZIP archive with one slide."""
    t_xml = "".join(f"<a:p><a:r><a:t>{line}</a:t></a:r></a:p>" for line in lines)
    slide_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f"<p:cSld><p:spTree>{t_xml}</p:spTree></p:cSld></p:sld>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ppt/slides/slide1.xml", slide_xml.encode("utf-8"))


DEFAULT_BENCHMARK_QUERY = "oasys OR GDS OR Apple NOT html NOT exe"


def _extract_seed_terms(query: str) -> tuple[list[str], list[str]]:
    """Extract positive and excluded terms from ``query`` for sample generation."""
    positives: list[str] = []
    excluded: list[str] = []
    tokens = query.replace('"', "").split()
    expect_not = False
    for tok in tokens:
        if tok == "NOT":
            expect_not = True
        elif tok in ("OR", "AND"):
            continue
        elif expect_not:
            excluded.append(tok)
            expect_not = False
        else:
            positives.append(tok)
    if not positives:
        positives = ["oasys", "GDS", "Apple"]
    if not excluded:
        excluded = ["html", "exe"]
    return positives, excluded


def generate_sample_corpus(
    root_dir: Path,
    *,
    num_files: int,
    query: str,
) -> Path:
    """Create a realistic mixed-format corpus and matching working list TSV.

    Produces plain UTF-8 text, UTF-16 LE text, ``.docx``, ``.xlsx``, ``.pptx``,
    FlateDecode ``.pdf``, excluded ``.html``/``.exe`` distractors (that also
    contain positive terms), and binary ``.bin`` noise files.

    Args:
        root_dir: Empty or temporary directory to populate.
        num_files: Total number of files to generate.
        query: Search query whose positive/excluded terms seed hit & distractor files.

    Returns:
        Path to the generated ``working-list-sample.txt`` TSV file.
    """
    docs_dir = root_dir / "corpus"
    docs_dir.mkdir(parents=True, exist_ok=True)
    positives, excluded = _extract_seed_terms(query)
    filler = (
        "Operational log line for routine disk indexing and archival verification. "
        "No matching keywords appear in this filler paragraph.\n"
    ) * 40

    ts_now = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    working_lines: list[str] = []

    for i in range(num_files):
        subdir = docs_dir / f"bucket_{i % 10:02d}"
        subdir.mkdir(exist_ok=True)
        pos_term = positives[i % len(positives)]
        ex_term = excluded[i % len(excluded)]
        is_hit = (i % 6) == 0
        kind = i % 10

        if kind == 0:
            # Filename match (plain text)
            stem = (
                f"report_{pos_term.replace(' ', '_')}_{i:04d}"
                if is_hit
                else f"notes_{i:04d}"
            )
            file_path = subdir / f"{stem}.txt"
            file_path.write_text(filler, encoding="utf-8")
        elif kind == 1:
            # Plain UTF-8 text content
            file_path = subdir / f"log_{i:04d}.txt"
            body = (
                f"{filler}\nSummary entry: {pos_term} approved.\n" if is_hit else filler
            )
            file_path.write_text(body, encoding="utf-8")
        elif kind == 2:
            # UTF-16 LE with BOM (common on Windows)
            file_path = subdir / f"win_log_{i:04d}.txt"
            body = (
                f"Windows log\nTarget item: {pos_term}\n{filler[:400]}"
                if is_hit
                else filler[:400]
            )
            file_path.write_bytes(b"\xff\xfe" + body.encode("utf-16-le"))
        elif kind == 3:
            # DOCX
            file_path = subdir / f"memo_{i:04d}.docx"
            paras = (
                ["Project Memo", f"Action item regarding {pos_term} review."]
                if is_hit
                else [
                    "Project Memo",
                    "Standard weekly status update without target terms.",
                ]
            )
            _build_minimal_docx(file_path, paras)
        elif kind == 4:
            # XLSX
            file_path = subdir / f"sheet_{i:04d}.xlsx"
            cells = (
                ["Department", f"FY2026 {pos_term} sheet", "42000"]
                if is_hit
                else ["Department", "Inventory count", "1050"]
            )
            _build_minimal_xlsx(file_path, cells)
        elif kind == 5:
            # PPTX
            file_path = subdir / f"deck_{i:04d}.pptx"
            slides = (
                ["Executive Deck", f"Agenda: {pos_term} forecast"]
                if is_hit
                else ["Executive Deck", "Quarterly engineering milestones"]
            )
            _build_minimal_pptx(file_path, slides)
        elif kind == 6:
            # FlateDecode PDF
            file_path = subdir / f"doc_{i:04d}.pdf"
            pdf_text = (
                f"Confidential {pos_term} summary"
                if is_hit
                else "General archive document"
            )
            file_path.write_bytes(_build_minimal_pdf(pdf_text, compress=True))
        elif kind == 7:
            # Excluded HTML distractor containing a positive term
            file_path = subdir / f"{pos_term}_page_{i:04d}.html"
            file_path.write_text(
                f"<html><body><p>{pos_term} web export</p></body></html>",
                encoding="utf-8",
            )
        elif kind == 8:
            # Excluded EXE distractor (filename has positive term) or content exclusion
            if i % 2 == 0:
                file_path = subdir / f"{pos_term}_installer_{i:04d}.exe"
                file_path.write_bytes(b"MZ\x00\x00FAKE_PE_BINARY" * 128)
            else:
                file_path = subdir / f"mixed_note_{i:04d}.txt"
                file_path.write_text(
                    f"{filler}\nContains {pos_term} and also mentions {ex_term}.\n",
                    encoding="utf-8",
                )
        else:
            # Binary noise (should be skipped quickly)
            file_path = subdir / f"asset_{i:04d}.bin"
            noise = b"\x00\x01\x02\x03BINARY_PAYLOAD" * 256
            file_path.write_bytes(noise)

        status = "NEW" if i % 2 == 0 else "MODIFIED"
        working_lines.append(f"{ts_now}\t{file_path.resolve()}\t{status}")

    working_list = root_dir / "working-list-sample.txt"
    working_list.write_text("\n".join(working_lines) + "\n", encoding="utf-8")
    return working_list


def _run_python_scanner(
    working_list: Path,
    query: str,
    output_path: Path,
    *,
    workers: int,
    case_sensitive: bool,
    use_regex: bool,
    match_full_path: bool,
    max_size_mb: float,
) -> SingleRunMetrics:
    """Invoke ``search_working_list.py`` as a subprocess and collect metrics."""
    if output_path.exists():
        output_path.unlink()

    cmd = [
        sys.executable,
        str(_PY_SCANNER),
        str(working_list),
        query,
        "--output",
        str(output_path),
        "--workers",
        str(workers),
        "--max-size-mb",
        str(max_size_mb),
        "--quiet",
        "--json-stats",
    ]
    if case_sensitive:
        cmd.append("--case-sensitive")
    if use_regex:
        cmd.append("--regex")
    if match_full_path:
        cmd.append("--match-full-path")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Python scanner failed (exit {proc.returncode}):\n{proc.stderr}"
        )

    data: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    matched = (
        tuple(output_path.read_text(encoding="utf-8").splitlines())
        if output_path.is_file()
        else ()
    )
    return SingleRunMetrics(
        engine="python",
        workers=workers,
        wall_seconds=wall,
        scan_seconds=float(data["elapsed_seconds"]),
        files_per_sec=float(data["files_per_sec"]),
        mb_per_sec=float(data["mb_per_sec"]),
        matches_found=int(data["matches_found"]),
        total_entries=int(data["total_entries"]),
        bytes_read=int(data["bytes_read"]),
        matched_paths=matched,
    )


def _run_powershell_scanner(
    working_list: Path,
    query: str,
    output_path: Path,
    *,
    workers: int,
    case_sensitive: bool,
    use_regex: bool,
    match_full_path: bool,
    max_size_mb: float,
    ps_executable: str,
) -> SingleRunMetrics:
    """Invoke ``Search-WorkingList.ps1`` as a subprocess and collect metrics."""
    if output_path.exists():
        output_path.unlink()

    cmd = [
        ps_executable,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(_PS_SCANNER),
        "-WorkingList",
        str(working_list),
        "-Query",
        query,
        "-OutputPath",
        str(output_path),
        "-ThrottleLimit",
        str(workers),
        "-MaxSizeMB",
        str(max_size_mb),
        "-Quiet",
        "-JsonStats",
    ]
    if case_sensitive:
        cmd.append("-CaseSensitive")
    if use_regex:
        cmd.append("-Regex")
    if match_full_path:
        cmd.append("-MatchFullPath")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"PowerShell scanner failed (exit {proc.returncode}):\n{proc.stderr}"
        )

    data: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    matched = (
        tuple(output_path.read_text(encoding="utf-8").splitlines())
        if output_path.is_file()
        else ()
    )
    return SingleRunMetrics(
        engine="powershell",
        workers=workers,
        wall_seconds=wall,
        scan_seconds=float(data["elapsed_seconds"]),
        files_per_sec=float(data["files_per_sec"]),
        mb_per_sec=float(data["mb_per_sec"]),
        matches_found=int(data["matches_found"]),
        total_entries=int(data["total_entries"]),
        bytes_read=int(data["bytes_read"]),
        matched_paths=matched,
    )


def _format_speedup(ps_time: float, py_time: float) -> str:
    """Return a human-readable speedup label comparing Python vs PowerShell."""
    if py_time <= 0 or ps_time <= 0:
        return "n/a"
    if py_time <= ps_time:
        return f"Python {ps_time / py_time:.2f}x faster"
    return f"PowerShell {py_time / ps_time:.2f}x faster"


def _parse_worker_list(spec: str) -> list[int]:
    """Parse a comma-separated worker count specification like ``'1,4'``."""
    workers: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        val = int(token)
        if val < 1:
            raise ValueError(f"Worker count must be >= 1, got {val}")
        workers.append(val)
    if not workers:
        raise ValueError("At least one worker count is required.")
    return workers


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark Python vs. Windows PowerShell 5.1 Part 3 scanners on "
            "the same working list and verify 100% match-output parity."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--working-list",
        type=Path,
        help="Existing working list TSV file to benchmark against.",
    )
    source.add_argument(
        "--generate-sample",
        action="store_true",
        help=(
            "Generate a mixed-format sample corpus (txt/UTF-16/docx/xlsx/pptx/pdf/bin)."
        ),
    )
    parser.add_argument(
        "--sample-files",
        type=int,
        default=240,
        help="Number of files to generate in --generate-sample mode (default: 240).",
    )
    parser.add_argument(
        "--keep-sample",
        type=Path,
        default=None,
        help=(
            "Optional directory to keep the generated sample corpus "
            "instead of deleting it."
        ),
    )
    parser.add_argument(
        "--query",
        default=DEFAULT_BENCHMARK_QUERY,
        help=f'Search query to benchmark (default: "{DEFAULT_BENCHMARK_QUERY}").',
    )
    parser.add_argument(
        "--workers",
        default="1,4",
        help="Comma-separated worker counts to benchmark (default: 1,4).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of untimed warmup runs per engine/worker config (default: 1).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of timed runs per engine/worker config (default: 3).",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Pass case-sensitive mode to both scanners.",
    )
    parser.add_argument(
        "--regex",
        action="store_true",
        help="Pass regex mode to both scanners.",
    )
    parser.add_argument(
        "--match-full-path",
        action="store_true",
        help="Match against full path instead of filename only.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=50.0,
        help="Max file size cap in MB passed to both scanners (default: 50).",
    )
    parser.add_argument(
        "--ps-exe",
        default="powershell.exe",
        help="PowerShell executable to benchmark (default: powershell.exe).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional path to save the Markdown benchmark report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``benchmark_search.py``."""
    args = build_parser().parse_args(argv)
    try:
        worker_counts = _parse_worker_list(args.workers)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.runs < 1 or args.warmup < 0:
        print("[ERROR] --runs must be >= 1 and --warmup >= 0", file=sys.stderr)
        return 2

    temp_root: Path | None = None
    try:
        if args.generate_sample:
            if args.keep_sample is not None:
                sample_root = args.keep_sample.resolve()
                sample_root.mkdir(parents=True, exist_ok=True)
            else:
                temp_root = Path(tempfile.mkdtemp(prefix="disk_tools_bench_"))
                sample_root = temp_root
            working_list = generate_sample_corpus(
                sample_root,
                num_files=args.sample_files,
                query=args.query,
            )
        else:
            working_list = args.working_list.resolve()
            if not working_list.is_file():
                print(
                    f"[ERROR] Working list not found: {working_list}",
                    file=sys.stderr,
                )
                return 1

        out_dir = Path(tempfile.mkdtemp(prefix="disk_tools_out_"))
        try:
            py_out = out_dir / "py_matches.txt"
            ps_out = out_dir / "ps_matches.txt"

            report_lines: list[str] = [
                "# Part 3 Speed Benchmark: Pure Python vs. Windows PowerShell 5.1",
                "",
                f"- **Working list:** `{working_list}`",
                f"- **Query:** `{args.query}` "
                f"(case_sensitive={args.case_sensitive}, regex={args.regex}, "
                f"match_full_path={args.match_full_path})",
                f"- **Warmup runs:** {args.warmup} | **Timed runs:** {args.runs}",
                f"- **Python:** `{sys.version.split()[0]}` | "
                f"**PowerShell:** `{args.ps_exe}`",
                "",
                "| Workers | Engine | Median Wall (s) | Median Scan (s) | "
                "Files/s (Scan) | MB/s (Scan) | Matches | Parity |",
                "|---:|---|---:|---:|---:|---:|---:|---|",
            ]

            comparison_notes: list[str] = []
            parity_failed = False

            for workers in worker_counts:
                for _ in range(args.warmup):
                    _run_python_scanner(
                        working_list,
                        args.query,
                        py_out,
                        workers=workers,
                        case_sensitive=args.case_sensitive,
                        use_regex=args.regex,
                        match_full_path=args.match_full_path,
                        max_size_mb=args.max_size_mb,
                    )
                    _run_powershell_scanner(
                        working_list,
                        args.query,
                        ps_out,
                        workers=workers,
                        case_sensitive=args.case_sensitive,
                        use_regex=args.regex,
                        match_full_path=args.match_full_path,
                        max_size_mb=args.max_size_mb,
                        ps_executable=args.ps_exe,
                    )

                py_runs: list[SingleRunMetrics] = []
                ps_runs: list[SingleRunMetrics] = []
                for _ in range(args.runs):
                    py_runs.append(
                        _run_python_scanner(
                            working_list,
                            args.query,
                            py_out,
                            workers=workers,
                            case_sensitive=args.case_sensitive,
                            use_regex=args.regex,
                            match_full_path=args.match_full_path,
                            max_size_mb=args.max_size_mb,
                        )
                    )
                    ps_runs.append(
                        _run_powershell_scanner(
                            working_list,
                            args.query,
                            ps_out,
                            workers=workers,
                            case_sensitive=args.case_sensitive,
                            use_regex=args.regex,
                            match_full_path=args.match_full_path,
                            max_size_mb=args.max_size_mb,
                            ps_executable=args.ps_exe,
                        )
                    )

                py_ref = py_runs[0].matched_paths
                ps_ref = ps_runs[0].matched_paths
                is_exact_match = py_ref == ps_ref
                if not is_exact_match:
                    parity_failed = True
                    only_py = sorted(set(py_ref) - set(ps_ref))
                    only_ps = sorted(set(ps_ref) - set(py_ref))
                    print(
                        f"[ERROR] Parity mismatch at workers={workers}: "
                        f"Python={len(py_ref)}, PowerShell={len(ps_ref)}\n"
                        f"  Only in Python: {only_py[:5]}\n"
                        f"  Only in PowerShell: {only_ps[:5]}",
                        file=sys.stderr,
                    )

                parity_label = "EXACT" if is_exact_match else "MISMATCH"
                py_med_wall = statistics.median(r.wall_seconds for r in py_runs)
                py_med_scan = statistics.median(r.scan_seconds for r in py_runs)
                ps_med_wall = statistics.median(r.wall_seconds for r in ps_runs)
                ps_med_scan = statistics.median(r.scan_seconds for r in ps_runs)

                py_fps = py_runs[0].total_entries / max(py_med_scan, 1e-9)
                ps_fps = ps_runs[0].total_entries / max(ps_med_scan, 1e-9)
                py_mbps = (py_runs[0].bytes_read / (1024 * 1024)) / max(
                    py_med_scan, 1e-9
                )
                ps_mbps = (ps_runs[0].bytes_read / (1024 * 1024)) / max(
                    ps_med_scan, 1e-9
                )

                report_lines.append(
                    f"| {workers} | Python | {py_med_wall:.4f} | {py_med_scan:.4f} | "
                    f"{py_fps:,.1f} | {py_mbps:,.2f} | "
                    f"{len(py_ref):,} | {parity_label} |"
                )
                report_lines.append(
                    f"| {workers} | PowerShell 5.1 | {ps_med_wall:.4f} | "
                    f"{ps_med_scan:.4f} | {ps_fps:,.1f} | {ps_mbps:,.2f} | "
                    f"{len(ps_ref):,} | {parity_label} |"
                )
                comparison_notes.append(
                    f"- **workers={workers}**: "
                    f"Wall-clock: {_format_speedup(ps_med_wall, py_med_wall)} | "
                    f"Scan-only: {_format_speedup(ps_med_scan, py_med_scan)}"
                )

            report_lines.append("")
            report_lines.append("## Speed Comparison Summary")
            report_lines.extend(comparison_notes)
            report_text = "\n".join(report_lines) + "\n"
            print(report_text)

            if args.report is not None:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(report_text, encoding="utf-8")
                print(f"Report saved to: {args.report.resolve()}")

            return 1 if parity_failed else 0
        finally:
            shutil.rmtree(out_dir, ignore_errors=True)
    finally:
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
