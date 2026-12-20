"""Unit and CLI tests for ``dark-pdf inspect`` and ``dark-pdf batch``."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from dark_pdf.batch import (
    BatchOptions,
    batch_process_directory,
    inspect_pdf,
)
from dark_pdf.cli import main
from dark_pdf.compressor import CompressionOptions, compress_pdf


def _create_vector_pdf(path: Path) -> Path:
    """Create a small born-digital vector PDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text(
        pymupdf.Point(40, 80),
        "Born-digital vector document with crisp text.",
        fontsize=14,
        fontname="helv",
    )
    doc.save(path)
    doc.close()
    return path


def _create_flat_scan_pdf(
    path: Path,
    *,
    bg_luma: int = 248,
    ink_luma: int = 20,
    jpeg_quality: int = 92,
) -> Path:
    """Create a 300 DPI flat scanned text PDF with configurable paper brightness."""
    doc = pymupdf.open()
    img = np.full((900, 600, 3), bg_luma, dtype=np.uint8)
    for y in range(100, 820, 60):
        cv2.putText(
            img,
            f"Scanned Line {y} Sample Text",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (ink_luma, ink_luma, ink_luma),
            2,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=jpeg_quality)
        page = doc.new_page(width=144, height=216)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path


def _create_mrc_pdf(path: Path) -> Path:
    """Create a genuine existing MRC PDF by converting a flat scan."""
    tmp_flat = path.with_name(f".{path.stem}_src.pdf")
    _create_flat_scan_pdf(tmp_flat, bg_luma=245, ink_luma=20)
    try:
        compress_pdf(
            tmp_flat,
            path,
            CompressionOptions(strategy="mrc", preset="original", never_inflate=False),
        )
    finally:
        tmp_flat.unlink(missing_ok=True)
    return path


def test_inspect_pdf_classifies_vector_flat_dark_and_mrc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``inspect_pdf`` and ``dark-pdf inspect`` accurately route each PDF kind."""
    vec_pdf = _create_vector_pdf(tmp_path / "01_vector.pdf")
    clean_scan = _create_flat_scan_pdf(tmp_path / "02_clean_scan.pdf", bg_luma=248)
    dark_scan = _create_flat_scan_pdf(
        tmp_path / "03_dark_scan.pdf", bg_luma=185, ink_luma=95
    )
    mrc_pdf = _create_mrc_pdf(tmp_path / "04_existing_layered.pdf")
    # Generated output files should be ignored when inspecting a directory.
    _create_vector_pdf(tmp_path / "02_clean_scan_mrc.pdf")

    info_vec = inspect_pdf(vec_pdf)
    assert info_vec.dominant_kind == "vector"
    assert info_vec.recommended_action == "skip"
    assert info_vec.needs_enhancement is False

    info_vec_large = inspect_pdf(vec_pdf, min_vector_bytes=0)
    assert info_vec_large.recommended_action == "compress"

    info_clean = inspect_pdf(clean_scan)
    assert info_clean.dominant_kind == "flat_raster"
    assert info_clean.recommended_action == "mrc"
    assert info_clean.needs_enhancement is False

    info_dark = inspect_pdf(dark_scan)
    assert info_dark.dominant_kind == "flat_raster"
    assert info_dark.recommended_action == "mrc"
    assert info_dark.needs_enhancement is True
    assert info_dark.median_paper_luma is not None
    assert info_dark.median_paper_luma < 235.0

    info_mrc = inspect_pdf(mrc_pdf)
    assert info_mrc.dominant_kind == "mrc"
    assert info_mrc.recommended_action == "compress"

    # CLI directory inspection with --json omits generated *_mrc.pdf files.
    assert main(["inspect", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    names = [Path(item["path"]).name for item in payload]
    assert names == [
        "01_vector.pdf",
        "02_clean_scan.pdf",
        "03_dark_scan.pdf",
        "04_existing_layered.pdf",
    ]


def test_batch_dry_run_and_mixed_directory_processing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``dark-pdf batch`` routes mixed PDFs, supports dry-run, and skips generated."""
    _create_vector_pdf(tmp_path / "a_vector.pdf")
    _create_flat_scan_pdf(tmp_path / "b_scan.pdf", bg_luma=185, ink_luma=95)
    _create_vector_pdf(tmp_path / "already_done_mrc.pdf")

    # 1. Dry-run writes nothing.
    assert main(["batch", str(tmp_path), "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert "[SKIPPED]" in dry_out
    assert "[DRY-RUN]" in dry_out
    assert not (tmp_path / "b_scan_mrc.pdf").exists()

    # 2. Real batch run skips vector, converts dark scan to MRC with auto-enhancement.
    out_dir = tmp_path / "processed"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--output-dir",
                str(out_dir),
                "--json",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_files"] == 2
    assert summary["skipped"] == 1
    assert summary["kept"] == 1
    assert summary["failed"] == 0

    kept_item = next(item for item in summary["outcomes"] if item["status"] == "kept")
    assert kept_item["action"] == "mrc"
    assert kept_item["enhanced"] is True
    assert (out_dir / "b_scan_mrc.pdf").is_file()
    assert (out_dir / "b_scan_mrc.pdf").stat().st_size < (
        tmp_path / "b_scan.pdf"
    ).stat().st_size


def test_batch_handles_corrupt_pdf_without_aborting_remaining_files(
    tmp_path: Path,
) -> None:
    """A corrupt PDF is reported as failed while valid siblings still process."""
    (tmp_path / "01_corrupt.pdf").write_bytes(b"not a valid pdf")
    _create_flat_scan_pdf(tmp_path / "02_valid_scan.pdf", bg_luma=248)

    summary = batch_process_directory(
        tmp_path,
        BatchOptions(discard_if_larger=True),
    )
    assert summary.total_files == 2
    assert summary.failed == 1
    assert summary.kept == 1
    assert (tmp_path / "02_valid_scan_mrc.pdf").is_file()


def test_batch_min_size_mb_skips_smaller_pdfs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``dark-pdf batch --min-size-mb`` skips files below threshold without error."""
    small_scan = _create_flat_scan_pdf(
        tmp_path / "01_small_scan.pdf", bg_luma=248, jpeg_quality=40
    )
    large_scan = _create_flat_scan_pdf(
        tmp_path / "02_large_scan.pdf", bg_luma=248, jpeg_quality=98
    )
    small_size = small_scan.stat().st_size
    large_size = large_scan.stat().st_size
    assert large_size > small_size

    # Pick a threshold strictly between small_scan and large_scan (in MB).
    mid_mb = ((small_size + large_size) / 2.0) / (1024.0 * 1024.0)

    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--min-size-mb",
                f"{mid_mb:.6f}",
                "--json",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["total_files"] == 2
    assert summary["skipped"] == 1
    assert summary["kept"] == 1
    by_name = {Path(o["input_path"]).name: o for o in summary["outcomes"]}
    assert by_name["01_small_scan.pdf"]["status"] == "skipped"
    assert "smaller than" in by_name["01_small_scan.pdf"]["detail"]
    assert by_name["02_large_scan.pdf"]["status"] == "kept"
    assert not (tmp_path / "01_small_scan_mrc.pdf").exists()
    assert (tmp_path / "02_large_scan_mrc.pdf").is_file()


def test_batch_preserves_first_page_cover_by_default_on_multipage_pdfs(
    tmp_path: Path,
) -> None:
    """Batch preserves page 1 verbatim on multi-page PDFs unless opted out."""
    book = tmp_path / "book_with_cover.pdf"
    doc = pymupdf.open()
    # Page 1: colorful book cover image.
    cover = np.full((600, 450, 3), [40, 120, 210], dtype=np.uint8)
    with io.BytesIO() as buf:
        Image.fromarray(cover, mode="RGB").save(buf, format="JPEG", quality=92)
        cover_bytes = buf.getvalue()
        p1 = doc.new_page(width=144, height=192)
        p1.insert_image(p1.rect, stream=cover_bytes)
    # Page 2: scanned text page.
    body = np.full((900, 600, 3), 245, dtype=np.uint8)
    for y in range(100, 820, 60):
        cv2.putText(
            body,
            f"Book Body Page Line {y}",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(body, mode="RGB").save(buf, format="JPEG", quality=92)
        p2 = doc.new_page(width=144, height=216)
        p2.insert_image(p2.rect, stream=buf.getvalue())
    doc.save(book)
    doc.close()

    with pymupdf.open(book) as sdoc:
        orig_cover_stream = sdoc.xref_stream_raw(sdoc[0].get_images(full=True)[0][0])

    # Default batch preserves page 1 verbatim and converts page 2 to MRC.
    out_preserved = tmp_path / "out_preserved"
    summary = batch_process_directory(
        tmp_path,
        BatchOptions(output_dir=out_preserved, discard_if_larger=False),
    )
    assert summary.kept == 1
    out_pdf = out_preserved / "book_with_cover_mrc.pdf"
    assert out_pdf.is_file()
    with pymupdf.open(out_pdf) as odoc:
        assert len(odoc) == 2
        new_cover_stream = odoc.xref_stream_raw(odoc[0].get_images(full=True)[0][0])
        assert new_cover_stream == orig_cover_stream

    # Opting out via --no-preserve-first-page allows page 1 to be processed too.
    out_all = tmp_path / "out_all"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--output-dir",
                str(out_all),
                "--no-preserve-first-page",
                "--no-discard-if-larger",
                "--grayscale",
            ]
        )
        == 0
    )
    out_all_pdf = out_all / "book_with_cover_mrc.pdf"
    assert out_all_pdf.is_file()
    with pymupdf.open(out_all_pdf) as adoc:
        all_cover_stream = adoc.xref_stream_raw(adoc[0].get_images(full=True)[0][0])
        assert all_cover_stream != orig_cover_stream


def test_batch_max_size_percent_threshold(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--max-size-percent`` discards outputs above X% and keeps those <= X%."""
    scan = _create_flat_scan_pdf(tmp_path / "scan.pdf", bg_luma=248, jpeg_quality=92)
    assert BatchOptions().max_size_percent == 80.0

    # Extremely strict 1% threshold discards even a strongly compressed MRC output.
    strict_dir = tmp_path / "strict"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--output-dir",
                str(strict_dir),
                "--max-size-percent",
                "1",
                "--json",
            ]
        )
        == 0
    )
    strict_summary = json.loads(capsys.readouterr().out)
    assert strict_summary["discarded"] == 1
    assert strict_summary["kept"] == 0
    assert "> 1% of" in strict_summary["outcomes"][0]["detail"]
    assert not (strict_dir / "scan_mrc.pdf").exists()

    # Default 80% threshold keeps the output because MRC shrinks well below 80%.
    default_dir = tmp_path / "default80"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--output-dir",
                str(default_dir),
                "--json",
            ]
        )
        == 0
    )
    default_summary = json.loads(capsys.readouterr().out)
    assert default_summary["kept"] == 1
    assert (default_dir / "scan_mrc.pdf").is_file()
    assert (default_dir / "scan_mrc.pdf").stat().st_size <= scan.stat().st_size * 0.8

    # --no-discard-if-larger bypasses even a 1% --max-size-percent threshold.
    keep_all_dir = tmp_path / "keep_all"
    assert (
        main(
            [
                "batch",
                str(tmp_path),
                "--output-dir",
                str(keep_all_dir),
                "--max-size-percent",
                "1",
                "--no-discard-if-larger",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (keep_all_dir / "scan_mrc.pdf").is_file()
