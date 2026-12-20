"""Unit and CLI tests for ``dark-pdf inspect`` and ``--max-size-percent``."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from dark_pdf.batch import inspect_pdf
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


def test_cli_max_size_percent_on_enhance_compress_and_mrc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--max-size-percent`` discards outputs above X% on enhance, compress, mrc."""
    scan = _create_flat_scan_pdf(tmp_path / "scan.pdf", bg_luma=248, jpeg_quality=92)

    # 1. Enhance: strict 1% discards; generous 500% keeps.
    enh_discard = tmp_path / "enh_discard.pdf"
    assert main([str(scan), "-o", str(enh_discard), "--max-size-percent", "1"]) == 0
    out = capsys.readouterr().out
    assert "Discarded output" in out
    assert "> 1%" in out
    assert not enh_discard.exists()

    enh_keep = tmp_path / "enh_keep.pdf"
    assert main([str(scan), "-o", str(enh_keep), "--max-size-percent", "500"]) == 0
    assert enh_keep.is_file()

    # 2. Compress: strict 1% discards; 80% keeps.
    comp_discard = tmp_path / "comp_discard.pdf"
    assert (
        main(
            [
                "compress",
                str(scan),
                "-o",
                str(comp_discard),
                "--max-size-percent",
                "1",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "Discarded output" in out
    assert "> 1%" in out
    assert not comp_discard.exists()

    comp_keep = tmp_path / "comp_keep.pdf"
    assert (
        main(
            [
                "compress",
                str(scan),
                "-o",
                str(comp_keep),
                "--max-size-percent",
                "80",
            ]
        )
        == 0
    )
    assert comp_keep.is_file()

    # 3. MRC: strict 1% discards; 80% keeps.
    mrc_discard = tmp_path / "mrc_discard.pdf"
    assert (
        main(["mrc", str(scan), "-o", str(mrc_discard), "--max-size-percent", "1"]) == 0
    )
    out = capsys.readouterr().out
    assert "Discarded output" in out
    assert "> 1%" in out
    assert not mrc_discard.exists()

    mrc_keep = tmp_path / "mrc_keep.pdf"
    assert (
        main(["mrc", str(scan), "-o", str(mrc_keep), "--max-size-percent", "80"]) == 0
    )
    assert mrc_keep.is_file()
