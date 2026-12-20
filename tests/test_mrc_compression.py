"""End-to-end tests for parallel MRC and Resolution PDF compression."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image

from dark_pdf.cli import main
from dark_pdf.compressor import (
    MRC_PRESETS,
    CompressionOptions,
    classify_page,
    compress_pdf,
    preview_compress_page,
)
from dark_pdf.enhancer import EnhancementConfig
from dark_pdf.pipeline import is_mrc_page


def _create_flat_scanned_text_pdf(
    path: Path,
    *,
    with_color_heading: bool = False,
    with_dark_banner: bool = False,
    rotate_deg: int = 0,
    pages: int = 1,
) -> Path:
    """Create a realistic 300 DPI flat scanned book PDF with invisible OCR text."""
    rng = np.random.default_rng(42)
    doc = pymupdf.open()

    for idx in range(pages):
        # 4x6 in (288x432 pt) -> 1200x1800 px at 300 DPI.
        h, w = 1800, 1200
        paper = rng.integers(228, 240, size=(h, w, 3), dtype=np.uint8)

        for row_idx, y in enumerate(range(140, 1320, 65)):
            cv2.putText(
                paper,
                f"Page {idx + 1} Line {row_idx + 1}: Crisp scanned text 0123456789",
                (70, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (18, 18, 18),
                2,
                cv2.LINE_AA,
            )

        if with_color_heading:
            cv2.putText(
                paper,
                "IMPORTANT RED CHAPTER TITLE",
                (70, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.35,
                (210, 20, 20),
                3,
                cv2.LINE_AA,
            )

        if with_dark_banner:
            paper[1420:1580, 70:1130] = [24, 34, 58]
            cv2.putText(
                paper,
                "INVERTED WHITE CALLOUT",
                (140, 1525),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (245, 245, 245),
                3,
                cv2.LINE_AA,
            )

        with io.BytesIO() as buf:
            Image.fromarray(paper, mode="RGB").save(buf, format="JPEG", quality=92)
            page = doc.new_page(width=288, height=432)
            page.insert_image(page.rect, stream=buf.getvalue())

        if rotate_deg:
            page.set_rotation(rotate_deg)

        # Invisible OCR text layer (render_mode=3) + hyperlink.
        page.insert_text(
            pymupdf.Point(20, 40),
            f"Searchable OCR Text Page {idx + 1}",
            fontsize=10,
            fontname="helv",
            render_mode=3,
        )
        page.insert_link(
            {
                "kind": pymupdf.LINK_URI,
                "from": pymupdf.Rect(20, 20, 120, 50),
                "uri": "https://example.org/mrc-test",
            }
        )

    doc.set_metadata({"title": "Scanned MRC Benchmark", "author": "Test Suite"})
    doc.set_toc([[1, "Chapter 1", 1]])
    doc.save(path, deflate=True)
    doc.close()
    return path


def _create_photo_cover_pdf(path: Path) -> Path:
    """Create a 1-page full-bleed continuous-tone gradient/photo cover PDF."""
    h, w = 900, 600
    yy, xx = np.mgrid[0:h, 0:w]
    photo = np.zeros((h, w, 3), dtype=np.uint8)
    photo[:, :, 0] = np.clip((xx / float(w)) * 220 + 20, 0, 255).astype(np.uint8)
    photo[:, :, 1] = np.clip((yy / float(h)) * 200 + 30, 0, 255).astype(np.uint8)
    photo[:, :, 2] = 140
    # Add large smooth circular photo subject.
    cv2.circle(photo, (300, 450), 190, (210, 95, 45), -1, cv2.LINE_AA)
    cv2.circle(photo, (300, 450), 110, (45, 160, 210), -1, cv2.LINE_AA)

    doc = pymupdf.open()
    page = doc.new_page(width=144, height=216)  # 300 DPI
    with io.BytesIO() as buf:
        Image.fromarray(photo, mode="RGB").save(buf, format="PNG")
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path


def _create_born_digital_vector_pdf(path: Path) -> Path:
    """Create a born-digital PDF with vector text + an oversized 400 DPI photo."""
    rng = np.random.default_rng(9)
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    page.insert_text(
        pymupdf.Point(36, 60),
        "Native Vector Title — Must Stay Infinitely Sharp",
        fontsize=14,
        fontname="helv",
        color=(0.05, 0.05, 0.05),
    )
    page.insert_text(
        pymupdf.Point(36, 90),
        "Body paragraph rendered as native PDF text operators.",
        fontsize=11,
        fontname="helv",
    )

    # Embedded photo: 1200x800 px placed in a 180x120 pt box (~480 DPI!).
    photo = rng.integers(40, 220, size=(800, 1200, 3), dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (7, 7), 2.0)
    with io.BytesIO() as buf:
        Image.fromarray(photo, mode="RGB").save(buf, format="JPEG", quality=95)
        page.insert_image(pymupdf.Rect(36, 130, 216, 250), stream=buf.getvalue())

    doc.save(path)
    doc.close()
    return path


def _create_existing_mrc_pdf(path: Path) -> Path:
    """Create an existing 3-layer MRC PDF with bloated 300 DPI fg + 1-bit mask."""
    rng = np.random.default_rng(31)
    doc = pymupdf.open()
    page = doc.new_page(width=288, height=432)  # 4x6 in

    bg = rng.integers(215, 232, size=(600, 400, 3), dtype=np.uint8)  # 100 DPI
    fg = rng.integers(20, 65, size=(1800, 1200, 3), dtype=np.uint8)  # 300 DPI bloated
    mask = np.zeros((1800, 1200), dtype=np.uint8)
    for y in range(180, 1600, 80):
        mask[y : y + 14, 120:1080] = 255

    with io.BytesIO() as bg_b, io.BytesIO() as fg_b, io.BytesIO() as m_b:
        Image.fromarray(bg, mode="RGB").save(bg_b, format="JPEG", quality=92)
        Image.fromarray(fg, mode="RGB").save(fg_b, format="JPEG", quality=92)
        Image.fromarray(mask > 0).save(m_b, format="PNG")
        page.insert_image(page.rect, stream=bg_b.getvalue())
        page.insert_image(page.rect, stream=fg_b.getvalue(), mask=m_b.getvalue())

    page.insert_text(
        pymupdf.Point(20, 30),
        "Existing MRC OCR Stream",
        fontsize=10,
        fontname="helv",
        render_mode=3,
    )
    doc.save(path, deflate=True)
    doc.close()
    return path


def test_mrc_flat_scan_compresses_sharply_and_preserves_fidelity(
    tmp_path: Path,
) -> None:
    """Flat 300 DPI scan compresses to 2-layer MRC, keeping OCR, TOC, links & banner."""
    src = _create_flat_scanned_text_pdf(
        tmp_path / "scan.pdf",
        with_dark_banner=True,
        rotate_deg=90,
    )
    dst = tmp_path / "scan_compressed.pdf"

    with pymupdf.open(src) as sdoc:
        assert classify_page(sdoc, sdoc[0]) == "flat_raster"

    stats = compress_pdf(
        src,
        dst,
        CompressionOptions(strategy="mrc", preset="balanced"),
    )

    assert stats.mrc_pages == 1
    assert stats.output_bytes < stats.input_bytes * 0.55
    assert stats.saved_percent > 45.0
    assert "MRC" in stats.format_summary()

    with pymupdf.open(dst) as odoc:
        opage = odoc[0]
        assert opage.rotation == 90
        assert "Searchable OCR Text Page 1" in opage.get_text("text")
        assert any(
            lk.get("uri") == "https://example.org/mrc-test" for lk in opage.get_links()
        )
        assert odoc.get_toc() == [[1, "Chapter 1", 1]]
        assert odoc.metadata["title"] == "Scanned MRC Benchmark"

        # Verify a genuine 1-bit /ImageMask XObject exists on the compressed page.
        has_image_mask = any(
            odoc.xref_get_key(im[0], "ImageMask")[1] == "true"
            for im in opage.get_images(full=True)
        )
        assert has_image_mask is True

        # Render and verify crisp dark text and readable white-on-dark banner.
        pix = opage.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
        ren = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        assert int(np.min(ren)) < 50
        assert int(np.max(ren)) > 210


def test_mrc_3layer_preserves_colored_headings_and_photo_fallback(
    tmp_path: Path,
) -> None:
    """Colored ink triggers 3-layer MRC; photo covers fall back without binarization."""
    src_color = _create_flat_scanned_text_pdf(
        tmp_path / "color_scan.pdf", with_color_heading=True
    )
    dst_color = tmp_path / "color_scan_mrc.pdf"

    stats_color = compress_pdf(
        src_color,
        dst_color,
        CompressionOptions(strategy="mrc", preset="balanced", grayscale=False),
    )
    assert stats_color.mrc_pages == 1
    assert stats_color.output_bytes < stats_color.input_bytes

    with pymupdf.open(dst_color) as odoc:
        # 3-layer MRC uses /Mask on /ImFg so is_mrc_page detects it.
        assert is_mrc_page(odoc, odoc[0]) is True
        pix = odoc[0].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
        ren = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # Red heading in top strip retained strong positive R - B chroma.
        top_strip = ren[15:80, :, :]
        assert int(np.max(top_strip[:, :, 0].astype(int) - top_strip[:, :, 2])) > 110

    # Photo cover page triggers continuous-tone fallback cleanly.
    src_photo = _create_photo_cover_pdf(tmp_path / "cover.pdf")
    dst_photo = tmp_path / "cover_mrc.pdf"
    stats_photo = compress_pdf(
        src_photo,
        dst_photo,
        CompressionOptions(strategy="mrc", preset="balanced"),
    )
    assert stats_photo.photo_fallback_pages == 1
    assert stats_photo.output_bytes < stats_photo.input_bytes


def test_existing_mrc_recompression_preserves_mask_and_shrinks_layers(
    tmp_path: Path,
) -> None:
    """Existing MRC keeps 1-bit mask intact while downsampling bloated 300 DPI fg."""
    src = _create_existing_mrc_pdf(tmp_path / "existing_mrc.pdf")
    dst_mrc = tmp_path / "existing_mrc_comp.pdf"
    dst_res = tmp_path / "existing_mrc_res.pdf"

    with pymupdf.open(src) as sdoc:
        assert classify_page(sdoc, sdoc[0]) == "mrc"
        orig_mask_xrefs = {im[1] for im in sdoc[0].get_images(full=True) if im[1] > 0}
        orig_mask_streams = {sdoc.xref_stream_raw(mx) for mx in orig_mask_xrefs}

    stats_mrc = compress_pdf(
        src,
        dst_mrc,
        CompressionOptions(strategy="mrc", preset="balanced"),
    )
    assert stats_mrc.mrc_recompressed_pages == 1
    assert stats_mrc.output_bytes < stats_mrc.input_bytes * 0.45

    with pymupdf.open(dst_mrc) as odoc:
        assert is_mrc_page(odoc, odoc[0]) is True
        assert "Existing MRC OCR Stream" in odoc[0].get_text("text")
        new_mask_xrefs = {im[1] for im in odoc[0].get_images(full=True) if im[1] > 0}
        new_mask_streams = {odoc.xref_stream_raw(mx) for mx in new_mask_xrefs}
        # 1-bit mask stream bytes preserved untouched!
        assert new_mask_streams == orig_mask_streams

    # Resolution strategy flattens the existing MRC page to the chosen target DPI.
    stats_res = compress_pdf(
        src,
        dst_res,
        CompressionOptions(strategy="resolution", target_dpi=120),
    )
    assert stats_res.resolution_pages == 1
    assert stats_res.output_bytes < stats_res.input_bytes
    with pymupdf.open(dst_res) as rdoc:
        assert is_mrc_page(rdoc, rdoc[0]) is False
        assert "Existing MRC OCR Stream" in rdoc[0].get_text("text")


def test_born_digital_vector_page_keeps_vector_text_and_downsamples_images(
    tmp_path: Path,
) -> None:
    """Vector pages preserve native vector text and downsample oversized photos."""
    src = _create_born_digital_vector_pdf(tmp_path / "vector.pdf")
    dst = tmp_path / "vector_comp.pdf"

    with pymupdf.open(src) as sdoc:
        assert classify_page(sdoc, sdoc[0]) == "vector"
        orig_img = sdoc.extract_image(sdoc[0].get_images()[0][0])
        assert orig_img["width"] == 1200

    stats = compress_pdf(
        src,
        dst,
        CompressionOptions(strategy="mrc", preset="balanced"),
    )
    assert stats.vector_pages == 1
    assert stats.output_bytes < stats.input_bytes * 0.5

    with pymupdf.open(dst) as odoc:
        opage = odoc[0]
        assert classify_page(odoc, opage) == "vector"
        assert "Native Vector Title" in opage.get_text("text")
        # Visible native text traces (type != 3) remain untouched.
        assert any(int(t.get("type", 3)) != 3 for t in opage.get_texttrace())
        new_img = odoc.extract_image(opage.get_images()[0][0])
        assert new_img["width"] < 600


def test_resolution_codecs_universal_jpeg_and_never_inflate_grayscale_override(
    tmp_path: Path,
) -> None:
    """Verify resolution codecs, universal JPEG, never-inflate, and grayscale."""
    src = _create_flat_scanned_text_pdf(tmp_path / "res_src.pdf")
    out_bw1 = tmp_path / "res_bw1.pdf"
    out_gray4 = tmp_path / "res_gray4.pdf"
    out_jpeg = tmp_path / "res_jpeg.pdf"

    s_bw1 = compress_pdf(
        src,
        out_bw1,
        CompressionOptions(
            strategy="resolution", target_dpi=150, resolution_codec="bw1"
        ),
    )
    s_gray4 = compress_pdf(
        src,
        out_gray4,
        CompressionOptions(
            strategy="resolution", target_dpi=150, resolution_codec="gray4"
        ),
    )
    s_jpeg = compress_pdf(
        src,
        out_jpeg,
        CompressionOptions(
            strategy="mrc",
            preset="balanced",
            universal_jpeg=True,
        ),
    )

    assert s_bw1.output_bytes < src.stat().st_size
    assert s_gray4.output_bytes < src.stat().st_size
    assert s_jpeg.output_bytes < src.stat().st_size
    with pymupdf.open(out_jpeg) as jdoc:
        filters = {
            jdoc.xref_get_key(im[0], "Filter")[1]
            for im in jdoc[0].get_images(full=True)
        }
        assert "/JPXDecode" not in filters

    # Explicit grayscale overrides never-inflate on a tiny colored page.
    tiny_color = tmp_path / "tiny_color.pdf"
    doc = pymupdf.open()
    p = doc.new_page(width=144, height=144)
    arr = np.full((200, 200, 3), [220, 40, 40], dtype=np.uint8)
    with io.BytesIO() as buf:
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=30)
        p.insert_image(p.rect, stream=buf.getvalue())
    doc.save(tiny_color)
    doc.close()

    out_gray_forced = tmp_path / "tiny_gray.pdf"
    compress_pdf(
        tiny_color,
        out_gray_forced,
        CompressionOptions(
            strategy="resolution",
            target_dpi=100,
            grayscale=True,
            never_inflate=True,
        ),
    )
    with pymupdf.open(out_gray_forced) as gdoc:
        pix = gdoc[0].get_pixmap(dpi=72, colorspace=pymupdf.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # Red channel no longer differs from blue channel -> grayscale honored.
        assert int(np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 2]))) <= 3


def test_multiprocessing_and_page_range_and_preview_mask_overlay(
    tmp_path: Path,
) -> None:
    """Multi-page compression uses pool cleanly, respects page_range, and previews."""
    src = _create_flat_scanned_text_pdf(tmp_path / "multi.pdf", pages=5)
    dst = tmp_path / "multi_comp.pdf"

    progress_seen: list[tuple[int, int]] = []
    stats = compress_pdf(
        src,
        dst,
        CompressionOptions(strategy="mrc", preset="smallest", page_range="1-4"),
        progress_callback=lambda done, total: progress_seen.append((done, total)),
    )

    assert stats.total_pages == 5
    assert stats.mrc_pages == 4
    assert stats.skipped_pages == 1
    assert len(progress_seen) == 5
    assert progress_seen[-1] == (5, 5)
    assert stats.output_bytes < stats.input_bytes

    # Live preview with Show MRC Text Mask produces a visible crimson overlay diff.
    prev_plain = preview_compress_page(
        src, 0, CompressionOptions(strategy="mrc"), show_mask_overlay=False
    )
    prev_mask = preview_compress_page(
        src, 0, CompressionOptions(strategy="mrc"), show_mask_overlay=True
    )
    assert prev_mask.has_mrc_mask is True
    assert prev_plain.compressed_bytes > 0
    assert not np.array_equal(prev_plain.preview_rgb, prev_mask.preview_rgb)


def test_cli_compress_subcommand_and_enhance_backwards_compat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``dark-pdf compress`` works end-to-end while ``dark-pdf <input>`` still works."""
    src = _create_flat_scanned_text_pdf(tmp_path / "cli_book.pdf")
    default_comp = tmp_path / "cli_book_compressed.pdf"
    explicit_res = tmp_path / "cli_res.pdf"
    legacy_enh = tmp_path / "cli_enh.pdf"

    assert (
        main(["compress", str(src), "--strategy", "mrc", "--preset", "balanced"]) == 0
    )
    out_text = capsys.readouterr().out
    assert "Saved compressed PDF" in out_text
    assert default_comp.is_file()
    assert default_comp.stat().st_size < src.stat().st_size

    assert (
        main(
            [
                "compress",
                str(src),
                "-o",
                str(explicit_res),
                "--strategy",
                "resolution",
                "--dpi",
                "120",
                "--codec",
                "bw1",
            ]
        )
        == 0
    )
    assert explicit_res.is_file()
    assert explicit_res.stat().st_size < src.stat().st_size

    # Legacy enhance CLI remains 100% backwards-compatible.
    assert main([str(src), "-o", str(legacy_enh), "--dpi", "120"]) == 0
    assert legacy_enh.is_file()


def test_compress_with_background_cleanup_and_text_darkening_flat_and_existing_mrc(
    tmp_path: Path,
) -> None:
    """Cleanup in Compress whitens dull paper, darkens faint ink, and shrinks."""
    # 1. Flat dull gray scan with faint gray text + OCR layer.
    src_flat = tmp_path / "dull_scan.pdf"
    doc = pymupdf.open()
    h, w = 1200, 900
    paper = np.full((h, w, 3), [188, 185, 178], dtype=np.uint8)
    for y in range(120, 1060, 75):
        cv2.putText(
            paper,
            f"Faint Gray Text Line {y} ABCDEFG",
            (60, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (110, 110, 110),
            2,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(paper, mode="RGB").save(buf, format="JPEG", quality=92)
        p = doc.new_page(width=216, height=288)
        p.insert_image(p.rect, stream=buf.getvalue())
    p.insert_text(
        pymupdf.Point(20, 30),
        "Cleanup MRC OCR Text",
        fontsize=9,
        fontname="helv",
        render_mode=3,
    )
    doc.save(src_flat)
    doc.close()

    enh_cfg = EnhancementConfig(
        page_lightness=0.65,
        text_darkness=0.75,
        flatten_shadows=True,
        shadow_strength=0.60,
    )
    dst_mrc = tmp_path / "dull_scan_mrc_clean.pdf"
    stats_mrc = compress_pdf(
        src_flat,
        dst_mrc,
        CompressionOptions(strategy="mrc", preset="balanced", enhancement=enh_cfg),
    )
    assert stats_mrc.mrc_pages == 1
    assert stats_mrc.output_bytes < stats_mrc.input_bytes * 0.5

    with pymupdf.open(dst_mrc) as odoc:
        opage = odoc[0]
        assert "Cleanup MRC OCR Text" in opage.get_text("text")
        pix = opage.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
        ren = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # Paper background whitened from ~185 to >230; faint 110 ink darkened to <80.
        assert float(np.mean(ren[10:80, 10:250])) > 230.0
        assert int(np.min(ren[100:900, 40:800])) < 80

    # 2. Existing MRC PDF with dull background + faint foreground ink.
    src_mrc = _create_existing_mrc_pdf(tmp_path / "existing_mrc_dull.pdf")
    with pymupdf.open(src_mrc) as sdoc:
        orig_mask_streams = {
            sdoc.xref_stream_raw(im[1])
            for im in sdoc[0].get_images(full=True)
            if im[1] > 0
        }

    dst_mrc_enh = tmp_path / "existing_mrc_clean.pdf"
    stats_ex = compress_pdf(
        src_mrc,
        dst_mrc_enh,
        CompressionOptions(
            strategy="mrc",
            preset="balanced",
            grayscale=True,
            enhancement=enh_cfg,
        ),
    )
    assert stats_ex.mrc_recompressed_pages == 1
    assert stats_ex.output_bytes < stats_ex.input_bytes * 0.5
    with pymupdf.open(dst_mrc_enh) as edoc:
        epage = edoc[0]
        assert "Existing MRC OCR Stream" in epage.get_text("text")
        new_mask_streams = {
            edoc.xref_stream_raw(im[1])
            for im in epage.get_images(full=True)
            if im[1] > 0
        }
        assert new_mask_streams == orig_mask_streams
        epix = epage.get_pixmap(dpi=72, colorspace=pymupdf.csRGB, alpha=False)
        eren = np.frombuffer(epix.samples, dtype=np.uint8).reshape(
            epix.height, epix.width, 3
        )
        assert float(np.mean(eren[5:25, 5:40])) > 235.0

    # 3. CLI enhancement flags on ``dark-pdf compress``.
    dst_cli = tmp_path / "cli_clean_res.pdf"
    assert (
        main(
            [
                "compress",
                str(src_flat),
                "-o",
                str(dst_cli),
                "--strategy",
                "resolution",
                "--dpi",
                "150",
                "--enhance-preset",
                "high-contrast",
                "--lightness",
                "0.7",
                "--darkness",
                "0.8",
            ]
        )
        == 0
    )
    with pymupdf.open(dst_cli) as cdoc:
        cpix = cdoc[0].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
        cren = np.frombuffer(cpix.samples, dtype=np.uint8).reshape(
            cpix.height, cpix.width, 3
        )
        assert float(np.mean(cren[5:40, 5:120])) > 230.0
        assert int(np.min(cren[50:500, 20:400])) < 80


def test_original_preset_and_original_mrc_dpi_preserve_native_resolution(
    tmp_path: Path,
) -> None:
    """Original preset and Original MRC DPI options keep native resolution."""
    src_mrc = _create_existing_mrc_pdf(tmp_path / "existing_orig.pdf")
    dst_orig_preset = tmp_path / "existing_orig_preset.pdf"
    dst_cli_orig = tmp_path / "existing_cli_orig.pdf"

    # Existing MRC has 300 DPI (1200x1800) fg; preset='original' keeps 1200x1800!
    stats = compress_pdf(
        src_mrc,
        dst_orig_preset,
        CompressionOptions(strategy="mrc", preset="original"),
    )
    assert stats.mrc_recompressed_pages == 1
    assert stats.output_bytes < stats.input_bytes
    with pymupdf.open(dst_orig_preset) as odoc:
        fg_widths = sorted(im[2] for im in odoc[0].get_images(full=True) if im[4] == 8)
        assert max(fg_widths) == 1200

    # CLI accepts --preset original, --mask-dpi original, and --layer-dpi original.
    assert (
        main(
            [
                "compress",
                str(src_mrc),
                "-o",
                str(dst_cli_orig),
                "--strategy",
                "mrc",
                "--preset",
                "balanced",
                "--mask-dpi",
                "original",
                "--layer-dpi",
                "original",
            ]
        )
        == 0
    )
    with pymupdf.open(dst_cli_orig) as cdoc:
        cli_widths = sorted(im[2] for im in cdoc[0].get_images(full=True) if im[4] == 8)
        assert max(cli_widths) == 1200

    # Resolution mode with preset='original' keeps native 300 DPI without downsampling.
    src_flat = _create_flat_scanned_text_pdf(tmp_path / "flat_orig.pdf")
    dst_res_orig = tmp_path / "flat_res_orig.pdf"
    compress_pdf(
        src_flat,
        dst_res_orig,
        CompressionOptions(strategy="resolution", preset="original"),
    )
    with pymupdf.open(dst_res_orig) as rdoc:
        r_img = rdoc.extract_image(rdoc[0].get_images()[0][0])
        assert r_img["width"] == 1200
        assert r_img["height"] == 1800

    # All MRC presets preserve Original mask DPI and map layers to 72/96/150/Original.
    assert MRC_PRESETS["smallest"].mask_dpi_cap is None
    assert MRC_PRESETS["smallest"].layer_dpi == 72
    assert MRC_PRESETS["balanced"].mask_dpi_cap is None
    assert MRC_PRESETS["balanced"].layer_dpi == 96
    assert MRC_PRESETS["sharp-text"].mask_dpi_cap is None
    assert MRC_PRESETS["sharp-text"].layer_dpi == 150
    assert MRC_PRESETS["original"].mask_dpi_cap is None
    assert MRC_PRESETS["original"].layer_dpi is None

    # Smallest MRC preset keeps the full 300 DPI (1200x1800) 1-bit text mask sharp.
    dst_smallest = tmp_path / "flat_smallest_mrc.pdf"
    compress_pdf(
        src_flat,
        dst_smallest,
        CompressionOptions(strategy="mrc", preset="smallest"),
    )
    with pymupdf.open(dst_smallest) as sdoc:
        mask_dims = [
            (im[2], im[3])
            for im in sdoc[0].get_images(full=True)
            if sdoc.xref_get_key(im[0], "ImageMask")[1] == "true"
        ]
        assert (1200, 1800) in mask_dims

    # CLI accepts '--preset sharpest' as an alias for 'sharp-text'.
    dst_sharpest = tmp_path / "cli_sharpest.pdf"
    assert (
        main(
            ["compress", str(src_flat), "-o", str(dst_sharpest), "--preset", "sharpest"]
        )
        == 0
    )
    assert dst_sharpest.is_file()


def test_mrc_keeps_original_format_when_mrc_would_exceed_original_size(
    tmp_path: Path,
) -> None:
    """When MRC would inflate a tiny/high-entropy scan, keep the original format."""
    # Default preset is 'balanced'.
    assert CompressionOptions().preset == "balanced"

    # Build a flat page already heavily compressed (tiny JPEG Q20 noisy texture + text)
    # so multi-layer MRC (high-res 1-bit mask + bg + fg) is larger than the original.
    rng = np.random.default_rng(99)
    h, w = 900, 600
    noisy = rng.integers(140, 225, size=(h, w, 3), dtype=np.uint8)
    for y in range(80, 820, 50):
        cv2.putText(
            noisy,
            f"Noisy Compressed Line {y}",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )

    src = tmp_path / "tiny_noisy.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=144, height=216)  # 300 DPI
    with io.BytesIO() as buf:
        Image.fromarray(noisy, mode="RGB").save(buf, format="JPEG", quality=20)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(src)
    doc.close()

    # 1. Pure MRC compression: MRC would be larger -> keeps original page verbatim!
    dst_pure = tmp_path / "tiny_noisy_pure_mrc.pdf"
    stats_pure = compress_pdf(
        src,
        dst_pure,
        CompressionOptions(strategy="mrc", preset="original"),
    )
    assert stats_pure.kept_original_pages == 1
    assert stats_pure.mrc_pages == 0
    with pymupdf.open(dst_pure) as odoc:
        assert is_mrc_page(odoc, odoc[0]) is False
        has_image_mask = any(
            odoc.xref_get_key(im[0], "ImageMask")[1] == "true"
            for im in odoc[0].get_images(full=True)
        )
        assert has_image_mask is False

    # 2. MRC + Cleanup enabled: MRC would be larger -> falls back to original
    # single-layer format (no /ImageMask) while applying cleanup & size budget.
    dst_enh = tmp_path / "tiny_noisy_enh_mrc.pdf"
    compress_pdf(
        src,
        dst_enh,
        CompressionOptions(
            strategy="mrc",
            preset="original",
            enhancement=EnhancementConfig(page_lightness=0.4, text_darkness=0.5),
        ),
    )
    with pymupdf.open(dst_enh) as edoc:
        assert is_mrc_page(edoc, edoc[0]) is False
        has_image_mask = any(
            edoc.xref_get_key(im[0], "ImageMask")[1] == "true"
            for im in edoc[0].get_images(full=True)
        )
        assert has_image_mask is False

    # 3. Multi-range comma + space page selection works end-to-end in compress_pdf.
    src_multi = _create_flat_scanned_text_pdf(tmp_path / "multi_ranges.pdf", pages=5)
    dst_multi = tmp_path / "multi_ranges_comp.pdf"
    stats_multi = compress_pdf(
        src_multi,
        dst_multi,
        CompressionOptions(strategy="mrc", preset="balanced", page_range="1-2, 4, 5-5"),
    )
    assert stats_multi.mrc_pages == 4
    assert stats_multi.skipped_pages == 1


def test_forward_internal_goto_links_succeed_in_enhance_and_compress(
    tmp_path: Path,
) -> None:
    """Forward LINK_GOTO links (page 1 -> page 5) survive enhance and compress."""
    from dark_pdf.pipeline import ExportOptions, enhance_pdf

    src = _create_flat_scanned_text_pdf(tmp_path / "forward_links.pdf", pages=5)
    # Add a forward internal LINK_GOTO on page 1 pointing to page 5 (index 4).
    with pymupdf.open(src) as doc:
        doc[0].insert_link(
            {
                "kind": pymupdf.LINK_GOTO,
                "from": pymupdf.Rect(20, 60, 140, 90),
                "page": 4,
            }
        )
        doc.saveIncr()

    out_comp = tmp_path / "forward_links_comp.pdf"
    compress_pdf(src, out_comp, CompressionOptions(strategy="mrc", preset="balanced"))
    with pymupdf.open(out_comp) as cdoc:
        assert len(cdoc) == 5
        gotos = [
            lk.get("page")
            for lk in cdoc[0].get_links()
            if lk.get("kind") == pymupdf.LINK_GOTO
        ]
        assert 4 in gotos

    out_enh = tmp_path / "forward_links_enh.pdf"
    enhance_pdf(src, out_enh, ExportOptions(dpi=120))
    with pymupdf.open(out_enh) as edoc:
        assert len(edoc) == 5
        gotos_e = [
            lk.get("page")
            for lk in edoc[0].get_links()
            if lk.get("kind") == pymupdf.LINK_GOTO
        ]
        assert 4 in gotos_e


def _create_tiny_flat_jpeg_pdf(path: Path) -> Path:
    """Create a tiny low-quality flat scan where high-quality re-encoding grows."""
    doc = pymupdf.open()
    h, w = 600, 450
    yy, xx = np.mgrid[0:h, 0:w]
    # High-variance textured color gradient + text at JPEG q=8 (~5 KB);
    # re-encoding with --preset original (q=78) + --universal-jpeg grows larger.
    r = (170 + 60 * np.sin(xx / 18.0) * np.cos(yy / 22.0)).astype(np.uint8)
    g = (170 + 60 * np.cos(xx / 25.0) * np.sin(yy / 15.0)).astype(np.uint8)
    b = (170 + 60 * np.sin((xx + yy) / 20.0)).astype(np.uint8)
    img = np.stack([r, g, b], axis=-1)
    for y in range(80, 520, 60):
        cv2.putText(
            img,
            f"Tiny Scan Line {y}",
            (25, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=8)
        p = doc.new_page(width=144, height=192)
        p.insert_image(p.rect, stream=buf.getvalue())
    doc.save(path, garbage=4, deflate=True)
    doc.close()
    return path


def test_cli_mrc_subcommand_default_name_and_force_mrc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``dark-pdf mrc`` writes ``_mrc.pdf`` and ``--force-mrc`` forces conversion."""
    src = _create_flat_scanned_text_pdf(tmp_path / "chapter.pdf")
    default_mrc = tmp_path / "chapter_mrc.pdf"

    assert main(["mrc", str(src), "--enhance-preset", "standard-scan"]) == 0
    out_text = capsys.readouterr().out
    assert "Saved MRC PDF" in out_text
    assert default_mrc.is_file()
    assert default_mrc.stat().st_size < src.stat().st_size

    # On a tiny low-quality JPEG scan, --force-mrc forces MRC even if larger.
    tiny = _create_tiny_flat_jpeg_pdf(tmp_path / "tiny_scan.pdf")
    forced_out = tmp_path / "tiny_scan_forced_mrc.pdf"
    stats_forced = compress_pdf(
        tiny,
        forced_out,
        CompressionOptions(
            strategy="mrc",
            preset="original",
            never_inflate=False,
        ),
    )
    assert stats_forced.mrc_pages == 1
    assert stats_forced.kept_original_pages == 0
    assert forced_out.is_file()

    cli_forced_out = tmp_path / "tiny_cli_forced.pdf"
    assert (
        main(
            [
                "mrc",
                str(tiny),
                "-o",
                str(cli_forced_out),
                "--preset",
                "original",
                "--force-mrc",
            ]
        )
        == 0
    )
    assert cli_forced_out.is_file()
    with pymupdf.open(cli_forced_out) as mdoc:
        has_image_mask = any(
            mdoc.xref_get_key(im[0], "ImageMask")[1] == "true"
            for im in mdoc[0].get_images(full=True)
        )
        assert has_image_mask or is_mrc_page(mdoc, mdoc[0])


def test_cli_discard_if_larger_across_mrc_compress_and_enhance(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--discard-if-larger`` keeps smaller outputs and discards larger ones."""
    # 1. Smaller output is kept.
    big_scan = _create_flat_scanned_text_pdf(tmp_path / "shrinkable.pdf")
    kept_mrc = tmp_path / "shrinkable_mrc.pdf"
    assert main(["mrc", str(big_scan), "--discard-if-larger"]) == 0
    assert "Saved MRC PDF" in capsys.readouterr().out
    assert kept_mrc.is_file()
    assert kept_mrc.stat().st_size < big_scan.stat().st_size

    # 2. Larger output is discarded with exit code 0 without overwriting existing -o.
    tiny = _create_tiny_flat_jpeg_pdf(tmp_path / "already_tiny.pdf")
    sentinel = tmp_path / "existing_target.pdf"
    sentinel.write_bytes(b"SENTINEL")

    assert (
        main(
            [
                "mrc",
                str(tiny),
                "-o",
                str(sentinel),
                "--preset",
                "original",
                "--force-mrc",
                "--universal-jpeg",
                "--discard-if-larger",
            ]
        )
        == 0
    )
    mrc_out = capsys.readouterr().out
    assert "Discarded output" in mrc_out
    assert sentinel.read_bytes() == b"SENTINEL"

    # 3. Also works on `compress` and default `enhance` when output does not exist.
    comp_discarded = tmp_path / "comp_discarded.pdf"
    assert (
        main(
            [
                "compress",
                str(tiny),
                "-o",
                str(comp_discarded),
                "--strategy",
                "mrc",
                "--preset",
                "original",
                "--force-mrc",
                "--universal-jpeg",
                "--discard-if-larger",
            ]
        )
        == 0
    )
    assert "Discarded output" in capsys.readouterr().out
    assert not comp_discarded.exists()

    enh_discarded = tmp_path / "enh_discarded.pdf"
    assert (
        main(
            [
                str(tiny),
                "-o",
                str(enh_discarded),
                "--dpi",
                "300",
                "--compression",
                "high",
                "--discard-if-larger",
            ]
        )
        == 0
    )
    assert "Discarded output" in capsys.readouterr().out
    assert not enh_discarded.exists()


def test_preserve_photo_pages_keeps_photo_verbatim_while_converting_text(
    tmp_path: Path,
) -> None:
    """``--preserve-photo-pages`` keeps photo pages byte-identical while MRCing text."""
    src = tmp_path / "mixed_photo_and_text.pdf"
    doc = pymupdf.open()

    # Page 1: text scan (should convert to MRC).
    h, w = 900, 600
    text_img = np.full((h, w, 3), 245, dtype=np.uint8)
    for y in range(100, 820, 60):
        cv2.putText(
            text_img,
            f"Text Page Line {y} Sample",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(text_img, mode="RGB").save(buf, format="JPEG", quality=92)
        p1 = doc.new_page(width=144, height=216)
        p1.insert_image(p1.rect, stream=buf.getvalue())

    # Page 2: smooth full-page color photo (no crisp text).
    yy, xx = np.mgrid[0:h, 0:w]
    photo = np.stack(
        [
            (120 + 90 * np.sin(xx / 40.0)).astype(np.uint8),
            (130 + 80 * np.cos(yy / 45.0)).astype(np.uint8),
            (140 + 70 * np.sin((xx + yy) / 50.0)).astype(np.uint8),
        ],
        axis=-1,
    )
    with io.BytesIO() as buf:
        Image.fromarray(photo, mode="RGB").save(buf, format="JPEG", quality=95)
        p2 = doc.new_page(width=144, height=216)
        p2.insert_image(p2.rect, stream=buf.getvalue())

    doc.save(src)
    doc.close()

    with pymupdf.open(src) as sdoc:
        orig_photo_stream = sdoc.xref_stream_raw(sdoc[1].get_images(full=True)[0][0])

    # With preserve_photo_pages=True, page 1 -> MRC, page 2 -> verbatim original.
    dst_preserved = tmp_path / "preserved_photo_mrc.pdf"
    stats = compress_pdf(
        src,
        dst_preserved,
        CompressionOptions(
            strategy="mrc",
            preset="smallest",
            preserve_photo_pages=True,
        ),
    )
    assert stats.mrc_pages == 1
    assert stats.kept_original_pages == 1
    assert stats.photo_fallback_pages == 0

    with pymupdf.open(dst_preserved) as odoc:
        new_photo_stream = odoc.xref_stream_raw(odoc[1].get_images(full=True)[0][0])
        assert new_photo_stream == orig_photo_stream

    # Preview also reports Preserved (Photo) on page 2.
    prev = preview_compress_page(
        src,
        1,
        CompressionOptions(strategy="mrc", preserve_photo_pages=True),
    )
    assert prev.detail_label == "Preserved (Photo)"

    # CLI `dark-pdf mrc --preserve-photo-pages` works end-to-end.
    cli_out = tmp_path / "cli_preserved_photo.pdf"
    assert (
        main(
            [
                "mrc",
                str(src),
                "-o",
                str(cli_out),
                "--preset",
                "smallest",
                "--preserve-photo-pages",
            ]
        )
        == 0
    )
    with pymupdf.open(cli_out) as cdoc:
        cli_photo_stream = cdoc.xref_stream_raw(cdoc[1].get_images(full=True)[0][0])
        assert cli_photo_stream == orig_photo_stream

    # CLI `dark-pdf mrc --skip-pages` leaves skipped pages untouched.
    multi_src = _create_flat_scanned_text_pdf(tmp_path / "skip_cli.pdf", pages=4)
    skip_out = tmp_path / "skip_cli_out.pdf"
    assert (
        main(["mrc", str(multi_src), "-o", str(skip_out), "--skip-pages", "1, 3-"]) == 0
    )
    with pymupdf.open(skip_out) as sdoc:
        assert len(sdoc) == 4
        assert is_mrc_page(sdoc, sdoc[0]) is False
        assert is_mrc_page(sdoc, sdoc[1]) is True
        assert is_mrc_page(sdoc, sdoc[2]) is False
        assert is_mrc_page(sdoc, sdoc[3]) is False
