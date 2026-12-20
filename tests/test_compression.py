"""End-to-end tests for compression modes, auto-grayscale, and live preview sizing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from pytestqt.qtbot import QtBot

from dark_pdf.cli import main
from dark_pdf.compression import (
    COMPRESSION_LABELS,
    apply_quantization_preview,
    encode_page_image,
    is_monochrome_image,
)
from dark_pdf.enhancer import EnhancementConfig
from dark_pdf.gui.main_window import MainWindow
from dark_pdf.pipeline import (
    ExportOptions,
    detect_page_original_dpi,
    detect_page_original_image_bytes,
    enhance_pdf,
    is_mrc_page,
)


def _create_book_and_color_pdf(path: Path) -> Path:
    """Create a 2-page scanned PDF: page 1 B&W noisy book scan, page 2 colored page."""
    rng = np.random.default_rng(123)
    doc = pymupdf.open()

    # Page 1: realistic monochrome book scan (light gray paper + dark text strokes).
    mono_bg = rng.integers(140, 200, size=(600, 450), dtype=np.uint8)
    for y in range(60, 540, 22):
        mono_bg[y : y + 4, 40:410] = rng.integers(35, 80, size=(4, 370), dtype=np.uint8)
    mono_rgb = np.repeat(mono_bg[:, :, np.newaxis], 3, axis=2)
    with io.BytesIO() as buf:
        Image.fromarray(mono_rgb, mode="RGB").save(buf, format="JPEG", quality=55)
        p1 = doc.new_page(width=225, height=300)  # 144 DPI (450/3.125)
        p1.insert_image(p1.rect, stream=buf.getvalue())

    # Page 2: genuinely colored diagram page (blue header + red box on gray paper).
    color_rgb = np.full((600, 450, 3), 215, dtype=np.uint8)
    color_rgb[40:140, 40:410] = [25, 75, 220]
    color_rgb[200:340, 40:410] = [215, 40, 40]
    with io.BytesIO() as buf:
        Image.fromarray(color_rgb, mode="RGB").save(buf, format="JPEG", quality=80)
        p2 = doc.new_page(width=225, height=300)
        p2.insert_image(p2.rect, stream=buf.getvalue())

    doc.save(path)
    doc.close()
    return path


def test_is_monochrome_image_distinguishes_bw_scans_from_color_pages() -> None:
    neutral = np.full((200, 200, 3), 210, dtype=np.uint8)
    neutral[40:60, 20:180] = 35
    assert is_monochrome_image(neutral) is True

    # Subtle paper warmth (spread <= 6) still counts as monochrome.
    warm_paper = np.full((200, 200, 3), [220, 218, 214], dtype=np.uint8)
    assert is_monochrome_image(warm_paper) is True

    # Small colored highlight (> 0.5% of page area) registers as color.
    highlighted = neutral.copy()
    highlighted[100:130, 50:150] = [250, 240, 40]
    assert is_monochrome_image(highlighted) is False


def test_compression_modes_reduce_size_and_preserve_color_on_colored_pages(
    tmp_path: Path,
) -> None:
    src = _create_book_and_color_pdf(tmp_path / "book.pdf")
    enh = EnhancementConfig(page_lightness=0.45, text_darkness=0.45)

    outputs: dict[str, Path] = {}
    for mode in ("high", "balanced", "compact", "gray4", "bw1", "match"):
        out = tmp_path / f"book_{mode}.pdf"
        enhance_pdf(
            src,
            out,
            ExportOptions(
                dpi=144,
                enhancement=enh,
                compression=mode,
                auto_grayscale=True,
            ),
        )
        outputs[mode] = out

    size_high = outputs["high"].stat().st_size
    size_balanced = outputs["balanced"].stat().st_size
    size_compact = outputs["compact"].stat().st_size
    size_bw1 = outputs["bw1"].stat().st_size

    assert size_compact < size_balanced < size_high
    assert size_bw1 < size_compact

    # Verify auto-grayscale encoded monochrome page 1 as 1-channel Grayscale even in
    # Color mode, while keeping colored page 2 in RGB (3 components / colorspace 3).
    with pymupdf.open(outputs["balanced"]) as bal_doc:
        p1_img = bal_doc.extract_image(bal_doc[0].get_images()[0][0])
        p2_img = bal_doc.extract_image(bal_doc[1].get_images()[0][0])
        assert p1_img["colorspace"] == 1
        assert p2_img["colorspace"] == 3

    # Verify gray4 and bw1 preserve genuinely colored page 2 when Grayscale Mode is OFF.
    for quant_mode in ("gray4", "bw1"):
        with pymupdf.open(outputs[quant_mode]) as qdoc:
            p1_img = qdoc.extract_image(qdoc[0].get_images()[0][0])
            p2_img = qdoc.extract_image(qdoc[1].get_images()[0][0])
            assert p1_img["ext"] == "png"
            assert p2_img["colorspace"] == 3

    # Match Original Size produces a smaller file than High Quality Q88 on a Q62 source.
    assert outputs["match"].stat().st_size < size_high


def test_match_mode_respects_q50_floor_without_auto_binarizing() -> None:
    """When target_bytes is tiny (like 1-bit JBIG2), match stops cleanly at JPEG Q50."""
    rng = np.random.default_rng(77)
    noisy_gray = rng.integers(80, 230, size=(300, 300), dtype=np.uint8)
    rgb = np.repeat(noisy_gray[:, :, np.newaxis], 3, axis=2)

    matched = encode_page_image(
        rgb,
        mode="match",
        grayscale=True,
        target_bytes=500,  # Impossibly small for noisy grayscale JPEG
    )
    # Stopped at JPEG (starts with JPEG SOI marker 0xFFD8), not auto-binarized to PNG.
    assert matched[:2] == b"\xff\xd8"


def test_quantization_preview_levels_and_color_protection() -> None:
    ramp = np.repeat(
        np.tile(np.arange(256, dtype=np.uint8), (32, 1))[:, :, np.newaxis],
        3,
        axis=2,
    )
    bw1_prev = apply_quantization_preview(ramp, "bw1", grayscale=False)
    assert set(np.unique(bw1_prev).tolist()) == {0, 255}

    gray4_prev = apply_quantization_preview(ramp, "gray4", grayscale=False)
    assert set(np.unique(gray4_prev).tolist()) == {0, 85, 170, 255}

    # Truly colored image stays colored in preview when grayscale=False.
    colored = np.full((64, 64, 3), [30, 90, 230], dtype=np.uint8)
    kept = apply_quantization_preview(colored, "bw1", grayscale=False)
    assert np.array_equal(kept, colored)


def test_cli_compression_and_auto_grayscale_flags(tmp_path: Path) -> None:
    src = _create_book_and_color_pdf(tmp_path / "cli_comp.pdf")
    out_bw1 = tmp_path / "cli_bw1.pdf"
    out_rgb = tmp_path / "cli_no_auto_gray.pdf"

    assert (
        main(
            [
                str(src),
                "-o",
                str(out_bw1),
                "--compression",
                "bw1",
                "--dpi",
                "144",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                str(src),
                "-o",
                str(out_rgb),
                "--compression",
                "high",
                "--no-auto-grayscale",
                "--dpi",
                "144",
            ]
        )
        == 0
    )

    assert out_bw1.stat().st_size < out_rgb.stat().st_size
    with pymupdf.open(out_rgb) as doc:
        p1_img = doc.extract_image(doc[0].get_images()[0][0])
        assert p1_img["colorspace"] == 3


def test_gui_compression_dropdown_live_quantization_and_kb_readout(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    src = _create_book_and_color_pdf(tmp_path / "gui_comp.pdf")
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    combo_modes = [
        window.compression_combo.itemData(i)
        for i in range(window.compression_combo.count())
    ]
    assert combo_modes == list(COMPRESSION_LABELS.keys())
    assert window.selected_compression() == "match"
    assert window.auto_grayscale_checkbox.isChecked() is True

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.preserve_first_page_checkbox.setChecked(False)

    assert window.last_estimated_bytes is not None
    match_est = window.last_estimated_bytes
    assert "KB)" in window.preview.original_header_label.text()
    assert "KB)" in window.preview.enhanced_header_label.text()

    # Switching to bw1 visibly binarizes monochrome page 1 and shrinks estimated size.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.set_selected_compression("bw1")

    assert window.last_enhanced_rgb is not None
    assert set(np.unique(window.last_enhanced_rgb).tolist()).issubset({0, 255})
    assert window.last_estimated_bytes is not None
    assert window.last_estimated_bytes < match_est


def _create_mrc_pdf(path: Path) -> Path:
    """Create a synthetic 3-layer MRC PDF: 100 DPI bg + 300 DPI fg + 1-bit /Mask."""
    doc = pymupdf.open()
    # 2x3 in page (144x216 pt) -> 200x300 px = 100 DPI, 600x900 px = 300 DPI.
    page = doc.new_page(width=144, height=216)

    rng = np.random.default_rng(5)
    bg = rng.integers(198, 215, size=(300, 200, 3), dtype=np.uint8)
    fg = rng.integers(105, 130, size=(900, 600, 3), dtype=np.uint8)
    mask = np.zeros((900, 600), dtype=np.uint8)
    mask[200:500, 120:480] = 255

    with io.BytesIO() as bg_b, io.BytesIO() as fg_b, io.BytesIO() as m_b:
        Image.fromarray(bg, mode="RGB").save(bg_b, format="JPEG", quality=70)
        Image.fromarray(fg, mode="RGB").save(fg_b, format="JPEG", quality=75)
        Image.fromarray(mask > 0).save(m_b, format="PNG")
        page.insert_image(page.rect, stream=bg_b.getvalue())
        page.insert_image(page.rect, stream=fg_b.getvalue(), mask=m_b.getvalue())

    page.insert_text(
        pymupdf.Point(20, 40),
        "MRC OCR Text Layer",
        fontsize=10,
        fontname="helv",
        render_mode=3,
    )
    doc.save(path, deflate=True)
    doc.close()
    return path


def test_mrc_detection_and_in_place_enhancement_preserves_mask_and_size(
    tmp_path: Path,
) -> None:
    """MRC pages report max 300 DPI, sum all layers+mask, and enhance in-place."""
    src = _create_mrc_pdf(tmp_path / "mrc_book.pdf")
    out_mrc = tmp_path / "mrc_enhanced.pdf"
    out_downsampled = tmp_path / "mrc_120dpi.pdf"

    with pymupdf.open(src) as sdoc:
        spage = sdoc[0]
        assert is_mrc_page(sdoc, spage) is True
        # Reports crisp 300 DPI foreground/mask, NOT the 100 DPI background layer.
        assert detect_page_original_dpi(spage) == 300
        # Sums bg + fg + mask rather than reporting only the small background layer.
        total_bytes = detect_page_original_image_bytes(sdoc, spage)
        bg_only_bytes = len(sdoc.xref_stream_raw(spage.get_images(full=True)[0][0]))
        assert total_bytes is not None
        assert total_bytes > bg_only_bytes * 2

    # Default (Original DPI + Match Original Size) uses in-place MRC enhancement.
    enhance_pdf(
        src,
        out_mrc,
        ExportOptions(
            dpi=None,
            compression="match",
            enhancement=EnhancementConfig(
                page_lightness=0.5, text_darkness=0.7, flatten_shadows=True
            ),
        ),
    )

    assert out_mrc.stat().st_size <= src.stat().st_size * 1.15
    with pymupdf.open(out_mrc) as odoc:
        opage = odoc[0]
        # Mask layer is preserved intact and OCR text stays selectable.
        assert is_mrc_page(odoc, opage) is True
        assert "MRC OCR Text Layer" in opage.get_text("text")

        pix = opage.get_pixmap(dpi=72, colorspace=pymupdf.csRGB, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        # Background became pure white; masked foreground ink became much darker.
        assert float(np.mean(arr[5:25, 5:25])) > 240.0
        assert float(np.mean(arr[60:110, 40:100])) < 85.0

    # Explicit DPI (120 DPI) uses standard render-and-enhance path (flattens layers).
    enhance_pdf(
        src,
        out_downsampled,
        ExportOptions(dpi=120, compression="balanced"),
    )
    with pymupdf.open(out_downsampled) as ddoc:
        assert is_mrc_page(ddoc, ddoc[0]) is False
        assert "MRC OCR Text Layer" in ddoc[0].get_text("text")


def test_mrc_preserves_jpx_and_flate_codecs_without_size_bloat(tmp_path: Path) -> None:
    """MRC layers encoded with /JPXDecode stay /JPXDecode and match original size."""
    src = tmp_path / "mrc_jpx.pdf"
    dst = tmp_path / "mrc_jpx_out.pdf"

    doc = pymupdf.open()
    page = doc.new_page(width=288, height=432)  # 4x6 in

    rng = np.random.default_rng(19)
    bg = np.full((600, 400, 3), 210, dtype=np.uint8)
    fg = rng.integers(100, 140, size=(1800, 1200, 3), dtype=np.uint8)  # 300 DPI
    mask = np.zeros((1800, 1200), dtype=np.uint8)
    mask[300:900, 200:1000] = 255

    with io.BytesIO() as bg_b, io.BytesIO() as fg_b, io.BytesIO() as m_b:
        Image.fromarray(bg, mode="RGB").save(bg_b, format="PNG")
        Image.fromarray(fg, mode="RGB").save(
            fg_b, format="JPEG2000", quality_mode="rates", quality_layers=[180]
        )
        Image.fromarray(mask > 0).save(m_b, format="PNG")
        page.insert_image(page.rect, stream=bg_b.getvalue())
        page.insert_image(page.rect, stream=fg_b.getvalue(), mask=m_b.getvalue())

    doc.save(src, deflate=True)
    doc.close()

    # Confirm our fixture actually stored a /JPXDecode foreground and /FlateDecode bg.
    with pymupdf.open(src) as sdoc:
        filters = {
            sdoc.xref_get_key(im[0], "Filter")[1]
            for im in sdoc[0].get_images(full=True)
        }
        assert "/JPXDecode" in filters

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=None,
            compression="match",
            enhancement=EnhancementConfig(
                page_lightness=0.0, text_darkness=1.0, grayscale=True
            ),
        ),
    )

    assert dst.stat().st_size <= src.stat().st_size * 1.15
    with pymupdf.open(dst) as odoc:
        out_filters = {
            odoc.xref_get_key(im[0], "Filter")[1]
            for im in odoc[0].get_images(full=True)
        }
        assert "/JPXDecode" in out_filters
        assert is_mrc_page(odoc, odoc[0]) is True
