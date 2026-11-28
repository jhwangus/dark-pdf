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
from dark_pdf.pipeline import ExportOptions, enhance_pdf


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
