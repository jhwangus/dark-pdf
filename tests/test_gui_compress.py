"""Offscreen pytest-qt tests for the Compress tab, WYSIWYG preview, and settings."""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from dark_pdf.compressor import (
    CompressionOptions,
    CompressionStats,
)
from dark_pdf.compressor import (
    compress_pdf as real_compress_pdf,
)
from dark_pdf.gui.main_window import MainWindow
from dark_pdf.pipeline import CancelCheck, ProgressCallback


def _create_scanned_gui_pdf(path: Path, pages: int = 2) -> Path:
    """Create a multi-page 300 DPI scanned text PDF with invisible OCR text."""
    rng = np.random.default_rng(7)
    doc = pymupdf.open()
    for idx in range(pages):
        img = rng.integers(228, 240, size=(900, 600, 3), dtype=np.uint8)
        for y in range(100, 820, 60):
            cv2.putText(
                img,
                f"GUI Compress Page {idx + 1} Line {y}",
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (18, 18, 18),
                2,
                cv2.LINE_AA,
            )
        with io.BytesIO() as buf:
            Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=92)
            p = doc.new_page(width=144, height=216)
            p.insert_image(p.rect, stream=buf.getvalue())
        p.insert_text(
            pymupdf.Point(10, 20),
            f"GUI OCR Page {idx + 1}",
            fontsize=8,
            fontname="helv",
            render_mode=3,
        )
    doc.save(path)
    doc.close()
    return path


def test_compress_tab_live_preview_mask_overlay_and_ctrl_s_export(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching to Compress tab updates preview, mask overlay, and Ctrl+S routing."""
    src = _create_scanned_gui_pdf(tmp_path / "report.pdf", pages=2)
    expected_default = tmp_path / "report_mrc.pdf"
    chosen_out = tmp_path / "report_custom_comp.pdf"

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)
    assert window.mode_tabs.currentIndex() == 0
    assert window.preview.enhanced_header_label.text().startswith("Enhanced")

    # Switch to Compress tab -> live WYSIWYG compressed preview renders.
    # Page 1 is preserved by default on multi-page PDFs (book cover).
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.set_active_mode("compress")

    assert window.active_mode == "compress"
    assert window.mode_tabs.currentIndex() == 1
    assert window.compress_preserve_first_page_checkbox.isChecked() is True
    assert window.last_compress_detail == "Preserved (Cover)"

    # Uncheck "Preserve first page" to preview MRC + mask overlay on Page 1.
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.compress_preserve_first_page_checkbox.setChecked(False)

    assert window.last_compressed_bytes is not None
    assert window.last_compressed_bytes > 0
    header_text = window.preview.enhanced_header_label.text()
    assert header_text.startswith("Compressed (")
    assert "%" in header_text
    assert window.last_enhanced_rgb is not None
    plain_preview = window.last_enhanced_rgb.copy()

    # Enabling "Show MRC Text Mask" visibly overlays the 1-bit mask.
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.show_mrc_mask_checkbox.setChecked(True)
    assert window.last_enhanced_rgb is not None
    assert not np.array_equal(plain_preview, window.last_enhanced_rgb)

    # Ctrl+S on Compress tab (MRC strategy) invokes Save As with <name>_mrc.pdf.
    captured_suggested: list[str] = []

    def fake_save(
        _parent: object, _caption: str, dir_arg: str, _filter: str
    ) -> tuple[str, str]:
        captured_suggested.append(dir_arg)
        return str(chosen_out), "PDF Files (*.pdf)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_save)

    with qtbot.waitSignal(window.compress_finished, timeout=15000) as blocker:
        window.export_shortcut.activated.emit()

    assert captured_suggested == [str(expected_default)]
    stats = blocker.args[0]
    assert isinstance(stats, CompressionStats)
    assert stats.output_path == chosen_out.resolve()
    assert stats.output_bytes < stats.input_bytes
    assert "%" in window.statusBar().currentMessage()

    # Resolution strategy suggests <name>_compressed.pdf.
    window.set_selected_compress_strategy("resolution")
    captured_res_suggested: list[str] = []

    def fake_cancel_save(
        _parent: object, _caption: str, dir_arg: str, _filter: str
    ) -> tuple[str, str]:
        captured_res_suggested.append(dir_arg)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_cancel_save)
    assert window.trigger_compress() is False
    assert captured_res_suggested == [str(tmp_path / "report_compressed.pdf")]


def test_compress_cancellation_cleans_up_temp_files(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling a running compression aborts cleanly and leaves no temp file."""
    src = _create_scanned_gui_pdf(tmp_path / "cancel_comp.pdf", pages=3)
    out_dir = tmp_path / "out"
    dst = out_dir / "aborted_comp.pdf"

    def slow_compress(
        input_path: Path | str,
        output_path: Path | str,
        options: CompressionOptions | None = None,
        *,
        password: str | None = None,
        progress_callback: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> CompressionStats:
        def wrapped(done: int, total: int) -> None:
            if progress_callback is not None:
                progress_callback(done, total)
            time.sleep(0.15)

        return real_compress_pdf(
            input_path,
            output_path,
            options,
            password=password,
            progress_callback=wrapped,
            is_cancelled=is_cancelled,
        )

    monkeypatch.setattr("dark_pdf.gui.workers.compress_pdf", slow_compress)

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.set_active_mode("compress")

    def cancel_after_first(done: int, _total: int) -> None:
        if done == 1:
            qtbot.mouseClick(window.cancel_compress_button, Qt.MouseButton.LeftButton)

    window.compress_progress.connect(cancel_after_first)

    with qtbot.waitSignal(window.compress_cancelled, timeout=15000):
        assert window.start_compress(dst)

    assert not window.is_compressing
    assert window.compress_button.isEnabled()
    assert not dst.exists()
    assert list(out_dir.glob("*.tmp.pdf")) == []


def test_compress_settings_persist_across_sessions(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Compress tab settings and active tab persist cleanly via QSettings."""
    ini_path = tmp_path / "compress_settings.ini"

    s1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w1 = MainWindow(settings=s1)
    qtbot.addWidget(w1)
    w1.show()

    w1.set_active_mode("compress")
    w1.set_selected_compress_strategy("resolution")
    w1.apply_compress_preset("sharp-text")
    w1.compress_grayscale_checkbox.setChecked(True)
    w1.compress_universal_jpeg_checkbox.setChecked(True)
    w1.show_mrc_mask_checkbox.setChecked(True)
    w1.force_mrc_checkbox.setChecked(True)
    w1.preserve_first_page_checkbox.setChecked(False)
    w1.compress_preserve_first_page_checkbox.setChecked(False)
    assert w1.current_compress_options().never_inflate is False
    assert w1.current_compress_options().preserve_first_page is False
    assert w1.current_export_options().preserve_first_page is False
    w1.close()

    s2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w2 = MainWindow(settings=s2)
    qtbot.addWidget(w2)
    w2.show()

    assert w2.active_mode == "compress"
    opts = w2.current_compress_options()
    assert opts.strategy == "resolution"
    assert opts.preset == "sharp-text"
    assert opts.grayscale is True
    assert opts.universal_jpeg is True
    assert opts.never_inflate is False
    assert opts.preserve_first_page is False
    assert w2.current_export_options().preserve_first_page is False
    assert w2.show_mrc_mask_checkbox.isChecked() is True
    assert w2.force_mrc_checkbox.isChecked() is True
    assert w2.preserve_first_page_checkbox.isChecked() is False
    assert w2.compress_preserve_first_page_checkbox.isChecked() is False
    assert w2.resolution_options_group.isVisible() is True
    assert w2.mrc_options_group.isVisible() is False
    w2.close()


def test_compress_tab_background_cleanup_preview_and_settings(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Compress cleanup controls brighten preview and persist via QSettings."""
    # Create a dull gray scan (bg=180, faint ink=115) so cleanup visibly brightens it.
    src = tmp_path / "dull_gui.pdf"
    doc = pymupdf.open()
    img = np.full((900, 600, 3), 180, dtype=np.uint8)
    for y in range(120, 780, 70):
        cv2.putText(
            img,
            f"Dull Scan Line {y}",
            (30, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (110, 110, 110),
            2,
            cv2.LINE_AA,
        )
    with io.BytesIO() as buf:
        Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=90)
        p = doc.new_page(width=144, height=216)
        p.insert_image(p.rect, stream=buf.getvalue())
    doc.save(src)
    doc.close()

    ini_path = tmp_path / "compress_cleanup.ini"
    s1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w1 = MainWindow(settings=s1)
    qtbot.addWidget(w1)
    w1.show()

    with qtbot.waitSignal(w1.preview_updated, timeout=5000):
        assert w1.open_document(src)
    with qtbot.waitSignal(w1.preview_updated, timeout=8000):
        w1.set_active_mode("compress")

    assert w1.current_compress_options().enhancement is None
    assert w1.last_enhanced_rgb is not None
    raw_bg_luma = float(np.mean(w1.last_enhanced_rgb[5:25, 5:100]))

    # Applying High Contrast preset enables cleanup and visibly whitens background.
    with qtbot.waitSignal(w1.preview_updated, timeout=8000):
        w1.apply_compress_enhance_preset("high-contrast")

    opts = w1.current_compress_options()
    assert opts.enhancement is not None
    assert opts.enhancement.page_lightness == pytest.approx(0.65)
    assert opts.enhancement.text_darkness == pytest.approx(0.70)
    assert opts.enhancement.flatten_shadows is True
    assert w1.last_enhanced_rgb is not None
    cleaned_bg_luma = float(np.mean(w1.last_enhanced_rgb[5:25, 5:100]))
    assert cleaned_bg_luma > raw_bg_luma + 40.0
    w1.close()

    # Reopen and verify persisted cleanup settings restore cleanly.
    s2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w2 = MainWindow(settings=s2)
    qtbot.addWidget(w2)
    w2.show()
    opts2 = w2.current_compress_options()
    assert w2.compress_enhance_group.isChecked() is True
    assert opts2.enhancement is not None
    assert opts2.enhancement.page_lightness == pytest.approx(0.65)
    assert opts2.enhancement.text_darkness == pytest.approx(0.70)
    assert opts2.enhancement.flatten_shadows is True
    assert w2.compress_enhance_preset_buttons["high-contrast"].isChecked() is True
    w2.close()


def test_compress_original_preset_and_mrc_original_dpi_dropdowns_persist(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Original preset and Original DPI in both MRC dropdowns work and persist."""
    ini_path = tmp_path / "compress_orig.ini"
    s1 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w1 = MainWindow(settings=s1)
    qtbot.addWidget(w1)
    w1.show()

    assert "original" in w1.compress_preset_buttons
    assert w1.current_compress_options().preset == "balanced"
    assert w1.compress_preset_buttons["balanced"].isChecked() is True
    assert w1.compress_preset_buttons["sharp-text"].text() == "Sharpest"
    assert "2-49, 110, 115-399" in w1.page_range_input.placeholderText()
    assert "2-49, 110, 115-399" in w1.compress_page_range_input.placeholderText()
    mask_values = [
        w1.compress_mask_dpi_combo.itemData(i)
        for i in range(w1.compress_mask_dpi_combo.count())
    ]
    layer_values = [
        w1.compress_layer_dpi_combo.itemData(i)
        for i in range(w1.compress_layer_dpi_combo.count())
    ]
    assert "original" in mask_values
    assert "original" in layer_values
    assert 50 in layer_values
    assert 96 in layer_values

    w1.set_active_mode("compress")
    w1.apply_compress_preset("original")
    w1.compress_mask_dpi_combo.setCurrentIndex(mask_values.index("original"))
    w1.compress_layer_dpi_combo.setCurrentIndex(layer_values.index("original"))

    opts1 = w1.current_compress_options()
    assert opts1.preset == "original"
    assert opts1.mask_dpi is None
    assert opts1.keep_original_mask_dpi is True
    assert opts1.layer_dpi is None
    assert opts1.keep_original_layer_dpi is True
    w1.close()

    s2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    w2 = MainWindow(settings=s2)
    qtbot.addWidget(w2)
    w2.show()

    opts2 = w2.current_compress_options()
    assert opts2.preset == "original"
    assert w2.compress_preset_buttons["original"].isChecked() is True
    assert opts2.keep_original_mask_dpi is True
    assert opts2.keep_original_layer_dpi is True
    w2.close()


def test_gui_skip_page_range_and_compact_sidebar_height(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Skip Pages controls work on both tabs and sidebar fits in 1200x800."""
    src = _create_scanned_gui_pdf(tmp_path / "skip_gui.pdf", pages=3)
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1200, 800)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)

    # Sidebar tabs fit comfortably inside a typical 800px-tall window without scrolling.
    enhance_tab = window.mode_tabs.widget(0)
    assert enhance_tab is not None
    assert enhance_tab.sizeHint().height() <= 720

    window.set_active_mode("compress")
    compress_tab = window.mode_tabs.widget(1)
    assert compress_tab is not None
    assert window._compress_enhance_body.isVisible() is False

    # Verify Compress tab fits cleanly inside the sidebar width & 800px window height.
    window.compress_enhance_group.setChecked(True)
    assert compress_tab.width() <= window.mode_tabs.width()
    assert compress_tab.sizeHint().height() <= 720
    window.compress_enhance_group.setChecked(False)

    # Skip Pages input propagates into options and marks skipped pages in preview.
    window.compress_preserve_first_page_checkbox.setChecked(False)
    window.compress_skip_page_range_input.setText("1, 3")
    assert window.current_compress_options().skip_page_range == "1, 3"
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.compress_skip_page_range_input.editingFinished.emit()
    assert window.last_compress_detail == "Skipped"

    window.skip_page_range_input.setText("2-")
    assert window.current_export_options().skip_page_range == "2-"
    window.close()
