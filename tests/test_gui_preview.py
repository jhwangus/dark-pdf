"""Offscreen pytest-qt integration tests for the PySide6 desktop preview window."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from numpy.typing import NDArray
from PIL import Image
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from pytestqt.qtbot import QtBot

from dark_pdf.cli import main
from dark_pdf.enhancer import PRESETS
from dark_pdf.gui.main_window import MainWindow


def _create_two_page_pdf(path: Path) -> Path:
    """Generate a 2-page synthetic PDF with gray paper, text, and a colored block."""
    doc = pymupdf.open()

    gray = (195 / 255, 195 / 255, 195 / 255)
    blue = (25 / 255, 75 / 255, 225 / 255)

    p1 = doc.new_page(width=400, height=500)
    p1.draw_rect(p1.rect, color=gray, fill=gray)
    p1.draw_rect(pymupdf.Rect(40, 260, 360, 360), color=blue, fill=blue)
    p1.insert_text(
        pymupdf.Point(40, 100),
        "Page One Sample Text",
        fontsize=18,
        fontname="helv",
        color=(0.35, 0.35, 0.35),
    )

    p2 = doc.new_page(width=400, height=500)
    p2.draw_rect(p2.rect, color=(0.75, 0.75, 0.75), fill=(0.75, 0.75, 0.75))
    p2.insert_text(
        pymupdf.Point(40, 100),
        "Page Two Different Content",
        fontsize=18,
        fontname="helv",
        color=(0.25, 0.25, 0.25),
    )

    doc.save(path)
    doc.close()
    return path


def _mean_chroma(rgb: NDArray[np.uint8]) -> float:
    arr = rgb.astype(np.float64)
    return float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))


def test_open_document_renders_side_by_side_and_navigates_pages(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    pdf_path = _create_two_page_pdf(tmp_path / "sample.pdf")
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        opened = window.open_document(pdf_path)

    assert opened is True
    assert window.document_path == pdf_path
    assert window.page_count == 2
    assert window.current_page_index == 0
    assert window.page_count_label.text() == "/ 2"
    assert window.preview.original_view.has_pixmap()
    assert window.preview.enhanced_view.has_pixmap()
    assert not window.prev_10_button.isEnabled()
    assert not window.prev_button.isEnabled()
    assert window.next_button.isEnabled()
    assert window.next_10_button.isEnabled()

    page1_enhanced = window.last_enhanced_rgb
    assert page1_enhanced is not None

    # Navigate to page 2 via Next button.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.next_button, Qt.MouseButton.LeftButton)

    assert window.current_page_index == 1
    assert window.page_spinbox.value() == 2
    assert window.prev_10_button.isEnabled()
    assert window.prev_button.isEnabled()
    assert not window.next_button.isEnabled()
    assert not window.next_10_button.isEnabled()
    assert window.last_enhanced_rgb is not None
    assert not np.array_equal(page1_enhanced, window.last_enhanced_rgb)

    # Navigate back to page 1 via spinbox.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.page_spinbox.setValue(1)

    assert window.current_page_index == 0


def test_drag_and_drop_opens_pdf(qtbot: QtBot, tmp_path: Path) -> None:
    pdf_path = _create_two_page_pdf(tmp_path / "dropped.pdf")
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(pdf_path))])

    enter_event = QDragEnterEvent(
        QPointF(window.rect().center()),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    window.dragEnterEvent(enter_event)
    assert enter_event.isAccepted()

    drop_event = QDropEvent(
        QPointF(window.rect().center()),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.dropEvent(drop_event)

    assert drop_event.isAccepted()
    assert window.document_path == pdf_path
    assert window.page_count == 2


def test_synced_zoom_and_fit_controls(qtbot: QtBot, tmp_path: Path) -> None:
    pdf_path = _create_two_page_pdf(tmp_path / "zoom.pdf")
    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.open_document(pdf_path)
    # Uncheck default cover preservation so Page 1 responds to presets/sliders.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.preserve_first_page_checkbox.setChecked(False)

    initial_zoom = window.preview.original_view.current_zoom()
    assert window.preview.enhanced_view.current_zoom() == pytest.approx(
        initial_zoom, rel=1e-3
    )

    qtbot.mouseClick(window.zoom_in_button, Qt.MouseButton.LeftButton)
    zoomed_in = window.preview.original_view.current_zoom()
    assert zoomed_in > initial_zoom
    assert window.preview.enhanced_view.current_zoom() == pytest.approx(
        zoomed_in, rel=1e-3
    )

    qtbot.mouseClick(window.fit_width_button, Qt.MouseButton.LeftButton)
    assert window.preview.enhanced_view.current_zoom() == pytest.approx(
        window.preview.original_view.current_zoom(), rel=1e-3
    )

    qtbot.mouseClick(window.fit_page_button, Qt.MouseButton.LeftButton)
    assert window.preview.enhanced_view.current_zoom() == pytest.approx(
        window.preview.original_view.current_zoom(), rel=1e-3
    )


def test_presets_sliders_and_toggles_update_preview_asynchronously(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    pdf_path = _create_two_page_pdf(tmp_path / "controls.pdf")
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.open_document(pdf_path)
    # Uncheck default cover preservation so Page 1 responds to presets/sliders.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.preserve_first_page_checkbox.setChecked(False)

    # Clicking High Contrast preset updates sliders and refreshes preview.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(
            window.preset_buttons["high-contrast"], Qt.MouseButton.LeftButton
        )

    assert window.current_config() == PRESETS["high-contrast"]
    assert window.shadow_strength_slider.isEnabled()

    # Toggling Grayscale desaturates the colored region in the enhanced preview.
    assert window.last_enhanced_rgb is not None
    assert _mean_chroma(window.last_enhanced_rgb) > 5.0

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.grayscale_checkbox.setChecked(True)

    assert window.current_config().grayscale is True
    assert window.last_enhanced_rgb is not None
    assert _mean_chroma(window.last_enhanced_rgb) == 0.0

    # Moving Page Lightness slider debounces and triggers an async update.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.lightness_slider.setValue(80)

    assert window.current_config().page_lightness == pytest.approx(0.80)
    assert window.lightness_value_label.text() == "80%"


def test_cli_without_arguments_invokes_gui(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[bool] = []

    def fake_launch_gui() -> int:
        called.append(True)
        return 0

    monkeypatch.setattr("dark_pdf.gui.launch_gui", fake_launch_gui)
    assert main([]) == 0
    assert called == [True]


def test_dpi_headers_dropdown_options_and_low_dpi_preview(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Verify Original/Enhanced DPI headers, 7 dropdown options, and low-DPI preview."""
    src = tmp_path / "dpi_gui.pdf"
    doc = pymupdf.open()

    # Page 1: 4x5 in (288x360 pt) with 1200x1500 px striped scan -> 300 DPI.
    stripes = np.full((1500, 1200, 3), 210, dtype=np.uint8)
    stripes[::10, :, :] = 40
    with io.BytesIO() as buf:
        Image.fromarray(stripes, mode="RGB").save(buf, format="PNG")
        p1 = doc.new_page(width=288, height=360)
        p1.insert_image(p1.rect, stream=buf.getvalue())

    # Page 2: pure vector page -> Original (Vector), Enhanced (200 DPI).
    p2 = doc.new_page(width=288, height=360)
    p2.insert_text(pymupdf.Point(40, 100), "Vector page", fontsize=14)
    doc.save(src, deflate=True)
    doc.close()

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    # Dropdown contains Original DPI (default) + 72, 96, 120, 150, 200, 300.
    combo_values = [
        window.dpi_combo.itemData(i) for i in range(window.dpi_combo.count())
    ]
    assert combo_values == [None, 72, 96, 120, 150, 200, 300]
    assert window.selected_dpi() is None

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.preserve_first_page_checkbox.setChecked(False)

    page1_dpi = window.current_page_original_dpi
    assert page1_dpi == 300
    assert window.preview.original_header_label.text().startswith("Original (300 DPI, ")
    assert "KB)" in window.preview.original_header_label.text()
    assert window.preview.enhanced_header_label.text().startswith("Enhanced (300 DPI, ")
    assert "KB)" in window.preview.enhanced_header_label.text()
    assert "300 DPI" in window.dpi_combo.itemText(0)
    assert window.last_enhanced_rgb is not None
    high_dpi_preview = window.last_enhanced_rgb.copy()

    # Switching to 72 DPI updates Enhanced header and honestly resamples preview
    # while preserving exact preview dimensions for synced zoom/pan.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.set_selected_dpi(72)

    assert window.preview.original_header_label.text().startswith("Original (300 DPI, ")
    assert window.preview.enhanced_header_label.text().startswith("Enhanced (72 DPI, ")
    assert window.last_enhanced_rgb is not None
    assert window.last_enhanced_rgb.shape == high_dpi_preview.shape
    assert not np.array_equal(window.last_enhanced_rgb, high_dpi_preview)

    # Switching back to Original DPI and flipping to vector page 2 updates labels live.
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.set_selected_dpi(None)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.next_button, Qt.MouseButton.LeftButton)

    page2_dpi = window.current_page_original_dpi
    assert page2_dpi is None
    assert window.preview.original_header_label.text() == "Original (Vector)"
    assert window.preview.enhanced_header_label.text().startswith("Enhanced (200 DPI, ")
    assert "Vector" in window.dpi_combo.itemText(0)


def test_prev_10_and_next_10_navigation_clamps_to_document_bounds(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    """Prev 10 and Next 10 jump by 10 pages and clamp cleanly to [1, page_count]."""
    src = tmp_path / "fifteen_pages.pdf"
    doc = pymupdf.open()
    for idx in range(15):
        page = doc.new_page(width=200, height=260)
        page.insert_text(pymupdf.Point(20, 60), f"Page {idx + 1}", fontsize=14)
    doc.save(src)
    doc.close()

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.preserve_first_page_checkbox.setChecked(False)

    assert window.page_spinbox.value() == 1
    assert not window.prev_10_button.isEnabled()
    assert window.next_10_button.isEnabled()

    # 1 -> 11
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.next_10_button, Qt.MouseButton.LeftButton)
    assert window.page_spinbox.value() == 11
    assert window.prev_10_button.isEnabled()
    assert window.next_10_button.isEnabled()

    # 11 -> clamped to 15 (last page)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.next_10_button, Qt.MouseButton.LeftButton)
    assert window.page_spinbox.value() == 15
    assert not window.next_10_button.isEnabled()
    assert not window.next_button.isEnabled()

    # 15 -> 5
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.prev_10_button, Qt.MouseButton.LeftButton)
    assert window.page_spinbox.value() == 5
    assert window.prev_10_button.isEnabled()
    assert window.next_10_button.isEnabled()

    # 5 -> clamped to 1 (first page)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.mouseClick(window.prev_10_button, Qt.MouseButton.LeftButton)
    assert window.page_spinbox.value() == 1
    assert not window.prev_10_button.isEnabled()
    assert not window.prev_button.isEnabled()
