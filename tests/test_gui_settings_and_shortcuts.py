"""Offscreen pytest-qt tests for QSettings persistence and keyboard shortcuts."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from dark_pdf.enhancer import PRESETS
from dark_pdf.gui.main_window import MainWindow


def _create_sample_pdf(path: Path, pages: int = 3) -> Path:
    doc = pymupdf.open()
    for idx in range(pages):
        page = doc.new_page(width=400, height=500)
        page.draw_rect(page.rect, color=(0.8, 0.8, 0.8), fill=(0.8, 0.8, 0.8))
        page.insert_text(
            pymupdf.Point(50, 100),
            f"Shortcut Page {idx + 1}",
            fontsize=16,
            fontname="helv",
            color=(0.3, 0.3, 0.3),
        )
    doc.save(path)
    doc.close()
    return path


def test_settings_persist_geometry_folder_controls_preset_and_dpi(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ini_path = tmp_path / "app_settings.ini"
    pdf_dir = tmp_path / "docs_folder"
    pdf_dir.mkdir()
    pdf_path = _create_sample_pdf(pdf_dir / "book.pdf", pages=2)

    # Session 1: configure preset, DPI, size, and open a PDF, then close.
    settings_one = QSettings(str(ini_path), QSettings.Format.IniFormat)
    window_one = MainWindow(settings=settings_one)
    qtbot.addWidget(window_one)
    window_one.resize(1280, 710)
    window_one.show()

    with qtbot.waitSignal(window_one.preview_updated, timeout=5000):
        assert window_one.open_document(pdf_path)

    with qtbot.waitSignal(window_one.preview_updated, timeout=5000):
        window_one.apply_preset("high-contrast")

    window_one.set_selected_dpi(300)
    window_one.set_selected_compression("gray4")
    window_one.auto_grayscale_checkbox.setChecked(False)
    assert window_one.active_preset == "high-contrast"
    assert window_one.preset_buttons["high-contrast"].isChecked()
    expected_geometry = window_one.saveGeometry()
    assert window_one.size().height() == 710
    window_one.close()

    # Session 2: reopen with same settings file -> everything is restored.
    settings_two = QSettings(str(ini_path), QSettings.Format.IniFormat)
    assert settings_two.value("window/geometry") == expected_geometry
    window_two = MainWindow(settings=settings_two)
    qtbot.addWidget(window_two)
    window_two.show()

    assert window_two.size().height() == 710
    assert window_two.last_open_dir == str(pdf_dir)
    assert window_two.current_config() == PRESETS["high-contrast"]
    assert window_two.active_preset == "high-contrast"
    assert window_two.preset_buttons["high-contrast"].isChecked()
    assert window_two.selected_dpi() == 300
    assert window_two.selected_compression() == "gray4"
    assert window_two.auto_grayscale_checkbox.isChecked() is False

    # Open dialog starts in the persisted last_open_dir.
    seen_dirs: list[str] = []

    def fake_open_dialog(
        _parent: object, _caption: str, start_dir: str, _filter: str
    ) -> tuple[str, str]:
        seen_dirs.append(start_dir)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", fake_open_dialog)
    window_two._on_open_clicked()
    assert seen_dirs == [str(pdf_dir)]

    # Modifying a slider manually clears the active preset and persists custom values,
    # and switching back to Original DPI persists "original" across sessions.
    window_two.lightness_slider.setValue(72)
    window_two.grayscale_checkbox.setChecked(True)
    window_two.set_selected_dpi(None)
    assert not window_two.preset_buttons["high-contrast"].isChecked()
    window_two.close()

    settings_three = QSettings(str(ini_path), QSettings.Format.IniFormat)
    window_three = MainWindow(settings=settings_three)
    qtbot.addWidget(window_three)
    assert window_three.active_preset is None
    assert window_three.current_config().page_lightness == pytest.approx(0.72)
    assert window_three.current_config().grayscale is True
    assert window_three.selected_dpi() is None


def test_keyboard_shortcuts_open_export_fit_and_page_navigation(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _create_sample_pdf(tmp_path / "shortcuts.pdf", pages=3)
    out_path = tmp_path / "shortcuts_out.pdf"

    window = MainWindow()
    qtbot.addWidget(window)
    window.resize(1000, 700)
    window.show()

    # Ctrl+O invokes the Open PDF dialog and loads the selected file.
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: (str(pdf_path), "PDF Files (*.pdf)"),
    )
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        window.open_shortcut.activated.emit()

    assert window.document_path == pdf_path
    assert window.current_page_index == 0

    # Right / Left navigate pages when focus is on the window or preview pane.
    window.preview.original_view.setFocus()
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.keyClick(window.preview.original_view, Qt.Key.Key_Right)
    assert window.current_page_index == 1

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        qtbot.keyClick(window.preview.original_view, Qt.Key.Key_Left)
    assert window.current_page_index == 0

    # When typing inside the page-range text input, Right/Left do NOT turn pages.
    window.page_range_input.setText("1-2")
    window.page_range_input.setFocus()
    qtbot.keyClick(window.page_range_input, Qt.Key.Key_Left)
    qtbot.keyClick(window.page_range_input, Qt.Key.Key_Right)
    assert window.current_page_index == 0
    window.page_range_input.clear()

    # Ctrl+0 resets zoom back to Fit Page.
    fit_zoom = window.preview.original_view.current_zoom()
    window.preview.zoom_in()
    assert window.preview.original_view.current_zoom() > fit_zoom
    window.fit_shortcut.activated.emit()
    assert window.preview.original_view.current_zoom() == pytest.approx(
        fit_zoom, rel=1e-2
    )

    # Ctrl+S triggers Save As export.
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(out_path), "PDF Files (*.pdf)"),
    )
    with qtbot.waitSignal(window.export_finished, timeout=10000):
        window.export_shortcut.activated.emit()

    assert out_path.is_file()
