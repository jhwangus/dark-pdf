"""Offscreen pytest-qt tests for GUI export, DPI, page range, auth, and cancel."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest
from numpy.typing import NDArray
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
from pytestqt.qtbot import QtBot

from dark_pdf.gui.main_window import MainWindow
from dark_pdf.pipeline import (
    CancelCheck,
    ExportOptions,
    ProgressCallback,
)
from dark_pdf.pipeline import (
    enhance_pdf as real_enhance_pdf,
)


def _create_three_page_pdf(path: Path) -> Path:
    """Create a 3-page synthetic PDF with gray backgrounds and selectable text."""
    doc = pymupdf.open()
    gray = (195 / 255, 195 / 255, 195 / 255)
    for idx in range(3):
        page = doc.new_page(width=400, height=500)
        page.draw_rect(page.rect, color=gray, fill=gray)
        page.insert_text(
            pymupdf.Point(50, 120),
            f"Export Page {idx + 1}",
            fontsize=18,
            fontname="helv",
            color=(0.3, 0.3, 0.3),
        )
    doc.save(path)
    doc.close()
    return path


def _render_rgb(path: Path, page_index: int = 0, dpi: int = 72) -> NDArray[np.uint8]:
    with pymupdf.open(path) as doc:
        pix = doc[page_index].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )


def _mean_luminance(rgb: NDArray[np.uint8]) -> float:
    arr = rgb.astype(np.float64)
    return float(
        np.mean(0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2])
    )


def test_export_save_as_defaults_name_propagates_dpi_and_page_range(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _create_three_page_pdf(tmp_path / "report.pdf")
    expected_default = tmp_path / "report_enhanced.pdf"
    chosen_output = tmp_path / "custom_out.pdf"

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)

    assert window.selected_dpi() is None

    # Choose 150 DPI and page range "1" (uncheck cover preservation to enhance page 1).
    window.preserve_first_page_checkbox.setChecked(False)
    window.set_selected_dpi(150)
    window.page_range_input.setText("1")
    window.lightness_slider.setValue(60)

    captured_suggested: list[str] = []

    def fake_save_dialog(
        _parent: object,
        _caption: str,
        dir_arg: str,
        _filter: str,
    ) -> tuple[str, str]:
        captured_suggested.append(dir_arg)
        return str(chosen_output), "PDF Files (*.pdf)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake_save_dialog)

    progress_events: list[tuple[int, int]] = []
    window.export_progress.connect(lambda c, t: progress_events.append((c, t)))

    with qtbot.waitSignal(window.export_finished, timeout=10000) as blocker:
        qtbot.mouseClick(window.export_button, Qt.MouseButton.LeftButton)

    assert captured_suggested == [str(expected_default)]
    assert Path(blocker.args[0]) == chosen_output.resolve()
    assert progress_events == [(1, 3), (2, 3), (3, 3)]
    assert not window.is_exporting
    assert window.export_button.isEnabled()

    with pymupdf.open(chosen_output) as out_doc:
        assert len(out_doc) == 3
        # Page 1 embedded image matches 150 DPI (~833x1042 px for 400x500 pt).
        img_xref = out_doc[0].get_images()[0][0]
        img_info = out_doc.extract_image(img_xref)
        assert abs(img_info["width"] - int(round(400 * 150 / 72))) <= 2

    assert _mean_luminance(_render_rgb(chosen_output, 0)) > (
        _mean_luminance(_render_rgb(src, 0)) + 25.0
    )
    assert np.array_equal(_render_rgb(src, 1), _render_rgb(chosen_output, 1))
    assert np.array_equal(_render_rgb(src, 2), _render_rgb(chosen_output, 2))


def test_export_rejects_invalid_page_range_and_overwrite_of_input(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _create_three_page_pdf(tmp_path / "guard.pdf")
    warnings: list[tuple[str, str]] = []

    def fake_warning(
        _parent: object, title: str, msg: str
    ) -> QMessageBox.StandardButton:
        warnings.append((title, msg))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "warning", fake_warning)

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)

    # 1. Invalid page range fails fast with a warning before Save As dialog opens.
    window.page_range_input.setText("3-1")
    dialog_called = False

    def fail_if_called(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
        nonlocal dialog_called
        dialog_called = True
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fail_if_called)
    assert window.trigger_export() is False
    assert dialog_called is False
    assert any("Invalid Page Range" in title for title, _ in warnings)

    # 2. Choosing the open input path itself in Save As is rejected safely.
    warnings.clear()
    window.page_range_input.clear()
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(src), "PDF Files (*.pdf)"),
    )
    assert window.trigger_export() is False
    assert any("Cannot Overwrite Original" in title for title, _ in warnings)


def test_encrypted_pdf_password_prompt_cancel_retry_and_unlocked_export(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = _create_three_page_pdf(tmp_path / "plain.pdf")
    secret = tmp_path / "locked.pdf"
    exported = tmp_path / "locked_enhanced.pdf"

    with pymupdf.open(plain) as doc:
        doc.save(
            secret,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="correct-horse",
            owner_pw="owner-key",
        )

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    # Case 1: User cancels password prompt -> returns False cleanly without loading.
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        lambda *_args, **_kwargs: ("", False),
    )
    assert window.open_document(secret) is False
    assert window.document_path is None

    # Case 2: Wrong password first, then right password -> opens & exports unlocked.
    responses = iter([("wrong-pw", True), ("correct-horse", True)])
    prompts_seen: list[str] = []

    def fake_get_text(
        _parent: object,
        _title: str,
        label: str,
        *_rest: Any,
    ) -> tuple[str, bool]:
        prompts_seen.append(label)
        return next(responses)

    monkeypatch.setattr(QInputDialog, "getText", fake_get_text)

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(secret) is True

    assert len(prompts_seen) == 2
    assert "Incorrect password" in prompts_seen[1]
    assert window.page_count == 3

    with qtbot.waitSignal(window.export_finished, timeout=10000):
        assert window.start_export(exported)

    with pymupdf.open(exported) as unlocked:
        assert not unlocked.needs_pass
        assert len(unlocked) == 3
        assert "Export Page 1" in unlocked[0].get_text("text")


def test_export_cancellation_aborts_and_leaves_no_partial_file(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = _create_three_page_pdf(tmp_path / "cancel_me.pdf")
    out_dir = tmp_path / "cancel_out"
    dst = out_dir / "aborted.pdf"

    # Slow down per-page progress so the UI Cancel button reliably fires mid-run.
    def slow_enhance_pdf(
        input_path: Path | str,
        output_path: Path | str,
        options: ExportOptions | None = None,
        *,
        password: str | None = None,
        progress_callback: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> Path:
        def wrapped_progress(done: int, total: int) -> None:
            if progress_callback is not None:
                progress_callback(done, total)
            time.sleep(0.15)

        return real_enhance_pdf(
            input_path,
            output_path,
            options,
            password=password,
            progress_callback=wrapped_progress,
            is_cancelled=is_cancelled,
        )

    monkeypatch.setattr("dark_pdf.gui.workers.enhance_pdf", slow_enhance_pdf)

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)

    def cancel_on_first_page(done: int, _total: int) -> None:
        if done == 1:
            qtbot.mouseClick(window.cancel_export_button, Qt.MouseButton.LeftButton)

    window.export_progress.connect(cancel_on_first_page)

    with qtbot.waitSignal(window.export_cancelled, timeout=10000):
        assert window.start_export(dst)

    assert not window.is_exporting
    assert window.export_button.isEnabled()
    assert not dst.exists()
    assert list(out_dir.glob("*.tmp.pdf")) == []


def test_two_consecutive_gui_exports_succeed_and_lock_navigation(
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    src = _create_three_page_pdf(tmp_path / "twice.pdf")
    out1 = tmp_path / "twice_1.pdf"
    out2 = tmp_path / "twice_2.pdf"

    window = MainWindow()
    qtbot.addWidget(window)
    window.show()

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(src)

    nav_locked_during_export: list[bool] = []

    def check_nav_locked(_done: int, _total: int) -> None:
        nav_locked_during_export.append(
            not window.next_button.isEnabled()
            and not window.prev_button.isEnabled()
            and not window.page_spinbox.isEnabled()
        )

    window.export_progress.connect(check_nav_locked)

    with qtbot.waitSignal(window.export_finished, timeout=10000):
        assert window.start_export(out1, options=ExportOptions(dpi=100))

    assert nav_locked_during_export and all(nav_locked_during_export)
    assert window.next_button.isEnabled()
    assert window.page_spinbox.isEnabled()
    assert out1.is_file()

    with qtbot.waitSignal(window.export_finished, timeout=10000):
        assert window.start_export(out2, options=ExportOptions(dpi=100))

    assert out2.is_file()
    assert not window.is_exporting
    assert window.export_button.isEnabled()
