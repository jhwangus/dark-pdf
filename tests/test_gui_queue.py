"""Tests for the GUI batch queue model, JSON persistence, and execution."""

from __future__ import annotations

import io
import time
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest
from PIL import Image
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from dark_pdf.compressor import CompressionOptions
from dark_pdf.enhancer import EnhancementConfig
from dark_pdf.gui.main_window import MainWindow
from dark_pdf.gui.queue_model import QueueJob, load_queue_json, save_queue_json
from dark_pdf.pipeline import (
    CancelCheck,
    ExportCancelledError,
    ExportOptions,
    ProgressCallback,
)


def _create_scanned_pdf(path: Path, pages: int = 2, *, seed: int = 11) -> Path:
    """Create a multi-page 300 DPI scanned text PDF that compresses well."""
    rng = np.random.default_rng(seed)
    doc = pymupdf.open()
    for idx in range(pages):
        img = rng.integers(230, 242, size=(900, 600, 3), dtype=np.uint8)
        for y in range(100, 820, 60):
            cv2.putText(
                img,
                f"Queue Book Page {idx + 1} Line {y}",
                (30, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (18, 18, 18),
                2,
                cv2.LINE_AA,
            )
        with io.BytesIO() as buf:
            Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=92)
            page = doc.new_page(width=144, height=216)
            page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path


def _create_tiny_gradient_pdf(path: Path) -> Path:
    """Create a tiny low-quality JPEG PDF that inflates under re-encoding."""
    arr = np.zeros((160, 160, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(0, 255, 160, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(0, 255, 160, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    doc = pymupdf.open()
    with io.BytesIO() as buf:
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=10)
        page = doc.new_page(width=144, height=144)
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path


def _isolated_window(qtbot: QtBot, tmp_path: Path) -> MainWindow:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(settings=settings)
    qtbot.addWidget(window)
    window.show()
    return window


def test_queue_json_roundtrip_excludes_passwords(tmp_path: Path) -> None:
    """Saving and loading queue JSON preserves options and omits passwords."""
    enh_job = QueueJob(
        input_path=tmp_path / "a.pdf",
        output_path=tmp_path / "a_enhanced.pdf",
        mode="enhance",
        export_options=ExportOptions(
            dpi=200,
            enhancement=EnhancementConfig(
                page_lightness=0.5,
                text_darkness=0.6,
                flatten_shadows=True,
                shadow_strength=0.7,
                grayscale=True,
            ),
            page_range="2-10",
            skip_page_range="5",
            compression="compact",
            auto_grayscale=False,
            preserve_first_page=True,
        ),
        password="super-secret-password",
    )
    comp_job = QueueJob(
        input_path=tmp_path / "b.pdf",
        output_path=tmp_path / "b_mrc.pdf",
        mode="compress",
        compression_options=CompressionOptions(
            strategy="mrc",
            preset="sharp-text",
            mask_dpi=300,
            layer_dpi=100,
            grayscale=True,
            universal_jpeg=True,
            page_range="2-",
            skip_page_range="10-12",
            never_inflate=False,
            preserve_first_page=True,
            enhancement=EnhancementConfig(page_lightness=0.4, text_darkness=0.4),
        ),
        password="another-secret-password",
    )

    queue_file = tmp_path / "queue.json"
    save_queue_json([enh_job, comp_job], queue_file)

    raw_text = queue_file.read_text(encoding="utf-8")
    assert "super-secret-password" not in raw_text
    assert "another-secret-password" not in raw_text

    loaded = load_queue_json(queue_file)
    assert len(loaded) == 2
    assert loaded[0].mode == "enhance"
    assert loaded[0].password is None
    assert loaded[0].export_options == enh_job.export_options
    assert loaded[1].mode == "compress"
    assert loaded[1].password is None
    assert loaded[1].compression_options == comp_job.compression_options


def test_add_update_and_edit_queued_jobs_in_gui(qtbot: QtBot, tmp_path: Path) -> None:
    """Queuing updates duplicates in place and Edit restores exact settings."""
    book_a = _create_scanned_pdf(tmp_path / "book_a.pdf", pages=3, seed=1)
    book_b = _create_scanned_pdf(tmp_path / "book_b.pdf", pages=2, seed=2)

    window = _isolated_window(qtbot, tmp_path)

    # Default size-guard state: checked at 80%.
    assert window.queue_discard_checkbox.isChecked() is True
    assert window.queue_max_size_spinbox.value() == 80
    assert window.mode_tabs.tabText(2) == "Queue (0)"

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(book_a)

    assert window.add_enhance_queue_button.text() == "Add to Queue"
    window.page_range_input.setText("2-3")
    window.skip_page_range_input.setText("3")
    window.grayscale_checkbox.setChecked(True)

    assert window.add_current_to_queue("enhance") is True
    assert len(window.queue_jobs) == 1
    assert window.queue_jobs[0].output_path == tmp_path / "book_a_enhanced.pdf"
    assert window.mode_tabs.tabText(2) == "Queue (1)"
    assert window.add_enhance_queue_button.text() == "Update Queue"
    assert window.add_compress_queue_button.text() == "Update Queue"

    # Re-adding book_a in Compress mode updates the existing entry (no duplicate).
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.set_active_mode("compress")
    window.compress_page_range_input.setText("2-")
    window.compress_skip_page_range_input.setText("3")
    assert window.add_current_to_queue("compress") is True
    assert len(window.queue_jobs) == 1
    assert window.queue_jobs[0].mode == "compress"
    assert window.queue_jobs[0].output_path == tmp_path / "book_a_mrc.pdf"

    # Open book_b -> button reverts to Add to Queue, queuing gives 2 entries.
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        assert window.open_document(book_b)
    assert window.add_compress_queue_button.text() == "Add to Queue"
    assert window.add_current_to_queue("compress") is True
    assert len(window.queue_jobs) == 2
    assert window.mode_tabs.tabText(2) == "Queue (2)"

    # Editing queued job 0 reloads book_a and restores its queued Compress settings.
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        assert window.edit_queue_job(0) is True
    assert window.document_path == book_a
    assert window.mode_tabs.currentIndex() == 1
    assert window.compress_page_range_input.text() == "2-"
    assert window.compress_skip_page_range_input.text() == "3"

    # Save & load JSON round-trip through MainWindow.
    qfile = tmp_path / "saved_queue.json"
    assert window.save_queue_to_file(qfile) is True
    window.clear_queue()
    assert len(window.queue_jobs) == 0
    assert window.load_queue_from_file(qfile) is True
    assert len(window.queue_jobs) == 2


def test_queue_run_size_guard_error_continuation_and_skip_done(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """Queue executes sequentially, enforces 80% guard, continues past errors."""
    book_good = _create_scanned_pdf(tmp_path / "good.pdf", pages=2, seed=5)
    book_inflate = _create_tiny_gradient_pdf(tmp_path / "inflate.pdf")
    book_missing = tmp_path / "missing.pdf"

    window = _isolated_window(qtbot, tmp_path)

    # Queue book_good in Compress MRC (uncheck cover preserve so both pages compress).
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(book_good)
    with qtbot.waitSignal(window.preview_updated, timeout=8000):
        window.set_active_mode("compress")
    window.compress_preserve_first_page_checkbox.setChecked(False)
    assert window.add_current_to_queue("compress") is True

    # Queue a missing PDF directly via JSON load to verify error continuation.
    missing_json = tmp_path / "missing_job.json"
    save_queue_json(
        [
            QueueJob(
                input_path=book_missing,
                output_path=tmp_path / "missing_enhanced.pdf",
                mode="enhance",
                export_options=ExportOptions(),
            )
        ],
        missing_json,
    )
    assert window.load_queue_from_file(missing_json) is True

    # Queue book_inflate in Enhance mode at 300 DPI (will exceed 80% of tiny input).
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(book_inflate)
    window.set_active_mode("enhance")
    window.set_selected_dpi(300)
    assert window.add_current_to_queue("enhance") is True

    assert len(window.queue_jobs) == 3

    with qtbot.waitSignal(window.queue_finished, timeout=20000) as blocker:
        assert window.trigger_run_queue(confirm_overwrite=False) is True

    done, discarded, failed, canceled = blocker.args
    assert (done, discarded, failed, canceled) == (1, 1, 1, 0)
    assert (tmp_path / "good_mrc.pdf").is_file()
    assert not (tmp_path / "inflate_enhanced.pdf").exists()

    jobs = window.queue_jobs
    assert jobs[0].status == "done"
    assert jobs[1].status == "failed"
    assert jobs[2].status == "discarded"

    # Re-running skips done & discarded jobs and only retries the failed job.
    started_indices: list[int] = []
    window.queue_job_started.connect(started_indices.append)
    with qtbot.waitSignal(window.queue_finished, timeout=10000):
        assert window.trigger_run_queue(confirm_overwrite=False) is True
    assert started_indices == [1]

    # Clear Done removes both done and discarded, leaving only the failed job.
    assert window.clear_done_queue_jobs() == 2
    assert len(window.queue_jobs) == 1
    assert window.queue_jobs[0].input_path == book_missing


def test_queue_cancel_mid_run_leaves_remaining_pending(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancelling mid-run marks active job canceled and leaves later jobs pending."""
    book1 = _create_scanned_pdf(tmp_path / "b1.pdf", pages=1, seed=1)
    book2 = _create_scanned_pdf(tmp_path / "b2.pdf", pages=1, seed=2)

    def _slow_enhance(
        input_path: Path,
        output_path: Path,
        options: ExportOptions,
        *,
        password: str | None = None,
        progress_callback: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> Path:
        for _ in range(100):
            if is_cancelled is not None and is_cancelled():
                raise ExportCancelledError("Cancelled in test")
            time.sleep(0.01)
        return output_path

    monkeypatch.setattr("dark_pdf.gui.workers.enhance_pdf", _slow_enhance)

    window = _isolated_window(qtbot, tmp_path)
    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(book1)
    assert window.add_current_to_queue("enhance") is True

    with qtbot.waitSignal(window.preview_updated, timeout=5000):
        assert window.open_document(book2)
    assert window.add_current_to_queue("enhance") is True

    with qtbot.waitSignal(window.queue_finished, timeout=10000) as blocker:
        with qtbot.waitSignal(window.queue_job_started, timeout=5000):
            assert window.trigger_run_queue(confirm_overwrite=False) is True
        window.cancel_queue()

    done, discarded, failed, canceled = blocker.args
    assert (done, discarded, failed, canceled) == (0, 0, 0, 1)
    assert window.queue_jobs[0].status == "canceled"
    assert window.queue_jobs[1].status == "pending"
