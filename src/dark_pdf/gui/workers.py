"""Background Qt workers for non-blocking preview enhancement and PDF export."""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Signal

from dark_pdf.compression import (
    CompressionMode,
    apply_quantization_preview,
    estimate_export_page_bytes,
)
from dark_pdf.compressor import (
    CompressionOptions,
    compress_pdf,
    preview_compress_page,
)
from dark_pdf.enhancer import EnhancementConfig, RGBImage, enhance_page_image
from dark_pdf.gui.queue_model import QueueJob
from dark_pdf.pipeline import ExportCancelledError, ExportOptions, enhance_pdf


class PreviewWorkerSignals(QObject):
    """Signals emitted by :class:`PreviewEnhancementWorker`."""

    finished = Signal(int, object, int, bool)
    failed = Signal(int, str)


class PreviewEnhancementWorker(QRunnable):
    """Runs page enhancement, preview quantization, and size estimation off-thread."""

    def __init__(
        self,
        request_id: int,
        original_rgb: RGBImage,
        config: EnhancementConfig,
        *,
        preview_dpi: int = 150,
        target_export_dpi: int = 200,
        compression: CompressionMode = "match",
        auto_grayscale: bool = True,
        original_page_bytes: int | None = None,
        mrc_in_place: bool = False,
        mrc_mask_bytes: int = 0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = PreviewWorkerSignals()
        self._request_id = request_id
        self._original_rgb = original_rgb
        self._config = config
        self._preview_dpi = max(1, preview_dpi)
        self._target_export_dpi = max(1, target_export_dpi)
        self._compression: CompressionMode = compression
        self._auto_grayscale = auto_grayscale
        self._original_page_bytes = original_page_bytes
        self._mrc_in_place = mrc_in_place
        self._mrc_mask_bytes = max(0, mrc_mask_bytes)

    def run(self) -> None:
        """Enhance, quantize for preview, estimate exported bytes, and emit signals."""
        try:
            source = self._original_rgb
            orig_h, orig_w = source.shape[:2]
            preview_scale = min(1.0, self._target_export_dpi / float(self._preview_dpi))
            eff_preview_dpi = min(self._preview_dpi, self._target_export_dpi)

            if preview_scale < 0.999:
                scaled_w = max(1, int(round(orig_w * preview_scale)))
                scaled_h = max(1, int(round(orig_h * preview_scale)))
                working: RGBImage = np.asarray(
                    cv2.resize(
                        source, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA
                    ),
                    dtype=np.uint8,
                )
                enhanced_native = enhance_page_image(working, self._config)
                quantized_native = apply_quantization_preview(
                    enhanced_native,
                    self._compression,
                    grayscale=self._config.grayscale,
                )
                upscale_interp = (
                    cv2.INTER_NEAREST
                    if self._compression in ("bw1", "gray4")
                    else cv2.INTER_LINEAR
                )
                preview_rgb: RGBImage = np.asarray(
                    cv2.resize(
                        quantized_native,
                        (orig_w, orig_h),
                        interpolation=upscale_interp,
                    ),
                    dtype=np.uint8,
                )
            else:
                enhanced_native = enhance_page_image(source, self._config)
                preview_rgb = apply_quantization_preview(
                    enhanced_native,
                    self._compression,
                    grayscale=self._config.grayscale,
                )

            if self._mrc_in_place and self._original_page_bytes is not None:
                non_mask = max(0, self._original_page_bytes - self._mrc_mask_bytes)
                factor_by_mode: dict[str, float] = {
                    "match": 0.90,
                    "high": 1.10,
                    "balanced": 0.85,
                    "compact": 0.70,
                }
                factor = factor_by_mode.get(self._compression, 0.90)
                estimated_bytes = self._mrc_mask_bytes + int(round(non_mask * factor))
                is_approx = True
            else:
                estimated_bytes, is_approx = estimate_export_page_bytes(
                    enhanced_native,
                    preview_dpi=eff_preview_dpi,
                    target_export_dpi=self._target_export_dpi,
                    mode=self._compression,
                    grayscale=self._config.grayscale,
                    auto_grayscale=self._auto_grayscale,
                    original_page_bytes=self._original_page_bytes,
                )
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(self._request_id, str(exc))
            return
        self.signals.finished.emit(
            self._request_id, preview_rgb, estimated_bytes, is_approx
        )


class ExportWorkerSignals(QObject):
    """Signals emitted by :class:`PdfExportWorker`."""

    progress = Signal(int, int)
    finished = Signal(str)
    cancelled = Signal()
    failed = Signal(str)


class PdfExportWorker(QRunnable):
    """Runs ``enhance_pdf`` off the UI thread with streaming progress and cancel."""

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        options: ExportOptions,
        *,
        password: str | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = ExportWorkerSignals()
        self._input_path = input_path
        self._output_path = output_path
        self._options = options
        self._password = password
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the in-progress export."""
        self._cancel_event.set()

    def run(self) -> None:
        """Execute PDF export and emit progress, completion, cancellation, or error."""
        try:
            saved_path = enhance_pdf(
                self._input_path,
                self._output_path,
                self._options,
                password=self._password,
                progress_callback=self._on_progress,
                is_cancelled=self._cancel_event.is_set,
            )
        except ExportCancelledError:
            self.signals.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(str(saved_path))

    def _on_progress(self, completed: int, total: int) -> None:
        self.signals.progress.emit(completed, total)


class PreviewCompressionSignals(QObject):
    """Signals emitted by :class:`PreviewCompressionWorker`."""

    finished = Signal(int, object, int, str, bool)
    failed = Signal(int, str)


class PreviewCompressionWorker(QRunnable):
    """Runs real single-page compression off-thread for WYSIWYG preview."""

    def __init__(
        self,
        request_id: int,
        input_path: Path,
        page_index: int,
        options: CompressionOptions,
        *,
        password: str | None = None,
        preview_dpi: int = 150,
        show_mask_overlay: bool = False,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = PreviewCompressionSignals()
        self._request_id = request_id
        self._input_path = input_path
        self._page_index = page_index
        self._options = options
        self._password = password
        self._preview_dpi = max(1, preview_dpi)
        self._show_mask_overlay = show_mask_overlay

    def run(self) -> None:
        """Compress the active page into memory and emit rendered RGB + size."""
        try:
            result = preview_compress_page(
                self._input_path,
                self._page_index,
                self._options,
                password=self._password,
                preview_dpi=self._preview_dpi,
                show_mask_overlay=self._show_mask_overlay,
            )
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(self._request_id, str(exc))
            return
        self.signals.finished.emit(
            self._request_id,
            result.preview_rgb,
            result.compressed_bytes,
            result.detail_label,
            result.has_mrc_mask,
        )


class CompressWorkerSignals(QObject):
    """Signals emitted by :class:`PdfCompressWorker`."""

    progress = Signal(int, int)
    finished = Signal(object)
    cancelled = Signal()
    failed = Signal(str)


class PdfCompressWorker(QRunnable):
    """Runs ``compress_pdf`` off the UI thread with progress and cancellation."""

    def __init__(
        self,
        input_path: Path,
        output_path: Path,
        options: CompressionOptions,
        *,
        password: str | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = CompressWorkerSignals()
        self._input_path = input_path
        self._output_path = output_path
        self._options = options
        self._password = password
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the in-progress compression."""
        self._cancel_event.set()

    def run(self) -> None:
        """Execute PDF compression and emit progress, stats, cancel, or error."""
        try:
            stats = compress_pdf(
                self._input_path,
                self._output_path,
                self._options,
                password=self._password,
                progress_callback=self._on_progress,
                is_cancelled=self._cancel_event.is_set,
            )
        except ExportCancelledError:
            self.signals.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(str(exc))
            return
        self.signals.finished.emit(stats)

    def _on_progress(self, completed: int, total: int) -> None:
        self.signals.progress.emit(completed, total)


def _format_size_short(num_bytes: int) -> str:
    """Format a byte count compactly for queue status details."""
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.0f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"


class QueueWorkerSignals(QObject):
    """Signals emitted by :class:`PdfQueueWorker`."""

    job_started = Signal(int)
    job_progress = Signal(int, int, int)
    job_finished = Signal(int, str, str)
    queue_finished = Signal(int, int, int, int)


class PdfQueueWorker(QRunnable):
    """Runs queued enhance/compress PDF jobs sequentially off the UI thread."""

    def __init__(
        self,
        jobs: list[tuple[int, QueueJob]],
        *,
        max_size_percent: float | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = QueueWorkerSignals()
        self._jobs = jobs
        self._max_size_percent = max_size_percent
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation of the active job and queue."""
        self._cancel_event.set()

    def run(self) -> None:
        """Execute queued jobs in order and emit per-job and summary signals."""
        done_count = 0
        discarded_count = 0
        failed_count = 0
        canceled_count = 0

        for job_index, job in self._jobs:
            if self._cancel_event.is_set():
                break

            self.signals.job_started.emit(job_index)
            if not job.input_path.is_file():
                failed_count += 1
                self.signals.job_finished.emit(
                    job_index,
                    "failed",
                    f"Source PDF not found: {job.input_path.name}",
                )
                continue

            tmp_path: Path | None = None
            try:
                orig_bytes = job.input_path.stat().st_size
                job.output_path.parent.mkdir(parents=True, exist_ok=True)
                fd, raw_tmp = tempfile.mkstemp(
                    prefix=".darkpdf_queue_",
                    suffix=".pdf",
                    dir=str(job.output_path.parent),
                )
                os.close(fd)
                tmp_path = Path(raw_tmp)

                def _on_page_progress(
                    completed: int,
                    total: int,
                    idx: int = job_index,
                ) -> None:
                    self.signals.job_progress.emit(idx, completed, total)

                if job.mode == "enhance" and job.export_options is not None:
                    opts = replace(
                        job.export_options,
                        discard_if_larger=False,
                        max_output_ratio=None,
                    )
                    enhance_pdf(
                        job.input_path,
                        tmp_path,
                        opts,
                        password=job.password,
                        progress_callback=_on_page_progress,
                        is_cancelled=self._cancel_event.is_set,
                    )
                elif job.mode == "compress" and job.compression_options is not None:
                    copts = replace(
                        job.compression_options,
                        discard_if_larger=False,
                        max_output_ratio=None,
                    )
                    compress_pdf(
                        job.input_path,
                        tmp_path,
                        copts,
                        password=job.password,
                        progress_callback=_on_page_progress,
                        is_cancelled=self._cancel_event.is_set,
                    )
                else:
                    raise ValueError(f"Invalid queue job configuration: {job.mode!r}")

                out_bytes = tmp_path.stat().st_size
                ratio_pct = (out_bytes / orig_bytes) * 100.0 if orig_bytes > 0 else 0.0
                size_span = (
                    f"{_format_size_short(orig_bytes)} → "
                    f"{_format_size_short(out_bytes)}"
                )

                if (
                    self._max_size_percent is not None
                    and orig_bytes > 0
                    and ratio_pct > self._max_size_percent
                ):
                    tmp_path.unlink(missing_ok=True)
                    tmp_path = None
                    discarded_count += 1
                    self.signals.job_finished.emit(
                        job_index,
                        "discarded",
                        f"{ratio_pct:.0f}% > {self._max_size_percent:.0f}% "
                        f"({size_span})",
                    )
                else:
                    os.replace(tmp_path, job.output_path)
                    tmp_path = None
                    done_count += 1
                    delta_pct = ratio_pct - 100.0
                    self.signals.job_finished.emit(
                        job_index,
                        "done",
                        f"{delta_pct:+.0f}% ({size_span})",
                    )
            except ExportCancelledError:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                canceled_count += 1
                self.signals.job_finished.emit(
                    job_index,
                    "canceled",
                    "Canceled by user",
                )
                break
            except Exception as exc:  # noqa: BLE001
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
                failed_count += 1
                self.signals.job_finished.emit(job_index, "failed", str(exc))

        self.signals.queue_finished.emit(
            done_count, discarded_count, failed_count, canceled_count
        )
