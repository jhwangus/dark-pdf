"""Background Qt workers for non-blocking preview enhancement and PDF export."""

from __future__ import annotations

import threading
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
