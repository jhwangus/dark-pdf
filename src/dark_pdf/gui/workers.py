"""Background Qt workers for non-blocking preview enhancement and PDF export."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Signal

from dark_pdf.enhancer import EnhancementConfig, RGBImage, enhance_page_image
from dark_pdf.pipeline import ExportCancelledError, ExportOptions, enhance_pdf


class PreviewWorkerSignals(QObject):
    """Signals emitted by :class:`PreviewEnhancementWorker`."""

    finished = Signal(int, object)
    failed = Signal(int, str)


class PreviewEnhancementWorker(QRunnable):
    """Runs ``enhance_page_image`` off the UI thread with a request generation ID."""

    def __init__(
        self,
        request_id: int,
        original_rgb: RGBImage,
        config: EnhancementConfig,
        *,
        preview_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = PreviewWorkerSignals()
        self._request_id = request_id
        self._original_rgb = original_rgb
        self._config = config
        self._preview_scale = max(0.05, min(1.0, preview_scale))

    def run(self) -> None:
        """Enhance the cached page image and emit completion or error signals."""
        try:
            source = self._original_rgb
            orig_h, orig_w = source.shape[:2]
            if self._preview_scale < 0.999:
                scaled_w = max(1, int(round(orig_w * self._preview_scale)))
                scaled_h = max(1, int(round(orig_h * self._preview_scale)))
                working: RGBImage = np.asarray(
                    cv2.resize(
                        source, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA
                    ),
                    dtype=np.uint8,
                )
                enhanced_small = enhance_page_image(working, self._config)
                enhanced: RGBImage = np.asarray(
                    cv2.resize(
                        enhanced_small,
                        (orig_w, orig_h),
                        interpolation=cv2.INTER_LINEAR,
                    ),
                    dtype=np.uint8,
                )
            else:
                enhanced = enhance_page_image(source, self._config)
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(self._request_id, str(exc))
            return
        self.signals.finished.emit(self._request_id, enhanced)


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
