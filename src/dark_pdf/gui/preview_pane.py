"""Synchronized side-by-side PDF page preview widgets."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QImage, QKeyEvent, QPainter, QPixmap, QTransform, QWheelEvent
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from dark_pdf.enhancer import RGBImage

_MIN_ZOOM = 0.1
_MAX_ZOOM = 8.0
_ZOOM_STEP = 1.2


def _format_byte_size(num_bytes: int, *, approximate: bool = False) -> str:
    """Format a byte count as a compact human-readable KB or MB label."""
    prefix = "~" if approximate else ""
    if num_bytes >= 1024 * 1024:
        return f"{prefix}{num_bytes / (1024.0 * 1024.0):.1f} MB"
    kb = max(1, int(round(num_bytes / 1024.0)))
    return f"{prefix}{kb} KB"


def rgb_to_qpixmap(rgb: RGBImage) -> QPixmap:
    """Convert an ``(H, W, 3)`` ``uint8`` RGB array to a standalone ``QPixmap``.

    Args:
        rgb: Input RGB image array.

    Returns:
        Deep-copied ``QPixmap`` independent of the NumPy buffer lifetime.
    """
    contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _ = contiguous.shape
    bytes_per_line = width * 3
    qimage = QImage(
        contiguous.tobytes(),
        width,
        height,
        bytes_per_line,
        QImage.Format.Format_RGB888,
    ).copy()
    return QPixmap.fromImage(qimage)


class SyncedPageView(QGraphicsView):
    """Zoomable, pannable graphics view that emits sync events for a peer view."""

    view_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        self._scene.addItem(self._pixmap_item)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(Qt.GlobalColor.darkGray)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumSize(120, 120)

        self._syncing = False
        self._has_pixmap = False

        self.horizontalScrollBar().valueChanged.connect(self._on_scroll_changed)
        self.verticalScrollBar().valueChanged.connect(self._on_scroll_changed)

    def has_pixmap(self) -> bool:
        """Return whether a page image is currently loaded."""
        return self._has_pixmap

    def current_zoom(self) -> float:
        """Return the current horizontal zoom scale factor."""
        return float(self.transform().m11())

    def set_pixmap(self, pixmap: QPixmap, *, reset_view: bool = False) -> None:
        """Display ``pixmap``, optionally fitting it into the viewport.

        Args:
            pixmap: Page image to display.
            reset_view: When ``True``, reset zoom/scroll to fit the whole page.
                When ``False``, preserve the current zoom and pan position.
        """
        old_size = self._pixmap_item.pixmap().size()
        self._pixmap_item.setPixmap(pixmap)
        self._has_pixmap = not pixmap.isNull()
        self._scene.setSceneRect(QRectF(pixmap.rect()))

        if reset_view or old_size != pixmap.size():
            self.fit_to_page()

    def clear_pixmap(self) -> None:
        """Remove any loaded page image."""
        self._pixmap_item.setPixmap(QPixmap())
        self._has_pixmap = False
        self._scene.setSceneRect(QRectF())

    def fit_to_page(self) -> None:
        """Scale the view so the entire page fits inside the viewport."""
        if not self._has_pixmap:
            return
        rect = self._scene.sceneRect()
        if rect.isEmpty():
            return
        self._syncing = True
        try:
            self.resetTransform()
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        finally:
            self._syncing = False
        self.view_changed.emit()

    def fit_to_width(self) -> None:
        """Scale the view so the page width fills the viewport width."""
        if not self._has_pixmap:
            return
        rect = self._scene.sceneRect()
        viewport_w = max(1, self.viewport().width() - 20)
        if rect.width() <= 0:
            return
        scale_factor = max(_MIN_ZOOM, min(_MAX_ZOOM, viewport_w / rect.width()))
        self._syncing = True
        try:
            self.setTransform(QTransform.fromScale(scale_factor, scale_factor))
            self.verticalScrollBar().setValue(self.verticalScrollBar().minimum())
        finally:
            self._syncing = False
        self.view_changed.emit()

    def zoom_by(self, factor: float) -> None:
        """Multiply current zoom scale by ``factor`` within safe bounds.

        Args:
            factor: Multiplicative scale step (e.g., ``1.2`` or ``1 / 1.2``).
        """
        if not self._has_pixmap:
            return
        current = self.current_zoom()
        target = max(_MIN_ZOOM, min(_MAX_ZOOM, current * factor))
        if abs(target - current) < 1e-6:
            return
        self._syncing = True
        try:
            self.setTransform(QTransform.fromScale(target, target))
        finally:
            self._syncing = False
        self.view_changed.emit()

    def sync_from(self, other: SyncedPageView) -> None:
        """Mirror zoom transform and scrollbar offsets from ``other``."""
        if self._syncing or not self._has_pixmap:
            return
        self._syncing = True
        try:
            self.setTransform(other.transform())
            self.horizontalScrollBar().setValue(other.horizontalScrollBar().value())
            self.verticalScrollBar().setValue(other.verticalScrollBar().value())
        finally:
            self._syncing = False

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        """Zoom on mouse wheel when Ctrl is held; otherwise scroll normally."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta > 0:
                self.zoom_by(_ZOOM_STEP)
            elif delta < 0:
                self.zoom_by(1.0 / _ZOOM_STEP)
            event.accept()
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Let bare Left/Right arrow keys bubble up for document page navigation."""
        if event.modifiers() == Qt.KeyboardModifier.NoModifier and event.key() in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
        ):
            event.ignore()
            return
        super().keyPressEvent(event)

    def _on_scroll_changed(self, _value: int) -> None:
        """Broadcast scrollbar updates when initiated by this view."""
        if not self._syncing:
            self.view_changed.emit()


class SideBySidePreview(QWidget):
    """Side-by-side Original and Enhanced preview panes with synced zoom/pan."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.original_view = SyncedPageView(self)
        self.enhanced_view = SyncedPageView(self)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        orig_pane, self.original_header_label = self._wrap_pane(
            "Original", self.original_view
        )
        enh_pane, self.enhanced_header_label = self._wrap_pane(
            "Enhanced", self.enhanced_view
        )
        self._splitter.addWidget(orig_pane)
        self._splitter.addWidget(enh_pane)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 1)

        self.page_header_label = QLabel("", self)
        self.page_header_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_header_label.setStyleSheet(
            "font-weight: 700; font-size: 12px; padding: 2px 6px;"
        )
        self.page_header_label.hide()

        self._empty_label = QLabel(
            "Open a PDF or drag and drop a .pdf file here to preview.",
            self,
        )
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setWordWrap(True)
        self._empty_label.setStyleSheet("color: #666; font-size: 14px; padding: 24px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.page_header_label)
        layout.addWidget(self._empty_label)
        layout.addWidget(self._splitter, stretch=1)
        self._splitter.hide()

        self.original_view.view_changed.connect(self._sync_from_original)
        self.enhanced_view.view_changed.connect(self._sync_from_enhanced)

    @staticmethod
    def _wrap_pane(title: str, view: SyncedPageView) -> tuple[QWidget, QLabel]:
        """Wrap a page view with a compact header label."""
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        header = QLabel(title, container)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setStyleSheet("font-weight: 600; padding: 2px;")
        layout.addWidget(header)
        layout.addWidget(view, stretch=1)
        return container, header

    def set_dpi_labels(
        self,
        original_dpi: int | None,
        enhanced_dpi: int,
        *,
        original_bytes: int | None = None,
        enhanced_bytes: int | None = None,
        enhanced_bytes_approximate: bool = False,
    ) -> None:
        """Update the Original and Enhanced pane headers with DPI and size info.

        Args:
            original_dpi: Detected original DPI of the active page, or ``None``
                for a pure vector page.
            enhanced_dpi: Effective export DPI for the active page.
            original_bytes: Stored byte size of the source page's dominant
                raster image, if available.
            enhanced_bytes: Estimated exported byte size of the enhanced page,
                if available.
            enhanced_bytes_approximate: When ``True``, prefix enhanced size
                with ``~`` to indicate a scaled estimate.
        """
        if original_dpi is not None and original_bytes is not None:
            orig_text = (
                f"Original ({original_dpi} DPI, {_format_byte_size(original_bytes)})"
            )
        elif original_dpi is not None:
            orig_text = f"Original ({original_dpi} DPI)"
        else:
            orig_text = "Original (Vector)"

        if enhanced_bytes is not None:
            size_str = _format_byte_size(
                enhanced_bytes, approximate=enhanced_bytes_approximate
            )
            enh_text = f"Enhanced ({enhanced_dpi} DPI, {size_str})"
        else:
            enh_text = f"Enhanced ({enhanced_dpi} DPI)"

        self.original_header_label.setText(orig_text)
        self.enhanced_header_label.setText(enh_text)

    def set_compress_labels(
        self,
        original_dpi: int | None,
        *,
        original_bytes: int | None = None,
        compressed_bytes: int | None = None,
        detail_label: str = "",
    ) -> None:
        """Update pane headers for Compress mode with real byte size and savings.

        Args:
            original_dpi: Detected original DPI of the active page, or ``None``
                for a born-digital vector page.
            original_bytes: Source page's stored raster byte size, if available.
            compressed_bytes: Actual compressed byte size from the live preview
                round-trip, if available.
            detail_label: Concise strategy label
                (e.g., ``"2-Layer MRC (300/100 DPI)"``).
        """
        if original_dpi is not None and original_bytes is not None:
            orig_text = (
                f"Original ({original_dpi} DPI, {_format_byte_size(original_bytes)})"
            )
        elif original_dpi is not None:
            orig_text = f"Original ({original_dpi} DPI)"
        else:
            orig_text = "Original (Vector)"

        parts: list[str] = []
        if detail_label:
            parts.append(detail_label)
        if compressed_bytes is not None and compressed_bytes > 0:
            parts.append(_format_byte_size(compressed_bytes))
            if original_bytes is not None and original_bytes > 0:
                pct = (
                    float(original_bytes - compressed_bytes) / float(original_bytes)
                ) * 100.0
                sign = "-" if pct >= 0 else "+"
                parts.append(f"{sign}{abs(pct):.0f}%")

        comp_text = f"Compressed ({', '.join(parts)})" if parts else "Compressed"
        self.original_header_label.setText(orig_text)
        self.enhanced_header_label.setText(comp_text)

    def set_original_image(self, rgb: RGBImage, *, reset_view: bool = True) -> None:
        """Display the original rendered page image."""
        self._empty_label.hide()
        self._splitter.show()
        pixmap = rgb_to_qpixmap(rgb)
        self.original_view.set_pixmap(pixmap, reset_view=reset_view)

    def set_enhanced_image(self, rgb: RGBImage, *, reset_view: bool = False) -> None:
        """Display the enhanced page image while preserving active zoom/pan."""
        self._empty_label.hide()
        self._splitter.show()
        pixmap = rgb_to_qpixmap(rgb)
        self.enhanced_view.set_pixmap(pixmap, reset_view=reset_view)
        if not reset_view and self.original_view.has_pixmap():
            self.enhanced_view.sync_from(self.original_view)

    def set_page_number(self, page_number: int, total_pages: int) -> None:
        """Display the active 1-based page number directly above the preview panes."""
        self.page_header_label.setText(f"Page {page_number} of {total_pages}")
        self.page_header_label.show()

    def clear(self) -> None:
        """Clear both panes and restore the empty-state prompt."""
        self.original_view.clear_pixmap()
        self.enhanced_view.clear_pixmap()
        self.page_header_label.setText("")
        self.page_header_label.hide()
        self.original_header_label.setText("Original")
        self.enhanced_header_label.setText("Enhanced")
        self._splitter.hide()
        self._empty_label.show()

    def fit_to_page(self) -> None:
        """Fit both views to the full page."""
        self.original_view.fit_to_page()
        self.enhanced_view.sync_from(self.original_view)

    def fit_to_width(self) -> None:
        """Fit both views to page width."""
        self.original_view.fit_to_width()
        self.enhanced_view.sync_from(self.original_view)

    def zoom_in(self) -> None:
        """Zoom both views in one step."""
        self.original_view.zoom_by(_ZOOM_STEP)

    def zoom_out(self) -> None:
        """Zoom both views out one step."""
        self.original_view.zoom_by(1.0 / _ZOOM_STEP)

    def _sync_from_original(self) -> None:
        self.enhanced_view.sync_from(self.original_view)

    def _sync_from_enhanced(self) -> None:
        self.original_view.sync_from(self.enhanced_view)
