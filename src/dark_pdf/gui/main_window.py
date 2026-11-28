"""Main PySide6 desktop window for Dark PDF."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymupdf
from PySide6.QtCore import QByteArray, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QKeyEvent,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dark_pdf.cli import default_output_path
from dark_pdf.compression import COMPRESSION_LABELS, CompressionMode
from dark_pdf.enhancer import (
    PRESET_LABELS,
    PRESETS,
    EnhancementConfig,
    PresetName,
    RGBImage,
)
from dark_pdf.gui.preview_pane import SideBySidePreview
from dark_pdf.gui.workers import PdfExportWorker, PreviewEnhancementWorker
from dark_pdf.pipeline import (
    DEFAULT_VECTOR_DPI,
    ExportOptions,
    PdfAuthenticationError,
    detect_page_mrc_mask_bytes,
    detect_page_original_dpi,
    detect_page_original_image_bytes,
    is_mrc_page,
    open_pdf,
    parse_page_range,
    render_page_rgb,
)

_PREVIEW_DPI = 150
_DEBOUNCE_MS = 80
_SETTINGS_ORG = "DarkPDF"
_SETTINGS_APP = "Dark PDF"

DPI_OPTIONS: tuple[tuple[str, int | None], ...] = (
    ("Original DPI", None),
    ("72 DPI — Draft", 72),
    ("96 DPI — Screen", 96),
    ("120 DPI — Compact", 120),
    ("150 DPI — Smaller", 150),
    ("200 DPI — Balanced", 200),
    ("300 DPI — Print Quality", 300),
)
_ORIGINAL_DPI_SETTING = "original"


def _read_bool_setting(settings: QSettings, key: str, default: bool) -> bool:
    """Safely read a boolean value from ``QSettings``."""
    raw = settings.value(key)
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    return default


def _read_float_setting(
    settings: QSettings,
    key: str,
    default: float,
    *,
    min_value: float = 0.0,
    max_value: float = 1.0,
) -> float:
    """Safely read and clamp a float value from ``QSettings``."""
    raw = settings.value(key)
    if raw is None:
        return default
    try:
        parsed = float(str(raw))
    except ValueError:
        return default
    return max(min_value, min(max_value, parsed))


def _read_dpi_setting(settings: QSettings, key: str) -> int | None:
    """Safely read an export DPI setting (``'original'`` -> ``None``, or int)."""
    raw = settings.value(key)
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text == _ORIGINAL_DPI_SETTING:
        return None
    try:
        parsed = int(text)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


class MainWindow(QMainWindow):
    """Desktop window for previewing, tuning, and exporting enhanced PDFs."""

    preview_updated = Signal()
    export_progress = Signal(int, int)
    export_finished = Signal(str)
    export_cancelled = Signal()
    export_failed = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dark PDF")
        self.resize(1200, 800)
        self.setAcceptDrops(True)

        self._settings: QSettings = (
            settings
            if settings is not None
            else QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        )
        self._last_open_dir: str = ""
        self._active_preset: PresetName | None = None

        self._doc: pymupdf.Document | None = None
        self._document_path: Path | None = None
        self._document_password: str | None = None
        self._current_page_index: int = 0
        self._current_page_original_dpi: int | None = None
        self._current_page_original_bytes: int | None = None
        self._current_page_is_mrc: bool = False
        self._current_page_mrc_mask_bytes: int = 0
        self._current_original_rgb: RGBImage | None = None
        self._last_enhanced_rgb: RGBImage | None = None
        self._last_estimated_bytes: int | None = None
        self._last_estimated_approx: bool = False
        self._preview_request_id: int = 0
        self._updating_controls: bool = False
        self._active_export_worker: PdfExportWorker | None = None
        self._active_preview_workers: dict[int, PreviewEnhancementWorker] = {}

        self._thread_pool = QThreadPool(self)
        self._thread_pool.setMaxThreadCount(2)

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(_DEBOUNCE_MS)
        self._debounce_timer.timeout.connect(self._dispatch_preview_worker)

        self._build_ui()
        self._setup_shortcuts()
        self._load_settings()
        self._update_navigation_state()

    @property
    def document_path(self) -> Path | None:
        """Return the currently open PDF path, if any."""
        return self._document_path

    @property
    def last_open_dir(self) -> str:
        """Return the most recently used directory for opening PDFs."""
        return self._last_open_dir

    @property
    def active_preset(self) -> PresetName | None:
        """Return the active preset slug if controls match a preset, else ``None``."""
        return self._active_preset

    @property
    def page_count(self) -> int:
        """Return total pages in the open document, or 0 if none is loaded."""
        return len(self._doc) if self._doc is not None else 0

    @property
    def current_page_index(self) -> int:
        """Return the 0-based index of the currently displayed page."""
        return self._current_page_index

    @property
    def current_page_original_dpi(self) -> int | None:
        """Return the detected original DPI of the active page, or ``None``."""
        return self._current_page_original_dpi

    @property
    def last_enhanced_rgb(self) -> RGBImage | None:
        """Return the most recently rendered enhanced preview RGB array."""
        return self._last_enhanced_rgb

    @property
    def last_estimated_bytes(self) -> int | None:
        """Return the most recent estimated enhanced page size in bytes."""
        return self._last_estimated_bytes

    @property
    def is_exporting(self) -> bool:
        """Return ``True`` while a background PDF export is active."""
        return self._active_export_worker is not None

    def _build_ui(self) -> None:
        """Construct the toolbar, control sidebar, side-by-side preview, and status."""
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 8, 8, 8)
        root_layout.setSpacing(8)

        # Top navigation & zoom bar.
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.open_button = QPushButton("Open PDF...", self)
        self.open_button.setToolTip("Open PDF (Ctrl+O)")
        self.open_button.clicked.connect(self._on_open_clicked)
        top_bar.addWidget(self.open_button)

        self.file_label = QLabel("No file loaded", self)
        self.file_label.setStyleSheet("font-weight: 600;")
        top_bar.addWidget(self.file_label, stretch=1)

        self.prev_button = QPushButton("Prev", self)
        self.prev_button.setToolTip("Previous page (Left)")
        self.prev_button.clicked.connect(self._on_prev_page)
        top_bar.addWidget(self.prev_button)

        self.page_spinbox = QSpinBox(self)
        self.page_spinbox.setMinimum(1)
        self.page_spinbox.setMaximum(1)
        self.page_spinbox.setKeyboardTracking(False)
        self.page_spinbox.valueChanged.connect(self._on_page_spinbox_changed)
        top_bar.addWidget(self.page_spinbox)

        self.page_count_label = QLabel("/ 0", self)
        top_bar.addWidget(self.page_count_label)

        self.next_button = QPushButton("Next", self)
        self.next_button.setToolTip("Next page (Right)")
        self.next_button.clicked.connect(self._on_next_page)
        top_bar.addWidget(self.next_button)

        self.zoom_out_button = QPushButton("-", self)
        self.zoom_out_button.setFixedWidth(32)
        self.zoom_out_button.clicked.connect(self._on_zoom_out)
        top_bar.addWidget(self.zoom_out_button)

        self.zoom_in_button = QPushButton("+", self)
        self.zoom_in_button.setFixedWidth(32)
        self.zoom_in_button.clicked.connect(self._on_zoom_in)
        top_bar.addWidget(self.zoom_in_button)

        self.fit_page_button = QPushButton("Fit Page", self)
        self.fit_page_button.setToolTip("Fit page to view (Ctrl+0)")
        self.fit_page_button.clicked.connect(self._on_fit_page)
        top_bar.addWidget(self.fit_page_button)

        self.fit_width_button = QPushButton("Fit Width", self)
        self.fit_width_button.clicked.connect(self._on_fit_width)
        top_bar.addWidget(self.fit_width_button)

        root_layout.addLayout(top_bar)

        # Body: left controls sidebar + right side-by-side preview.
        body = QHBoxLayout()
        body.setSpacing(10)

        sidebar = self._build_sidebar()
        body.addWidget(sidebar)

        self.preview = SideBySidePreview(self)
        body.addWidget(self.preview, stretch=1)

        root_layout.addLayout(body, stretch=1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Ready — open or drop a PDF file.")

    def _build_sidebar(self) -> QWidget:
        """Build presets, enhancement sliders, and export controls sidebar."""
        sidebar = QWidget(self)
        sidebar.setFixedWidth(280)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        # Presets group.
        preset_group = QGroupBox("Presets", sidebar)
        preset_layout = QVBoxLayout(preset_group)
        self.preset_buttons: dict[PresetName, QPushButton] = {}
        for key, label in PRESET_LABELS.items():
            btn = QPushButton(label, preset_group)
            btn.setCheckable(True)
            btn.clicked.connect(
                lambda _checked=False, name=key: self.apply_preset(name)
            )
            preset_layout.addWidget(btn)
            self.preset_buttons[key] = btn
        layout.addWidget(preset_group)

        # Enhancement controls group.
        controls_group = QGroupBox("Enhancement", sidebar)
        controls_layout = QVBoxLayout(controls_group)
        controls_layout.setSpacing(8)

        self.lightness_slider, self.lightness_value_label = self._add_slider_row(
            controls_layout,
            "Page Lightness",
            self._on_slider_changed,
        )
        self.darkness_slider, self.darkness_value_label = self._add_slider_row(
            controls_layout,
            "Text Darkness",
            self._on_slider_changed,
        )

        self.flatten_shadows_checkbox = QCheckBox(
            "Flatten Shadows / Uneven Lighting", controls_group
        )
        self.flatten_shadows_checkbox.toggled.connect(self._on_flatten_toggled)
        controls_layout.addWidget(self.flatten_shadows_checkbox)

        self.shadow_strength_slider, self.shadow_strength_value_label = (
            self._add_slider_row(
                controls_layout,
                "Shadow Strength",
                self._on_slider_changed,
            )
        )

        self.grayscale_checkbox = QCheckBox("Grayscale Mode", controls_group)
        self.grayscale_checkbox.toggled.connect(self._on_immediate_control_changed)
        controls_layout.addWidget(self.grayscale_checkbox)

        layout.addWidget(controls_group)

        # Export group.
        export_group = QGroupBox("Export", sidebar)
        export_layout = QVBoxLayout(export_group)
        export_layout.setSpacing(8)

        export_layout.addWidget(QLabel("Resolution (DPI)", export_group))
        self.dpi_combo = QComboBox(export_group)
        for label, dpi_val in DPI_OPTIONS:
            self.dpi_combo.addItem(label, dpi_val)
        self.set_selected_dpi(None)
        self.dpi_combo.currentIndexChanged.connect(self._on_dpi_changed)
        export_layout.addWidget(self.dpi_combo)

        export_layout.addWidget(QLabel("Compression", export_group))
        self.compression_combo = QComboBox(export_group)
        for mode_key, mode_label in COMPRESSION_LABELS.items():
            self.compression_combo.addItem(mode_label, mode_key)
        self.compression_combo.currentIndexChanged.connect(self._on_compression_changed)
        export_layout.addWidget(self.compression_combo)

        self.auto_grayscale_checkbox = QCheckBox(
            "Auto-grayscale monochrome pages", export_group
        )
        self.auto_grayscale_checkbox.setChecked(True)
        self.auto_grayscale_checkbox.toggled.connect(self._on_auto_grayscale_toggled)
        export_layout.addWidget(self.auto_grayscale_checkbox)

        export_layout.addWidget(QLabel("Pages to Enhance (optional)", export_group))
        self.page_range_input = QLineEdit(export_group)
        self.page_range_input.setPlaceholderText("All pages (e.g. 2-49)")
        export_layout.addWidget(self.page_range_input)

        range_hint = QLabel(
            "Excluded pages stay untouched in the output.", export_group
        )
        range_hint.setWordWrap(True)
        range_hint.setStyleSheet("color: #666; font-size: 11px;")
        export_layout.addWidget(range_hint)

        self.export_button = QPushButton("Export PDF...", export_group)
        self.export_button.setToolTip("Export enhanced PDF (Ctrl+S)")
        self.export_button.clicked.connect(self.trigger_export)
        export_layout.addWidget(self.export_button)

        self.export_progress_bar = QProgressBar(export_group)
        self.export_progress_bar.setMinimum(0)
        self.export_progress_bar.setMaximum(100)
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.hide()
        export_layout.addWidget(self.export_progress_bar)

        self.cancel_export_button = QPushButton("Cancel Export", export_group)
        self.cancel_export_button.clicked.connect(self.cancel_export)
        self.cancel_export_button.hide()
        export_layout.addWidget(self.cancel_export_button)

        layout.addWidget(export_group)
        layout.addStretch(1)
        return sidebar

    def _setup_shortcuts(self) -> None:
        """Bind standard window-level keyboard shortcuts."""
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.open_shortcut.activated.connect(self._on_open_shortcut)

        self.export_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        self.export_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.export_shortcut.activated.connect(self.trigger_export)

        self.fit_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)
        self.fit_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.fit_shortcut.activated.connect(self._on_fit_page)

    def _load_settings(self) -> None:
        """Restore window geometry, last folder, enhancement controls, and DPI."""
        geometry = self._settings.value("window/geometry")
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)

        last_dir = self._settings.value("paths/last_open_dir")
        if isinstance(last_dir, str):
            self._last_open_dir = last_dir

        defaults = EnhancementConfig()
        config = EnhancementConfig(
            page_lightness=_read_float_setting(
                self._settings, "enhancement/page_lightness", defaults.page_lightness
            ),
            text_darkness=_read_float_setting(
                self._settings, "enhancement/text_darkness", defaults.text_darkness
            ),
            flatten_shadows=_read_bool_setting(
                self._settings,
                "enhancement/flatten_shadows",
                defaults.flatten_shadows,
            ),
            shadow_strength=_read_float_setting(
                self._settings,
                "enhancement/shadow_strength",
                defaults.shadow_strength,
            ),
            grayscale=_read_bool_setting(
                self._settings, "enhancement/grayscale", defaults.grayscale
            ),
        )
        self._apply_config_to_controls(config)

        raw_preset = self._settings.value("enhancement/active_preset")
        restored_preset: PresetName | None = None
        if isinstance(raw_preset, str):
            for key in PRESETS:
                if raw_preset == key:
                    restored_preset = key
                    break
        self._set_active_preset_indicator(restored_preset)

        saved_dpi = _read_dpi_setting(self._settings, "export/dpi")
        raw_comp = self._settings.value("export/compression")
        saved_comp: CompressionMode = "match"
        if isinstance(raw_comp, str):
            for mode_key in COMPRESSION_LABELS:
                if raw_comp == mode_key:
                    saved_comp = mode_key
                    break
        saved_auto_gray = _read_bool_setting(
            self._settings, "export/auto_grayscale", True
        )

        self._updating_controls = True
        try:
            self.set_selected_dpi(saved_dpi)
            self.set_selected_compression(saved_comp)
            self.auto_grayscale_checkbox.setChecked(saved_auto_gray)
        finally:
            self._updating_controls = False

    def save_settings(self) -> None:
        """Persist window geometry, last folder, enhancement controls, and DPI."""
        config = self.current_config()
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._settings.setValue("paths/last_open_dir", self._last_open_dir)
        self._settings.setValue("enhancement/page_lightness", config.page_lightness)
        self._settings.setValue("enhancement/text_darkness", config.text_darkness)
        self._settings.setValue("enhancement/flatten_shadows", config.flatten_shadows)
        self._settings.setValue("enhancement/shadow_strength", config.shadow_strength)
        self._settings.setValue("enhancement/grayscale", config.grayscale)
        self._settings.setValue(
            "enhancement/active_preset",
            self._active_preset if self._active_preset is not None else "",
        )
        selected_dpi = self.selected_dpi()
        self._settings.setValue(
            "export/dpi",
            _ORIGINAL_DPI_SETTING if selected_dpi is None else selected_dpi,
        )
        self._settings.setValue("export/compression", self.selected_compression())
        self._settings.setValue(
            "export/auto_grayscale", self.auto_grayscale_checkbox.isChecked()
        )
        self._settings.sync()

    def _set_active_preset_indicator(self, preset_name: PresetName | None) -> None:
        """Update preset button checked states without triggering clicks."""
        self._active_preset = preset_name
        for key, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            try:
                btn.setChecked(key == preset_name)
            finally:
                btn.blockSignals(False)

    def _add_slider_row(
        self,
        parent_layout: QVBoxLayout,
        title: str,
        on_change: object,
    ) -> tuple[QSlider, QLabel]:
        """Add a labeled 0-100 percentage slider row to ``parent_layout``."""
        header = QHBoxLayout()
        title_label = QLabel(title)
        value_label = QLabel("0%")
        header.addWidget(title_label)
        header.addStretch(1)
        header.addWidget(value_label)
        parent_layout.addLayout(header)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.valueChanged.connect(lambda val, lbl=value_label: lbl.setText(f"{val}%"))
        if callable(on_change):
            slider.valueChanged.connect(on_change)
        parent_layout.addWidget(slider)
        return slider, value_label

    def current_config(self) -> EnhancementConfig:
        """Read the current enhancement settings from the sidebar controls."""
        return EnhancementConfig(
            page_lightness=self.lightness_slider.value() / 100.0,
            text_darkness=self.darkness_slider.value() / 100.0,
            flatten_shadows=self.flatten_shadows_checkbox.isChecked(),
            shadow_strength=self.shadow_strength_slider.value() / 100.0,
            grayscale=self.grayscale_checkbox.isChecked(),
        )

    def selected_dpi(self) -> int | None:
        """Return the selected export DPI, or ``None`` for Original DPI mode."""
        data = self.dpi_combo.currentData()
        return int(data) if isinstance(data, int) else None

    def set_selected_dpi(self, dpi: int | None) -> None:
        """Select ``dpi`` (or Original DPI when ``None``) in the DPI dropdown."""
        if dpi is None:
            self.dpi_combo.setCurrentIndex(0)
            return
        for idx in range(self.dpi_combo.count()):
            if self.dpi_combo.itemData(idx) == dpi:
                self.dpi_combo.setCurrentIndex(idx)
                return
        self.dpi_combo.setCurrentIndex(0)

    def effective_page_dpi(self) -> int:
        """Return the concrete export DPI that will be used for the active page."""
        selected = self.selected_dpi()
        if selected is not None:
            return selected
        if self._current_page_original_dpi is not None:
            return self._current_page_original_dpi
        return DEFAULT_VECTOR_DPI

    def selected_compression(self) -> CompressionMode:
        """Return the currently selected export compression mode."""
        data = self.compression_combo.currentData()
        if isinstance(data, str):
            for mode_key in COMPRESSION_LABELS:
                if data == mode_key:
                    return mode_key
        return "match"

    def set_selected_compression(self, mode: CompressionMode) -> None:
        """Select ``mode`` in the Compression dropdown."""
        for idx in range(self.compression_combo.count()):
            if self.compression_combo.itemData(idx) == mode:
                self.compression_combo.setCurrentIndex(idx)
                return

    def _update_dpi_display(self) -> None:
        """Sync the inline Original DPI dropdown text and side-by-side pane headers."""
        if self._doc is None:
            original_label = "Original DPI"
        elif self._current_page_original_dpi is not None:
            original_label = f"Original DPI ({self._current_page_original_dpi} DPI)"
        else:
            original_label = f"Original DPI (Vector → {DEFAULT_VECTOR_DPI} DPI)"
        self.dpi_combo.setItemText(0, original_label)

        if self._doc is not None:
            self.preview.set_dpi_labels(
                self._current_page_original_dpi,
                self.effective_page_dpi(),
                original_bytes=self._current_page_original_bytes,
                enhanced_bytes=self._last_estimated_bytes,
                enhanced_bytes_approximate=self._last_estimated_approx,
            )

    def current_export_options(self) -> ExportOptions:
        """Build ``ExportOptions`` from the current UI controls."""
        raw_range = self.page_range_input.text().strip()
        return ExportOptions(
            dpi=self.selected_dpi(),
            enhancement=self.current_config(),
            page_range=raw_range if raw_range else None,
            compression=self.selected_compression(),
            auto_grayscale=self.auto_grayscale_checkbox.isChecked(),
        )

    def _apply_config_to_controls(self, config: EnhancementConfig) -> None:
        """Synchronize sidebar widgets to match ``config`` without double-triggering."""
        self._updating_controls = True
        try:
            self.lightness_slider.setValue(int(round(config.page_lightness * 100)))
            self.darkness_slider.setValue(int(round(config.text_darkness * 100)))
            self.flatten_shadows_checkbox.setChecked(config.flatten_shadows)
            self.shadow_strength_slider.setValue(
                int(round(config.shadow_strength * 100))
            )
            self.shadow_strength_slider.setEnabled(config.flatten_shadows)
            self.grayscale_checkbox.setChecked(config.grayscale)
        finally:
            self._updating_controls = False

    def apply_preset(self, preset_name: PresetName) -> None:
        """Apply a named preset to the controls and refresh the preview immediately."""
        config = PRESETS[preset_name]
        self._apply_config_to_controls(config)
        self._set_active_preset_indicator(preset_name)
        self.statusBar().showMessage(f"Applied preset: {PRESET_LABELS[preset_name]}")
        self._schedule_preview_update(immediate=True)

    def _prompt_pdf_password(self, filename: str, *, retry: bool) -> tuple[str, bool]:
        """Prompt the user for an encrypted PDF's password."""
        prompt = (
            f"Incorrect password for {filename}. Please try again:"
            if retry
            else f"{filename} is password-protected. Enter password:"
        )
        text, ok = QInputDialog.getText(
            self,
            "Password Required",
            prompt,
            QLineEdit.EchoMode.Password,
        )
        return text, ok

    def open_document(self, path: Path | str, *, password: str | None = None) -> bool:
        """Open a PDF file, prompting for a password if encrypted.

        Args:
            path: Path to the PDF file to open.
            password: Optional initial password to try before prompting.

        Returns:
            ``True`` if opened successfully, ``False`` otherwise.
        """
        if self.is_exporting:
            self._show_error(
                "Export in Progress",
                "Cancel or wait for the current export before opening another PDF.",
            )
            return False

        pdf_path = Path(path)
        current_password = password
        doc: pymupdf.Document | None = None

        while doc is None:
            try:
                doc = open_pdf(pdf_path, password=current_password)
            except PdfAuthenticationError as exc:
                entered, accepted = self._prompt_pdf_password(
                    pdf_path.name, retry=exc.password_provided
                )
                if not accepted:
                    self.statusBar().showMessage("Open cancelled.")
                    return False
                current_password = entered
            except Exception as exc:  # noqa: BLE001
                self._show_error("Failed to Open PDF", str(exc))
                return False

        if len(doc) == 0:
            doc.close()
            self._show_error("Empty PDF", f"{pdf_path.name} has no pages.")
            return False

        self._close_document()
        self._doc = doc
        self._document_path = pdf_path
        self._document_password = current_password
        self._last_open_dir = str(pdf_path.parent)
        self._current_page_index = 0
        self.page_range_input.clear()

        self.file_label.setText(pdf_path.name)
        self.setWindowTitle(f"Dark PDF — {pdf_path.name}")
        self._update_navigation_state()
        self._load_current_page(reset_view=True)
        return True

    def trigger_export(self) -> bool:
        """Validate settings, prompt Save As, and launch background export.

        Returns:
            ``True`` if an export worker was started, ``False`` otherwise.
        """
        if self._document_path is None or self._doc is None or self.is_exporting:
            return False

        options = self.current_export_options()
        try:
            parse_page_range(options.page_range, self.page_count)
        except ValueError as exc:
            self._show_error("Invalid Page Range", str(exc))
            return False

        suggested = default_output_path(self._document_path)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save Enhanced PDF",
            str(suggested),
            "PDF Files (*.pdf)",
        )
        if not selected:
            return False

        output_path = Path(selected)
        if output_path.suffix.lower() != ".pdf":
            output_path = output_path.with_suffix(".pdf")

        if output_path.resolve() == self._document_path.resolve():
            self._show_error(
                "Cannot Overwrite Original",
                "Please choose a different file name to avoid overwriting "
                "the open input PDF.",
            )
            return False

        return self.start_export(output_path, options=options)

    def start_export(
        self,
        output_path: Path | str,
        *,
        options: ExportOptions | None = None,
    ) -> bool:
        """Start exporting the open document to ``output_path`` in the background.

        Args:
            output_path: Destination PDF file path.
            options: Optional explicit ``ExportOptions``; reads UI controls if omitted.

        Returns:
            ``True`` if export started, ``False`` otherwise.
        """
        if self._document_path is None or self._doc is None or self.is_exporting:
            return False

        dst = Path(output_path)
        opts = options if options is not None else self.current_export_options()

        try:
            parse_page_range(opts.page_range, self.page_count)
        except ValueError as exc:
            self._show_error("Invalid Page Range", str(exc))
            return False

        worker = PdfExportWorker(
            input_path=self._document_path,
            output_path=dst,
            options=opts,
            password=self._document_password,
        )
        worker.signals.progress.connect(self._on_export_progress)
        worker.signals.finished.connect(self._on_export_finished)
        worker.signals.cancelled.connect(self._on_export_cancelled)
        worker.signals.failed.connect(self._on_export_failed)

        self._active_export_worker = worker
        self.export_progress_bar.setMaximum(max(1, self.page_count))
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.show()
        self.cancel_export_button.setEnabled(True)
        self.cancel_export_button.show()
        self._update_navigation_state()
        self.statusBar().showMessage(f"Exporting to {dst.name}...")

        self._thread_pool.start(worker)
        return True

    def cancel_export(self) -> None:
        """Request cancellation of the currently running background export."""
        if self._active_export_worker is None:
            return
        self.cancel_export_button.setEnabled(False)
        self.statusBar().showMessage("Cancelling export...")
        self._active_export_worker.cancel()

    def _finish_export_ui(self) -> None:
        """Reset export progress widgets and re-enable controls."""
        self._active_export_worker = None
        self.export_progress_bar.hide()
        self.cancel_export_button.hide()
        self._update_navigation_state()

    def _on_export_progress(self, completed: int, total: int) -> None:
        self.export_progress_bar.setMaximum(max(1, total))
        self.export_progress_bar.setValue(completed)
        if completed >= total:
            self.statusBar().showMessage(
                f"Finalizing and saving PDF ({completed} of {total})..."
            )
        else:
            self.statusBar().showMessage(f"Exporting page {completed} of {total}...")
        self.export_progress.emit(completed, total)

    def _on_export_finished(self, saved_path: str) -> None:
        self._finish_export_ui()
        self.statusBar().showMessage(f"Saved enhanced PDF to {saved_path}")
        self.export_finished.emit(saved_path)

    def _on_export_cancelled(self) -> None:
        self._finish_export_ui()
        self.statusBar().showMessage("Export cancelled.")
        self.export_cancelled.emit()

    def _on_export_failed(self, message: str) -> None:
        self._finish_export_ui()
        self._show_error("Export Failed", message)
        self.export_failed.emit(message)

    def go_to_page(self, page_number: int) -> None:
        """Navigate to a 1-based ``page_number`` in the open document."""
        if self._doc is None:
            return
        clamped = max(1, min(len(self._doc), page_number))
        target_index = clamped - 1
        if target_index == self._current_page_index and (
            self._current_original_rgb is not None
        ):
            return
        self._current_page_index = target_index
        self._update_navigation_state()
        self._load_current_page(reset_view=False)

    def _load_current_page(self, *, reset_view: bool) -> None:
        """Render the active page as the Original preview and start enhancement."""
        if self._doc is None:
            return
        page = self._doc[self._current_page_index]
        self._current_page_original_dpi = detect_page_original_dpi(page)
        self._current_page_original_bytes = detect_page_original_image_bytes(
            self._doc, page
        )
        self._current_page_is_mrc = is_mrc_page(self._doc, page)
        self._current_page_mrc_mask_bytes = (
            detect_page_mrc_mask_bytes(self._doc, page)
            if self._current_page_is_mrc
            else 0
        )
        self._last_estimated_bytes = None
        self._last_estimated_approx = False
        rgb = render_page_rgb(page, dpi=_PREVIEW_DPI)
        self._current_original_rgb = rgb
        self.preview.set_original_image(rgb, reset_view=reset_view)
        self._update_dpi_display()
        self.statusBar().showMessage(
            f"Loaded page {self._current_page_index + 1} of {len(self._doc)}..."
        )
        self._schedule_preview_update(immediate=True)

    def _schedule_preview_update(self, *, immediate: bool = False) -> None:
        """Queue an asynchronous preview update, optionally bypassing debounce."""
        if self._current_original_rgb is None:
            return
        if immediate:
            self._debounce_timer.stop()
            self._dispatch_preview_worker()
        else:
            self._debounce_timer.start()

    def _dispatch_preview_worker(self) -> None:
        """Launch a background worker for the latest enhancement configuration."""
        if self._current_original_rgb is None:
            return
        self._preview_request_id += 1
        request_id = self._preview_request_id
        config = self.current_config()

        target_dpi = self.effective_page_dpi()
        comp_mode = self.selected_compression()
        mrc_in_place = (
            self._current_page_is_mrc
            and self.selected_dpi() is None
            and comp_mode in ("match", "high", "balanced", "compact")
        )
        worker = PreviewEnhancementWorker(
            request_id=request_id,
            original_rgb=self._current_original_rgb,
            config=config,
            preview_dpi=_PREVIEW_DPI,
            target_export_dpi=target_dpi,
            compression=comp_mode,
            auto_grayscale=self.auto_grayscale_checkbox.isChecked(),
            original_page_bytes=self._current_page_original_bytes,
            mrc_in_place=mrc_in_place,
            mrc_mask_bytes=self._current_page_mrc_mask_bytes,
        )
        worker.signals.finished.connect(self._on_preview_ready)
        worker.signals.failed.connect(self._on_preview_failed)
        self._active_preview_workers[request_id] = worker
        if not self.is_exporting:
            self.statusBar().showMessage("Updating preview...")
        self._thread_pool.start(worker)

    def _on_preview_ready(
        self,
        request_id: int,
        enhanced_obj: object,
        estimated_bytes: int,
        is_approximate: bool,
    ) -> None:
        """Display the worker's enhanced preview if it matches the latest request."""
        self._active_preview_workers.pop(request_id, None)
        if request_id != self._preview_request_id:
            return
        if not isinstance(enhanced_obj, np.ndarray):
            return
        enhanced_rgb: RGBImage = enhanced_obj
        self._last_enhanced_rgb = enhanced_rgb
        self._last_estimated_bytes = estimated_bytes
        self._last_estimated_approx = is_approximate
        self.preview.set_enhanced_image(enhanced_rgb, reset_view=False)
        self._update_dpi_display()
        if self._doc is not None and not self.is_exporting:
            self.statusBar().showMessage(
                f"Page {self._current_page_index + 1} of {len(self._doc)} ready."
            )
        self.preview_updated.emit()

    def _on_preview_failed(self, request_id: int, message: str) -> None:
        """Report preview worker failures in the status bar."""
        self._active_preview_workers.pop(request_id, None)
        if request_id != self._preview_request_id:
            return
        self.statusBar().showMessage(f"Preview error: {message}")

    def _update_navigation_state(self) -> None:
        """Enable/disable navigation, zoom, and export controls for current state."""
        total = self.page_count
        has_doc = total > 0
        exporting = self.is_exporting

        self.page_spinbox.blockSignals(True)
        try:
            self.page_spinbox.setMinimum(1)
            self.page_spinbox.setMaximum(max(1, total))
            self.page_spinbox.setValue(self._current_page_index + 1 if has_doc else 1)
        finally:
            self.page_spinbox.blockSignals(False)

        self.open_button.setEnabled(not exporting)
        self.page_spinbox.setEnabled(has_doc and not exporting)
        self.page_count_label.setText(f"/ {total}")
        self.prev_button.setEnabled(
            has_doc and not exporting and self._current_page_index > 0
        )
        self.next_button.setEnabled(
            has_doc and not exporting and self._current_page_index < total - 1
        )
        self.zoom_in_button.setEnabled(has_doc)
        self.zoom_out_button.setEnabled(has_doc)
        self.fit_page_button.setEnabled(has_doc)
        self.fit_width_button.setEnabled(has_doc)
        self.export_button.setEnabled(has_doc and not exporting)
        self.dpi_combo.setEnabled(not exporting)
        self.compression_combo.setEnabled(not exporting)
        self.auto_grayscale_checkbox.setEnabled(not exporting)
        self.page_range_input.setEnabled(has_doc and not exporting)

    def _on_open_shortcut(self) -> None:
        if not self.is_exporting:
            self._on_open_clicked()

    def _on_open_clicked(self) -> None:
        """Prompt for a PDF file via the native file dialog."""
        start_dir = (
            str(self._document_path.parent)
            if self._document_path is not None
            else self._last_open_dir
        )
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open PDF",
            start_dir,
            "PDF Files (*.pdf);;All Files (*)",
        )
        if file_path:
            self.open_document(Path(file_path))

    def _on_prev_page(self) -> None:
        self.go_to_page(self._current_page_index)

    def _on_next_page(self) -> None:
        self.go_to_page(self._current_page_index + 2)

    def _on_page_spinbox_changed(self, value: int) -> None:
        self.go_to_page(value)

    def _on_zoom_in(self) -> None:
        self.preview.zoom_in()

    def _on_zoom_out(self) -> None:
        self.preview.zoom_out()

    def _on_fit_page(self) -> None:
        self.preview.fit_to_page()

    def _on_fit_width(self) -> None:
        self.preview.fit_to_width()

    def _on_slider_changed(self, _value: int) -> None:
        if not self._updating_controls:
            self._set_active_preset_indicator(None)
            self._schedule_preview_update(immediate=False)

    def _on_flatten_toggled(self, checked: bool) -> None:
        self.shadow_strength_slider.setEnabled(checked)
        if not self._updating_controls:
            self._set_active_preset_indicator(None)
            self._schedule_preview_update(immediate=True)

    def _on_immediate_control_changed(self, _checked: bool) -> None:
        if not self._updating_controls:
            self._set_active_preset_indicator(None)
            self._schedule_preview_update(immediate=True)

    def _on_dpi_changed(self, _index: int) -> None:
        self._update_dpi_display()
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _on_compression_changed(self, _index: int) -> None:
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _on_auto_grayscale_toggled(self, _checked: bool) -> None:
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _show_error(self, title: str, message: str) -> None:
        """Display an error status message and modal dialog."""
        self.statusBar().showMessage(f"Error: {message}")
        QMessageBox.warning(self, title, message)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Handle Left/Right page navigation when not focused in a text input."""
        focus = QApplication.focusWidget()
        in_input_widget = isinstance(focus, (QLineEdit, QAbstractSpinBox, QSlider))
        if (
            not in_input_widget
            and not self.is_exporting
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
            and self.page_count > 0
        ):
            if event.key() == Qt.Key.Key_Left:
                self._on_prev_page()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Right:
                self._on_next_page()
                event.accept()
                return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        """Accept drag events containing a local PDF file URL."""
        if self.is_exporting:
            event.ignore()
            return
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith(".pdf"):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        """Open the first dropped local PDF file."""
        if self.is_exporting:
            event.ignore()
            return
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile() and url.toLocalFile().lower().endswith(".pdf"):
                    event.acceptProposedAction()
                    self.open_document(Path(url.toLocalFile()))
                    return
        event.ignore()

    def _close_document(self) -> None:
        """Close any currently open PDF document handle and clear cached password."""
        if self._doc is not None:
            self._doc.close()
            self._doc = None
            pymupdf.TOOLS.store_shrink(100)
        self._document_password = None

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        """Persist settings, stop workers, cancel active export, and release handles."""
        self.save_settings()
        self._debounce_timer.stop()
        self._preview_request_id += 1
        if self._active_export_worker is not None:
            self._active_export_worker.cancel()
        self._thread_pool.waitForDone(5000)
        self._active_preview_workers.clear()
        self._active_export_worker = None
        self._close_document()
        super().closeEvent(event)


def launch_gui(initial_file: Path | None = None) -> int:
    """Create the Qt application, show ``MainWindow``, and run the event loop.

    Args:
        initial_file: Optional PDF path to open immediately on startup.

    Returns:
        Qt application exit status code.
    """
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(sys.argv)
    app.setApplicationName(_SETTINGS_APP)
    app.setOrganizationName(_SETTINGS_ORG)

    window = MainWindow()
    window.show()
    if initial_file is not None:
        window.open_document(initial_file)
    return int(app.exec())
