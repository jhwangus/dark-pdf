"""Main PySide6 desktop window for Dark PDF."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, cast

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
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dark_pdf.cli import (
    default_compressed_output_path,
    default_mrc_output_path,
    default_output_path,
)
from dark_pdf.compression import COMPRESSION_LABELS, CompressionMode
from dark_pdf.compressor import (
    COMPRESS_PRESET_LABELS,
    COMPRESS_STRATEGY_LABELS,
    MRC_PRESETS,
    RESOLUTION_CODEC_LABELS,
    RESOLUTION_PRESETS,
    CompressionOptions,
    CompressionPreset,
    CompressionStats,
    CompressionStrategy,
    ResolutionCodec,
)
from dark_pdf.enhancer import (
    PRESET_LABELS,
    PRESETS,
    EnhancementConfig,
    PresetName,
    RGBImage,
)
from dark_pdf.gui.preview_pane import SideBySidePreview
from dark_pdf.gui.queue_model import (
    STATUS_BADGES,
    QueueJob,
    QueueJobMode,
    QueueJobStatus,
    load_queue_json,
    save_queue_json,
)
from dark_pdf.gui.theme import apply_modern_theme
from dark_pdf.gui.workers import (
    PdfCompressWorker,
    PdfExportWorker,
    PdfQueueWorker,
    PreviewCompressionWorker,
    PreviewEnhancementWorker,
)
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
    resolve_selected_pages,
)

_PREVIEW_DPI = 150
_DEBOUNCE_MS = 80
_SIDEBAR_MIN_WIDTH = 325
_SIDEBAR_MAX_WIDTH = 380
_SETTINGS_ORG = "DarkPDF"
_SETTINGS_APP = "Dark PDF"


def _native_shortcut_text(key: QKeySequence.StandardKey | str) -> str:
    """Format a keyboard shortcut using OS-native text (e.g., Ctrl vs Cmd)."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


DPI_OPTIONS: tuple[tuple[str, int | None], ...] = (
    ("Original DPI", None),
    ("72 DPI — Draft", 72),
    ("96 DPI — Screen", 96),
    ("120 DPI — Compact", 120),
    ("150 DPI — Smaller", 150),
    ("200 DPI — Balanced", 200),
    ("300 DPI — Print Quality", 300),
)
MRC_MASK_DPI_OPTIONS: tuple[tuple[str, int | str | None], ...] = (
    ("Auto (Preset)", None),
    ("Original DPI", "original"),
    ("150 DPI", 150),
    ("200 DPI", 200),
    ("300 DPI", 300),
    ("400 DPI", 400),
)
MRC_LAYER_DPI_OPTIONS: tuple[tuple[str, int | str | None], ...] = (
    ("Auto (Preset)", None),
    ("Original DPI", "original"),
    ("50 DPI", 50),
    ("72 DPI", 72),
    ("96 DPI", 96),
    ("100 DPI", 100),
    ("150 DPI", 150),
)
COMPRESS_TARGET_DPI_OPTIONS: tuple[tuple[str, int | str | None], ...] = (
    ("Auto (Preset)", None),
    ("Original DPI", "original"),
    ("72 DPI — Draft", 72),
    ("96 DPI — Screen", 96),
    ("120 DPI — Compact", 120),
    ("150 DPI — Smaller", 150),
    ("200 DPI — Balanced", 200),
    ("300 DPI — Print Quality", 300),
)
_ORIGINAL_DPI_SETTING = "original"
_AUTO_DPI_SETTING = "auto"

WindowMode = Literal["enhance", "compress"]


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


def _read_optional_dpi_combo_setting(
    settings: QSettings,
    key: str,
) -> int | str | None:
    """Read a compress DPI dropdown setting (auto -> None, 'original', or int)."""
    raw = settings.value(key)
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text == _AUTO_DPI_SETTING:
        return None
    if text == _ORIGINAL_DPI_SETTING:
        return _ORIGINAL_DPI_SETTING
    try:
        parsed = int(text)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


class MainWindow(QMainWindow):
    """Desktop window for previewing, tuning, enhancing, and compressing PDFs."""

    preview_updated = Signal()
    export_progress = Signal(int, int)
    export_finished = Signal(str)
    export_cancelled = Signal()
    export_failed = Signal(str)
    compress_progress = Signal(int, int)
    compress_finished = Signal(object)
    compress_cancelled = Signal()
    compress_failed = Signal(str)
    queue_job_started = Signal(int)
    queue_job_finished = Signal(int, str, str)
    queue_finished = Signal(int, int, int, int)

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
        self._active_compress_preset: CompressionPreset = "balanced"
        self._active_compress_enhance_preset: PresetName | None = None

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
        self._last_compressed_bytes: int | None = None
        self._last_compress_detail: str = ""
        self._preview_request_id: int = 0
        self._updating_controls: bool = False
        self._active_export_worker: PdfExportWorker | None = None
        self._active_compress_worker: PdfCompressWorker | None = None
        self._active_queue_worker: PdfQueueWorker | None = None
        self._last_edit_mode: WindowMode = "enhance"
        self._queue_jobs: list[QueueJob] = []
        self._queue_run_total: int = 0
        self._queue_run_completed: int = 0
        self._active_preview_workers: dict[
            int, PreviewEnhancementWorker | PreviewCompressionWorker
        ] = {}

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

    @property
    def is_compressing(self) -> bool:
        """Return ``True`` while a background PDF compression is active."""
        return self._active_compress_worker is not None

    @property
    def is_running_queue(self) -> bool:
        """Return ``True`` while a background batch queue run is active."""
        return self._active_queue_worker is not None

    @property
    def is_busy(self) -> bool:
        """Return ``True`` while export, compression, or queue run is active."""
        return self.is_exporting or self.is_compressing or self.is_running_queue

    @property
    def queue_jobs(self) -> list[QueueJob]:
        """Return a shallow copy of the current batch queue jobs."""
        return list(self._queue_jobs)

    @property
    def active_mode(self) -> WindowMode:
        """Return ``"compress"`` or ``"enhance"`` for the active/last edit tab."""
        idx = self.mode_tabs.currentIndex()
        if idx == 1:
            return "compress"
        if idx == 0:
            return "enhance"
        return self._last_edit_mode

    @property
    def last_compressed_bytes(self) -> int | None:
        """Return the most recent WYSIWYG compressed preview byte count."""
        return self._last_compressed_bytes

    @property
    def last_compress_detail(self) -> str:
        """Return the strategy detail label for the latest compressed preview."""
        return self._last_compress_detail

    def set_active_mode(self, mode: WindowMode) -> None:
        """Switch the sidebar tab between ``"enhance"`` and ``"compress"``."""
        self.mode_tabs.setCurrentIndex(1 if mode == "compress" else 0)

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
        open_key = _native_shortcut_text(QKeySequence.StandardKey.Open)
        self.open_button.setToolTip(f"Open PDF ({open_key})")
        self.open_button.clicked.connect(self._on_open_clicked)
        top_bar.addWidget(self.open_button)

        self.file_label = QLabel("No file loaded", self)
        self.file_label.setStyleSheet("font-weight: 600;")
        top_bar.addWidget(self.file_label, stretch=1)

        self.prev_10_button = QPushButton("Prev 10", self)
        self.prev_10_button.setToolTip("Previous 10 pages")
        self.prev_10_button.clicked.connect(self._on_prev_10_pages)
        top_bar.addWidget(self.prev_10_button)

        self.prev_button = QPushButton("Prev", self)
        self.prev_button.setToolTip("Previous page (Left)")
        self.prev_button.clicked.connect(self._on_prev_page)
        top_bar.addWidget(self.prev_button)

        self.page_spinbox = QSpinBox(self)
        self.page_spinbox.setMinimum(1)
        self.page_spinbox.setMaximum(1)
        self.page_spinbox.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.page_spinbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_spinbox.setFixedWidth(56)
        self.page_spinbox.setKeyboardTracking(False)
        self.page_spinbox.valueChanged.connect(self._on_page_spinbox_changed)
        top_bar.addWidget(self.page_spinbox)

        self.page_count_label = QLabel("/ 0", self)
        top_bar.addWidget(self.page_count_label)

        self.next_button = QPushButton("Next", self)
        self.next_button.setToolTip("Next page (Right)")
        self.next_button.clicked.connect(self._on_next_page)
        top_bar.addWidget(self.next_button)

        self.next_10_button = QPushButton("Next 10", self)
        self.next_10_button.setToolTip("Next 10 pages")
        self.next_10_button.clicked.connect(self._on_next_10_pages)
        top_bar.addWidget(self.next_10_button)

        self.zoom_out_button = QPushButton("-", self)
        self.zoom_out_button.setFixedWidth(32)
        self.zoom_out_button.clicked.connect(self._on_zoom_out)
        top_bar.addWidget(self.zoom_out_button)

        self.zoom_in_button = QPushButton("+", self)
        self.zoom_in_button.setFixedWidth(32)
        self.zoom_in_button.clicked.connect(self._on_zoom_in)
        top_bar.addWidget(self.zoom_in_button)

        self.fit_page_button = QPushButton("Fit Page", self)
        fit_key = _native_shortcut_text("Ctrl+0")
        self.fit_page_button.setToolTip(f"Fit page to view ({fit_key})")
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
        apply_modern_theme(self)
        self._fit_sidebar_width()
        self.statusBar().showMessage("Ready — open or drop a PDF file.")

    def _fit_sidebar_width(self) -> None:
        """Size sidebar cleanly for platform font metrics without clipping."""
        hint_w = max(
            self.mode_tabs.minimumSizeHint().width(),
            self.mode_tabs.tabBar().sizeHint().width() + 12,
        )
        width = max(_SIDEBAR_MIN_WIDTH, min(_SIDEBAR_MAX_WIDTH, hint_w))
        self.mode_tabs.setFixedWidth(width)

    def _build_sidebar(self) -> QWidget:
        """Build tabbed Enhance | Compress | Queue sidebar controls."""
        self.mode_tabs = QTabWidget(self)
        self.mode_tabs.setMinimumWidth(_SIDEBAR_MIN_WIDTH)

        enhance_tab = self._build_enhance_tab()
        compress_tab = self._build_compress_tab()
        queue_tab = self._build_queue_tab()

        self.mode_tabs.addTab(enhance_tab, "Enhance")
        self.mode_tabs.addTab(compress_tab, "Compress")
        self.mode_tabs.addTab(queue_tab, "Queue (0)")
        self.mode_tabs.currentChanged.connect(self._on_mode_tab_changed)
        return self.mode_tabs

    def _build_enhance_tab(self) -> QWidget:
        """Build presets, enhancement sliders, and export controls tab."""
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Presets group (single compact row).
        preset_group = QGroupBox("Presets", tab)
        preset_layout = QHBoxLayout(preset_group)
        preset_layout.setContentsMargins(6, 4, 6, 6)
        preset_layout.setSpacing(4)
        self.preset_buttons: dict[PresetName, QPushButton] = {}
        for key, label in PRESET_LABELS.items():
            short_label = "Standard" if key == "standard-scan" else label
            btn = QPushButton(short_label, preset_group)
            btn.setToolTip(label)
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setProperty("role", "preset")
            btn.clicked.connect(
                lambda _checked=False, name=key: self.apply_preset(name)
            )
            preset_layout.addWidget(btn)
            self.preset_buttons[key] = btn
        layout.addWidget(preset_group)

        # Enhancement controls group.
        controls_group = QGroupBox("Enhancement", tab)
        controls_layout = QVBoxLayout(controls_group)
        controls_layout.setContentsMargins(6, 4, 6, 6)
        controls_layout.setSpacing(4)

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
        self.shadow_strength_slider, self.shadow_strength_value_label = (
            self._add_slider_row(
                controls_layout,
                "Shadow Strength",
                self._on_slider_changed,
            )
        )

        enh_flags_row = QHBoxLayout()
        enh_flags_row.setSpacing(6)
        self.flatten_shadows_checkbox = QCheckBox("Flatten Shadows", controls_group)
        self.flatten_shadows_checkbox.setToolTip(
            "Flatten uneven lighting and page shadows."
        )
        self.flatten_shadows_checkbox.toggled.connect(self._on_flatten_toggled)
        enh_flags_row.addWidget(self.flatten_shadows_checkbox)

        self.grayscale_checkbox = QCheckBox("Grayscale", controls_group)
        self.grayscale_checkbox.setToolTip("Convert output pages to grayscale.")
        self.grayscale_checkbox.toggled.connect(self._on_immediate_control_changed)
        enh_flags_row.addWidget(self.grayscale_checkbox)
        controls_layout.addLayout(enh_flags_row)

        layout.addWidget(controls_group)

        # Export group.
        export_group = QGroupBox("Export", tab)
        export_layout = QVBoxLayout(export_group)
        export_layout.setContentsMargins(6, 4, 6, 6)
        export_layout.setSpacing(5)

        export_form = QFormLayout()
        export_form.setContentsMargins(0, 0, 0, 0)
        export_form.setSpacing(4)

        self.dpi_combo = QComboBox(export_group)
        self.dpi_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.dpi_combo.setMinimumContentsLength(10)
        for label, dpi_val in DPI_OPTIONS:
            self.dpi_combo.addItem(label, dpi_val)
        self.set_selected_dpi(None)
        self.dpi_combo.currentIndexChanged.connect(self._on_dpi_changed)
        export_form.addRow("DPI:", self.dpi_combo)

        self.compression_combo = QComboBox(export_group)
        self.compression_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compression_combo.setMinimumContentsLength(10)
        for mode_key, mode_label in COMPRESSION_LABELS.items():
            self.compression_combo.addItem(mode_label, mode_key)
        self.compression_combo.currentIndexChanged.connect(self._on_compression_changed)
        export_form.addRow("Quality:", self.compression_combo)

        self.page_range_input = QLineEdit(export_group)
        self.page_range_input.setPlaceholderText("All (e.g. 2-49, 110, 115-399)")
        self.page_range_input.setToolTip(
            "Comma-separated pages or ranges; spaces and open bounds allowed "
            "(e.g. -10, 2-49, 110, 115-). Leave blank for all pages."
        )
        export_form.addRow("Pages:", self.page_range_input)

        self.skip_page_range_input = QLineEdit(export_group)
        self.skip_page_range_input.setPlaceholderText("None (e.g. 1, 10-15, 200-)")
        self.skip_page_range_input.setToolTip(
            "Comma-separated pages or ranges to skip (excluded pages stay "
            "untouched in the output; open bounds like -3 or 200- allowed)."
        )
        self.skip_page_range_input.editingFinished.connect(
            self._on_immediate_control_changed
        )
        export_form.addRow("Skip:", self.skip_page_range_input)
        export_layout.addLayout(export_form)

        self.auto_grayscale_checkbox = QCheckBox(
            "Auto-grayscale monochrome pages", export_group
        )
        self.auto_grayscale_checkbox.setChecked(True)
        self.auto_grayscale_checkbox.toggled.connect(self._on_auto_grayscale_toggled)
        export_layout.addWidget(self.auto_grayscale_checkbox)

        self.preserve_first_page_checkbox = QCheckBox(
            "Preserve first page (book cover)", export_group
        )
        self.preserve_first_page_checkbox.setChecked(True)
        self.preserve_first_page_checkbox.setToolTip(
            "Keep page 1 untouched on multi-page PDFs (book covers)."
        )
        self.preserve_first_page_checkbox.toggled.connect(
            self._on_immediate_control_changed
        )
        export_layout.addWidget(self.preserve_first_page_checkbox)

        export_actions_row = QHBoxLayout()
        export_actions_row.setSpacing(6)
        self.export_button = QPushButton("Export PDF...", export_group)
        self.export_button.setProperty("role", "primary")
        self.export_button.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        save_key = _native_shortcut_text(QKeySequence.StandardKey.Save)
        self.export_button.setToolTip(
            f"Export enhanced PDF ({save_key}). Excluded/skipped pages stay untouched."
        )
        self.export_button.clicked.connect(self.trigger_export)
        export_actions_row.addWidget(self.export_button, stretch=1)

        self.add_enhance_queue_button = QPushButton("Add to Queue", export_group)
        self.add_enhance_queue_button.setProperty("role", "secondary")
        self.add_enhance_queue_button.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.add_enhance_queue_button.setToolTip(
            "Add this PDF and its current Enhance settings to the batch queue."
        )
        self.add_enhance_queue_button.clicked.connect(
            lambda _checked=False: self.add_current_to_queue("enhance")
        )
        export_actions_row.addWidget(self.add_enhance_queue_button, stretch=1)
        export_layout.addLayout(export_actions_row)

        self.export_progress_bar = QProgressBar(export_group)
        self.export_progress_bar.setMinimum(0)
        self.export_progress_bar.setMaximum(100)
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.hide()
        export_layout.addWidget(self.export_progress_bar)

        self.cancel_export_button = QPushButton("Cancel Export", export_group)
        self.cancel_export_button.setProperty("role", "danger")
        self.cancel_export_button.clicked.connect(self.cancel_export)
        self.cancel_export_button.hide()
        export_layout.addWidget(self.cancel_export_button)

        layout.addWidget(export_group)
        layout.addStretch(1)
        return tab

    def _build_compress_tab(self) -> QWidget:
        """Build MRC / Resolution PDF compression controls tab."""
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(5)

        # Strategy & Presets group.
        strategy_group = QGroupBox("Compression Strategy", tab)
        strategy_layout = QVBoxLayout(strategy_group)
        strategy_layout.setContentsMargins(6, 4, 6, 6)
        strategy_layout.setSpacing(4)

        self.compress_strategy_combo = QComboBox(strategy_group)
        self.compress_strategy_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compress_strategy_combo.setMinimumContentsLength(10)
        for strat_key, strat_label in COMPRESS_STRATEGY_LABELS.items():
            self.compress_strategy_combo.addItem(strat_label, strat_key)
        self.compress_strategy_combo.currentIndexChanged.connect(
            self._on_compress_strategy_changed
        )
        strategy_layout.addWidget(self.compress_strategy_combo)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(3)
        self.compress_preset_buttons: dict[CompressionPreset, QPushButton] = {}
        for idx, (pkey, plabel) in enumerate(COMPRESS_PRESET_LABELS.items()):
            btn = QPushButton(plabel, strategy_group)
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setProperty("role", "preset")
            mrc_spec = MRC_PRESETS[pkey]
            res_spec = RESOLUTION_PRESETS[pkey]
            mask_txt = (
                "Original"
                if mrc_spec.mask_dpi_cap is None
                else f"{mrc_spec.mask_dpi_cap} DPI"
            )
            layer_txt = (
                "Original"
                if mrc_spec.layer_dpi is None
                else f"{mrc_spec.layer_dpi} DPI"
            )
            res_txt = (
                "Original"
                if res_spec.target_dpi is None
                else f"{res_spec.target_dpi} DPI"
            )
            btn.setToolTip(
                f"MRC: {mask_txt} mask / {layer_txt} layers | Resolution: {res_txt}"
            )
            btn.clicked.connect(
                lambda _checked=False, name=pkey: self.apply_compress_preset(name)
            )
            preset_grid.addWidget(btn, idx // 2, idx % 2)
            self.compress_preset_buttons[pkey] = btn
        strategy_layout.addLayout(preset_grid)
        layout.addWidget(strategy_group)

        # Collapsible optional background cleanup & text darkening group.
        self.compress_enhance_group = QGroupBox(
            "Background Cleanup && Text Darkening", tab
        )
        self.compress_enhance_group.setCheckable(True)
        self.compress_enhance_group.setChecked(False)
        self.compress_enhance_group.toggled.connect(self._on_compress_enhance_toggled)
        cenh_outer = QVBoxLayout(self.compress_enhance_group)
        cenh_outer.setContentsMargins(6, 4, 6, 4)
        cenh_outer.setSpacing(0)

        self._compress_enhance_body = QWidget(self.compress_enhance_group)
        cenh_layout = QVBoxLayout(self._compress_enhance_body)
        cenh_layout.setContentsMargins(0, 2, 0, 2)
        cenh_layout.setSpacing(4)

        cenh_preset_row = QHBoxLayout()
        cenh_preset_row.setSpacing(3)
        self.compress_enhance_preset_buttons: dict[PresetName, QPushButton] = {}
        for ekey, elabel in PRESET_LABELS.items():
            short_label = "Standard" if ekey == "standard-scan" else elabel
            ebtn = QPushButton(short_label, self._compress_enhance_body)
            ebtn.setToolTip(elabel)
            ebtn.setCheckable(True)
            ebtn.setMinimumWidth(0)
            ebtn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            ebtn.setProperty("role", "preset")
            ebtn.clicked.connect(
                lambda _checked=False, name=ekey: self.apply_compress_enhance_preset(
                    name
                )
            )
            cenh_preset_row.addWidget(ebtn)
            self.compress_enhance_preset_buttons[ekey] = ebtn
        cenh_layout.addLayout(cenh_preset_row)

        self.compress_lightness_slider, self.compress_lightness_value_label = (
            self._add_slider_row(
                cenh_layout,
                "Page Lightness",
                self._on_compress_enhance_slider_changed,
            )
        )
        self.compress_darkness_slider, self.compress_darkness_value_label = (
            self._add_slider_row(
                cenh_layout,
                "Text Darkness",
                self._on_compress_enhance_slider_changed,
            )
        )
        self.compress_flatten_shadows_checkbox = QCheckBox(
            "Flatten Shadows", self._compress_enhance_body
        )
        self.compress_flatten_shadows_checkbox.setToolTip(
            "Flatten uneven lighting and page shadows."
        )
        self.compress_flatten_shadows_checkbox.toggled.connect(
            self._on_compress_flatten_toggled
        )
        cenh_layout.addWidget(self.compress_flatten_shadows_checkbox)
        (
            self.compress_shadow_strength_slider,
            self.compress_shadow_strength_value_label,
        ) = self._add_slider_row(
            cenh_layout,
            "Shadow Strength",
            self._on_compress_enhance_slider_changed,
        )
        self._compress_enhance_body.setVisible(False)
        cenh_outer.addWidget(self._compress_enhance_body)
        layout.addWidget(self.compress_enhance_group)

        # MRC-specific options.
        self.mrc_options_group = QGroupBox("MRC Settings", tab)
        mrc_layout = QVBoxLayout(self.mrc_options_group)
        mrc_layout.setContentsMargins(6, 4, 6, 6)
        mrc_layout.setSpacing(4)

        mrc_form = QFormLayout()
        mrc_form.setContentsMargins(0, 0, 0, 0)
        mrc_form.setSpacing(4)

        self.compress_mask_dpi_combo = QComboBox(self.mrc_options_group)
        self.compress_mask_dpi_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compress_mask_dpi_combo.setMinimumContentsLength(8)
        for label, dpi_val in MRC_MASK_DPI_OPTIONS:
            self.compress_mask_dpi_combo.addItem(label, dpi_val)
        self.compress_mask_dpi_combo.currentIndexChanged.connect(
            self._on_compress_control_changed
        )
        mrc_form.addRow("Mask DPI:", self.compress_mask_dpi_combo)

        self.compress_layer_dpi_combo = QComboBox(self.mrc_options_group)
        self.compress_layer_dpi_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compress_layer_dpi_combo.setMinimumContentsLength(8)
        for label, dpi_val in MRC_LAYER_DPI_OPTIONS:
            self.compress_layer_dpi_combo.addItem(label, dpi_val)
        self.compress_layer_dpi_combo.currentIndexChanged.connect(
            self._on_compress_control_changed
        )
        mrc_form.addRow("Layer DPI:", self.compress_layer_dpi_combo)
        mrc_layout.addLayout(mrc_form)

        mrc_flags_row = QHBoxLayout()
        mrc_flags_row.setSpacing(6)
        self.show_mrc_mask_checkbox = QCheckBox("Show MRC Mask", self.mrc_options_group)
        self.show_mrc_mask_checkbox.setToolTip(
            "Overlay the 1-bit MRC text mask on the preview."
        )
        self.show_mrc_mask_checkbox.toggled.connect(self._on_compress_control_changed)
        mrc_flags_row.addWidget(self.show_mrc_mask_checkbox)

        self.force_mrc_checkbox = QCheckBox("Force MRC", self.mrc_options_group)
        self.force_mrc_checkbox.setToolTip(
            "Convert non-photo raster pages to MRC even when larger than the "
            "original (keeps photo fallback and native vector pages intact)."
        )
        self.force_mrc_checkbox.toggled.connect(self._on_compress_control_changed)
        mrc_flags_row.addWidget(self.force_mrc_checkbox)
        mrc_layout.addLayout(mrc_flags_row)
        layout.addWidget(self.mrc_options_group)

        # Resolution-specific options.
        self.resolution_options_group = QGroupBox("Resolution Settings", tab)
        res_form = QFormLayout(self.resolution_options_group)
        res_form.setContentsMargins(6, 4, 6, 6)
        res_form.setSpacing(4)

        self.compress_target_dpi_combo = QComboBox(self.resolution_options_group)
        self.compress_target_dpi_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compress_target_dpi_combo.setMinimumContentsLength(8)
        for label, val in COMPRESS_TARGET_DPI_OPTIONS:
            self.compress_target_dpi_combo.addItem(label, val)
        self.compress_target_dpi_combo.currentIndexChanged.connect(
            self._on_compress_control_changed
        )
        res_form.addRow("Target DPI:", self.compress_target_dpi_combo)

        self.compress_codec_combo = QComboBox(self.resolution_options_group)
        self.compress_codec_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.compress_codec_combo.setMinimumContentsLength(8)
        for ckey, clabel in RESOLUTION_CODEC_LABELS.items():
            self.compress_codec_combo.addItem(clabel, ckey)
        self.compress_codec_combo.currentIndexChanged.connect(
            self._on_compress_control_changed
        )
        res_form.addRow("Codec:", self.compress_codec_combo)
        self.resolution_options_group.hide()
        layout.addWidget(self.resolution_options_group)

        # Shared compression options & action.
        output_group = QGroupBox("Output", tab)
        output_layout = QVBoxLayout(output_group)
        output_layout.setContentsMargins(6, 4, 6, 6)
        output_layout.setSpacing(4)

        out_flags_row = QHBoxLayout()
        out_flags_row.setSpacing(6)
        self.compress_grayscale_checkbox = QCheckBox("Grayscale", output_group)
        self.compress_grayscale_checkbox.toggled.connect(
            self._on_compress_control_changed
        )
        out_flags_row.addWidget(self.compress_grayscale_checkbox)

        self.compress_universal_jpeg_checkbox = QCheckBox(
            "Universal JPEG", output_group
        )
        self.compress_universal_jpeg_checkbox.setToolTip(
            "Force JPEG (/DCTDecode) instead of JPEG2000 for legacy viewers."
        )
        self.compress_universal_jpeg_checkbox.toggled.connect(
            self._on_compress_control_changed
        )
        out_flags_row.addWidget(self.compress_universal_jpeg_checkbox)
        output_layout.addLayout(out_flags_row)

        self.compress_preserve_first_page_checkbox = QCheckBox(
            "Preserve first page (book cover)", output_group
        )
        self.compress_preserve_first_page_checkbox.setChecked(True)
        self.compress_preserve_first_page_checkbox.setToolTip(
            "Keep page 1 untouched on multi-page PDFs (book covers)."
        )
        self.compress_preserve_first_page_checkbox.toggled.connect(
            self._on_compress_control_changed
        )
        output_layout.addWidget(self.compress_preserve_first_page_checkbox)

        out_form = QFormLayout()
        out_form.setContentsMargins(0, 0, 0, 0)
        out_form.setSpacing(4)

        self.compress_page_range_input = QLineEdit(output_group)
        self.compress_page_range_input.setPlaceholderText(
            "All (e.g. 2-49, 110, 115-399)"
        )
        self.compress_page_range_input.setToolTip(
            "Comma-separated pages or ranges; spaces and open bounds allowed "
            "(e.g. -10, 2-49, 110, 115-). Leave blank for all pages."
        )
        out_form.addRow("Pages:", self.compress_page_range_input)

        self.compress_skip_page_range_input = QLineEdit(output_group)
        self.compress_skip_page_range_input.setPlaceholderText(
            "None (e.g. 1, 10-15, 200-)"
        )
        self.compress_skip_page_range_input.setToolTip(
            "Comma-separated pages or ranges to skip (skipped pages stay "
            "untouched in the output; open bounds like -3 or 200- allowed)."
        )
        self.compress_skip_page_range_input.editingFinished.connect(
            self._on_compress_control_changed
        )
        out_form.addRow("Skip:", self.compress_skip_page_range_input)
        output_layout.addLayout(out_form)

        compress_actions_row = QHBoxLayout()
        compress_actions_row.setSpacing(6)
        self.compress_button = QPushButton("Compress PDF...", output_group)
        self.compress_button.setProperty("role", "primary")
        self.compress_button.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        save_key = _native_shortcut_text(QKeySequence.StandardKey.Save)
        self.compress_button.setToolTip(
            f"Compress PDF ({save_key}). Preserves text layers, bookmarks & links."
        )
        self.compress_button.clicked.connect(self.trigger_compress)
        compress_actions_row.addWidget(self.compress_button, stretch=1)

        self.add_compress_queue_button = QPushButton("Add to Queue", output_group)
        self.add_compress_queue_button.setProperty("role", "secondary")
        self.add_compress_queue_button.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.add_compress_queue_button.setToolTip(
            "Add this PDF and its current Compress settings to the batch queue."
        )
        self.add_compress_queue_button.clicked.connect(
            lambda _checked=False: self.add_current_to_queue("compress")
        )
        compress_actions_row.addWidget(self.add_compress_queue_button, stretch=1)
        output_layout.addLayout(compress_actions_row)

        self.compress_progress_bar = QProgressBar(output_group)
        self.compress_progress_bar.setMinimum(0)
        self.compress_progress_bar.setMaximum(100)
        self.compress_progress_bar.setValue(0)
        self.compress_progress_bar.hide()
        output_layout.addWidget(self.compress_progress_bar)

        self.cancel_compress_button = QPushButton("Cancel Compression", output_group)
        self.cancel_compress_button.setProperty("role", "danger")
        self.cancel_compress_button.clicked.connect(self.cancel_compress)
        self.cancel_compress_button.hide()
        output_layout.addWidget(self.cancel_compress_button)

        layout.addWidget(output_group)
        layout.addStretch(1)
        return tab

    def _build_queue_tab(self) -> QWidget:
        """Build batch Queue tab for staging and executing multiple PDFs."""
        tab = QWidget(self)
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(6)

        # Queued books list & item actions.
        list_group = QGroupBox("Queued Books", tab)
        list_layout = QVBoxLayout(list_group)
        list_layout.setContentsMargins(6, 4, 6, 6)
        list_layout.setSpacing(5)

        self.queue_list = QListWidget(list_group)
        self.queue_list.setWordWrap(True)
        self.queue_list.setToolTip(
            "Single-click to select; double-click to load and tweak settings."
        )
        self.queue_list.itemDoubleClicked.connect(
            lambda _item: self.edit_selected_queue_job()
        )
        self.queue_list.currentRowChanged.connect(
            lambda _row: self._update_queue_controls()
        )
        list_layout.addWidget(self.queue_list, stretch=1)

        item_actions_row = QHBoxLayout()
        item_actions_row.setSpacing(4)
        self.queue_edit_button = QPushButton("Edit", list_group)
        self.queue_edit_button.setToolTip(
            "Load the selected PDF and its queued settings into Enhance/Compress."
        )
        self.queue_edit_button.clicked.connect(self.edit_selected_queue_job)
        item_actions_row.addWidget(self.queue_edit_button)

        self.queue_remove_button = QPushButton("Remove", list_group)
        self.queue_remove_button.setToolTip("Remove the selected job from the queue.")
        self.queue_remove_button.clicked.connect(self.remove_selected_queue_job)
        item_actions_row.addWidget(self.queue_remove_button)

        self.queue_clear_done_button = QPushButton("Clear Done", list_group)
        self.queue_clear_done_button.setToolTip(
            "Remove completed and discarded jobs from the queue."
        )
        self.queue_clear_done_button.clicked.connect(self.clear_done_queue_jobs)
        item_actions_row.addWidget(self.queue_clear_done_button)

        self.queue_clear_all_button = QPushButton("Clear", list_group)
        self.queue_clear_all_button.setToolTip("Remove all jobs from the queue.")
        self.queue_clear_all_button.clicked.connect(self.clear_queue)
        item_actions_row.addWidget(self.queue_clear_all_button)
        list_layout.addLayout(item_actions_row)

        io_row = QHBoxLayout()
        io_row.setSpacing(6)
        self.queue_save_button = QPushButton("Save Queue...", list_group)
        self.queue_save_button.setToolTip(
            "Save the queue to a JSON file (passwords are never saved)."
        )
        self.queue_save_button.clicked.connect(self._on_save_queue_clicked)
        io_row.addWidget(self.queue_save_button)

        self.queue_load_button = QPushButton("Load Queue...", list_group)
        self.queue_load_button.setToolTip("Load queued jobs from a JSON file.")
        self.queue_load_button.clicked.connect(self._on_load_queue_clicked)
        io_row.addWidget(self.queue_load_button)
        list_layout.addLayout(io_row)

        layout.addWidget(list_group, stretch=1)

        # Execution options & controls.
        run_group = QGroupBox("Batch Run", tab)
        run_layout = QVBoxLayout(run_group)
        run_layout.setContentsMargins(6, 4, 6, 6)
        run_layout.setSpacing(5)

        guard_row = QHBoxLayout()
        guard_row.setSpacing(6)
        self.queue_discard_checkbox = QCheckBox("Discard if >", run_group)
        self.queue_discard_checkbox.setChecked(True)
        self.queue_discard_checkbox.setToolTip(
            "Discard output if its size exceeds this percentage of the original PDF."
        )
        guard_row.addWidget(self.queue_discard_checkbox)

        self.queue_max_size_spinbox = QSpinBox(run_group)
        self.queue_max_size_spinbox.setRange(10, 150)
        self.queue_max_size_spinbox.setValue(80)
        self.queue_max_size_spinbox.setSuffix("%")
        self.queue_max_size_spinbox.setButtonSymbols(
            QAbstractSpinBox.ButtonSymbols.NoButtons
        )
        self.queue_max_size_spinbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.queue_max_size_spinbox.setFixedWidth(58)
        self.queue_discard_checkbox.toggled.connect(
            lambda checked: self.queue_max_size_spinbox.setEnabled(
                checked and not self.is_busy
            )
        )
        guard_row.addWidget(self.queue_max_size_spinbox)

        guard_hint = QLabel("of original", run_group)
        guard_row.addWidget(guard_hint)
        guard_row.addStretch(1)
        run_layout.addLayout(guard_row)

        self.queue_run_button = QPushButton("Run Queue", run_group)
        self.queue_run_button.setProperty("role", "primary")
        self.queue_run_button.setToolTip(
            "Execute all pending, failed, or canceled jobs sequentially."
        )
        self.queue_run_button.clicked.connect(
            lambda _checked=False: self.trigger_run_queue()
        )
        run_layout.addWidget(self.queue_run_button)

        self.queue_status_label = QLabel("", run_group)
        self.queue_status_label.setWordWrap(True)
        self.queue_status_label.hide()
        run_layout.addWidget(self.queue_status_label)

        self.queue_progress_bar = QProgressBar(run_group)
        self.queue_progress_bar.setMinimum(0)
        self.queue_progress_bar.setMaximum(100)
        self.queue_progress_bar.setValue(0)
        self.queue_progress_bar.hide()
        run_layout.addWidget(self.queue_progress_bar)

        self.queue_cancel_button = QPushButton("Cancel Queue", run_group)
        self.queue_cancel_button.setProperty("role", "danger")
        self.queue_cancel_button.clicked.connect(self.cancel_queue)
        self.queue_cancel_button.hide()
        run_layout.addWidget(self.queue_cancel_button)

        layout.addWidget(run_group)
        return tab

    def _setup_shortcuts(self) -> None:
        """Bind standard window-level keyboard shortcuts."""
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.open_shortcut.activated.connect(self._on_open_shortcut)

        self.export_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        self.export_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.export_shortcut.activated.connect(self._on_save_shortcut)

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
        saved_preserve_first = _read_bool_setting(
            self._settings, "export/preserve_first_page", True
        )

        # Compress tab persisted settings.
        raw_strat = self._settings.value("compress/strategy")
        saved_strat: CompressionStrategy = "mrc"
        if isinstance(raw_strat, str):
            for s_key in COMPRESS_STRATEGY_LABELS:
                if raw_strat == s_key:
                    saved_strat = s_key
                    break

        raw_cpreset = self._settings.value("compress/preset")
        saved_cpreset: CompressionPreset = "balanced"
        if isinstance(raw_cpreset, str):
            for p_key in COMPRESS_PRESET_LABELS:
                if raw_cpreset == p_key:
                    saved_cpreset = p_key
                    break

        saved_mask_dpi = _read_optional_dpi_combo_setting(
            self._settings, "compress/mask_dpi"
        )
        saved_layer_dpi = _read_optional_dpi_combo_setting(
            self._settings, "compress/layer_dpi"
        )
        saved_target_dpi = _read_optional_dpi_combo_setting(
            self._settings, "compress/target_dpi"
        )

        raw_codec = self._settings.value("compress/codec")
        saved_codec: ResolutionCodec = "auto"
        if isinstance(raw_codec, str):
            for c_key in RESOLUTION_CODEC_LABELS:
                if raw_codec == c_key:
                    saved_codec = c_key
                    break

        saved_comp_gray = _read_bool_setting(
            self._settings, "compress/grayscale", False
        )
        saved_univ_jpeg = _read_bool_setting(
            self._settings, "compress/universal_jpeg", False
        )
        saved_show_mask = _read_bool_setting(
            self._settings, "compress/show_mask", False
        )
        saved_force_mrc = _read_bool_setting(
            self._settings, "compress/force_mrc", False
        )
        saved_comp_preserve_first = _read_bool_setting(
            self._settings, "compress/preserve_first_page", True
        )
        saved_cenh_enabled = _read_bool_setting(
            self._settings, "compress/enhance_enabled", False
        )
        cenh_config = EnhancementConfig(
            page_lightness=_read_float_setting(
                self._settings, "compress/page_lightness", defaults.page_lightness
            ),
            text_darkness=_read_float_setting(
                self._settings, "compress/text_darkness", defaults.text_darkness
            ),
            flatten_shadows=_read_bool_setting(
                self._settings,
                "compress/flatten_shadows",
                defaults.flatten_shadows,
            ),
            shadow_strength=_read_float_setting(
                self._settings, "compress/shadow_strength", defaults.shadow_strength
            ),
            grayscale=saved_comp_gray,
        )
        raw_cenh_preset = self._settings.value("compress/enhance_preset")
        restored_cenh_preset: PresetName | None = None
        if isinstance(raw_cenh_preset, str):
            for key in PRESETS:
                if raw_cenh_preset == key:
                    restored_cenh_preset = key
                    break

        raw_tab = self._settings.value("ui/active_tab")
        saved_tab: WindowMode = "compress" if raw_tab == "compress" else "enhance"

        self._updating_controls = True
        try:
            self.set_selected_dpi(saved_dpi)
            self.set_selected_compression(saved_comp)
            self.auto_grayscale_checkbox.setChecked(saved_auto_gray)
            self.preserve_first_page_checkbox.setChecked(saved_preserve_first)

            self._set_combo_by_data(self.compress_strategy_combo, saved_strat)
            self._set_active_compress_preset_indicator(saved_cpreset)
            self._set_combo_by_data(self.compress_mask_dpi_combo, saved_mask_dpi)
            self._set_combo_by_data(self.compress_layer_dpi_combo, saved_layer_dpi)
            self._set_combo_by_data(self.compress_target_dpi_combo, saved_target_dpi)
            self._set_combo_by_data(self.compress_codec_combo, saved_codec)
            self.compress_grayscale_checkbox.setChecked(saved_comp_gray)
            self.compress_universal_jpeg_checkbox.setChecked(saved_univ_jpeg)
            self.compress_preserve_first_page_checkbox.setChecked(
                saved_comp_preserve_first
            )
            self.show_mrc_mask_checkbox.setChecked(saved_show_mask)
            self.force_mrc_checkbox.setChecked(saved_force_mrc)
            self.compress_enhance_group.setChecked(saved_cenh_enabled)
            self._compress_enhance_body.setVisible(saved_cenh_enabled)
            self._apply_compress_enhance_config(cenh_config)
            self._set_active_compress_enhance_preset(restored_cenh_preset)
            self._sync_compress_strategy_visibility()
            self.set_active_mode(saved_tab)
        finally:
            self._updating_controls = False

    def save_settings(self) -> None:
        """Persist window geometry, last folder, enhancement, and compress settings."""
        config = self.current_config()
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._settings.setValue("paths/last_open_dir", self._last_open_dir)
        self._settings.setValue("ui/active_tab", self.active_mode)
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
        self._settings.setValue(
            "export/preserve_first_page",
            self.preserve_first_page_checkbox.isChecked(),
        )

        comp_opts = self.current_compress_options()
        self._settings.setValue("compress/strategy", comp_opts.strategy)
        self._settings.setValue("compress/preset", comp_opts.preset)
        if comp_opts.keep_original_mask_dpi:
            mdpi_val: str | int = _ORIGINAL_DPI_SETTING
        elif comp_opts.mask_dpi is not None:
            mdpi_val = comp_opts.mask_dpi
        else:
            mdpi_val = _AUTO_DPI_SETTING
        self._settings.setValue("compress/mask_dpi", mdpi_val)

        if comp_opts.keep_original_layer_dpi:
            ldpi_val: str | int = _ORIGINAL_DPI_SETTING
        elif comp_opts.layer_dpi is not None:
            ldpi_val = comp_opts.layer_dpi
        else:
            ldpi_val = _AUTO_DPI_SETTING
        self._settings.setValue("compress/layer_dpi", ldpi_val)
        if comp_opts.keep_original_dpi:
            tdpi_val: str | int = _ORIGINAL_DPI_SETTING
        elif comp_opts.target_dpi is not None:
            tdpi_val = comp_opts.target_dpi
        else:
            tdpi_val = _AUTO_DPI_SETTING
        self._settings.setValue("compress/target_dpi", tdpi_val)
        self._settings.setValue("compress/codec", comp_opts.resolution_codec)
        self._settings.setValue("compress/grayscale", comp_opts.grayscale)
        self._settings.setValue("compress/universal_jpeg", comp_opts.universal_jpeg)
        self._settings.setValue(
            "compress/show_mask", self.show_mrc_mask_checkbox.isChecked()
        )
        self._settings.setValue(
            "compress/force_mrc", self.force_mrc_checkbox.isChecked()
        )
        self._settings.setValue(
            "compress/preserve_first_page",
            self.compress_preserve_first_page_checkbox.isChecked(),
        )
        self._settings.setValue(
            "compress/enhance_enabled", self.compress_enhance_group.isChecked()
        )
        self._settings.setValue(
            "compress/enhance_preset",
            self._active_compress_enhance_preset
            if self._active_compress_enhance_preset is not None
            else "",
        )
        self._settings.setValue(
            "compress/page_lightness", self.compress_lightness_slider.value() / 100.0
        )
        self._settings.setValue(
            "compress/text_darkness", self.compress_darkness_slider.value() / 100.0
        )
        self._settings.setValue(
            "compress/flatten_shadows",
            self.compress_flatten_shadows_checkbox.isChecked(),
        )
        self._settings.setValue(
            "compress/shadow_strength",
            self.compress_shadow_strength_slider.value() / 100.0,
        )
        self._settings.sync()

    @staticmethod
    def _set_combo_by_data(combo: QComboBox, target: object) -> None:
        """Select the first combo item matching ``target`` data (or index 0)."""
        for idx in range(combo.count()):
            if combo.itemData(idx) == target:
                combo.setCurrentIndex(idx)
                return
        combo.setCurrentIndex(0)

    def _set_active_compress_preset_indicator(self, preset: CompressionPreset) -> None:
        """Update Compress preset button checked states without triggering clicks."""
        self._active_compress_preset = preset
        for key, btn in self.compress_preset_buttons.items():
            btn.blockSignals(True)
            try:
                btn.setChecked(key == preset)
            finally:
                btn.blockSignals(False)

    def _sync_compress_strategy_visibility(self) -> None:
        """Show MRC settings or Resolution settings to match the active strategy."""
        is_mrc = self.selected_compress_strategy() == "mrc"
        self.mrc_options_group.setVisible(is_mrc)
        self.resolution_options_group.setVisible(not is_mrc)

    def selected_compress_strategy(self) -> CompressionStrategy:
        """Return the active Compress tab strategy."""
        data = self.compress_strategy_combo.currentData()
        if data == "resolution":
            return "resolution"
        return "mrc"

    def set_selected_compress_strategy(self, strategy: CompressionStrategy) -> None:
        """Select ``strategy`` in the Compress strategy dropdown."""
        self._set_combo_by_data(self.compress_strategy_combo, strategy)
        self._sync_compress_strategy_visibility()

    def apply_compress_preset(self, preset: CompressionPreset) -> None:
        """Activate a Compress preset, resetting custom DPI overrides to Auto."""
        self._updating_controls = True
        try:
            self._set_active_compress_preset_indicator(preset)
            self.compress_mask_dpi_combo.setCurrentIndex(0)
            self.compress_layer_dpi_combo.setCurrentIndex(0)
            self.compress_target_dpi_combo.setCurrentIndex(0)
        finally:
            self._updating_controls = False
        self.statusBar().showMessage(
            f"Applied compression preset: {COMPRESS_PRESET_LABELS[preset]}"
        )
        if self.active_mode == "compress":
            self._schedule_preview_update(immediate=True)

    def _apply_compress_enhance_config(self, config: EnhancementConfig) -> None:
        """Sync Compress-tab cleanup/darkening controls to ``config``."""
        was_updating = self._updating_controls
        self._updating_controls = True
        try:
            self.compress_lightness_slider.setValue(
                int(round(config.page_lightness * 100))
            )
            self.compress_darkness_slider.setValue(
                int(round(config.text_darkness * 100))
            )
            self.compress_flatten_shadows_checkbox.setChecked(config.flatten_shadows)
            self.compress_shadow_strength_slider.setValue(
                int(round(config.shadow_strength * 100))
            )
            self.compress_shadow_strength_slider.setEnabled(config.flatten_shadows)
        finally:
            self._updating_controls = was_updating

    def _set_active_compress_enhance_preset(self, preset: PresetName | None) -> None:
        """Update Compress-tab enhancement preset button checked states."""
        self._active_compress_enhance_preset = preset
        for key, btn in self.compress_enhance_preset_buttons.items():
            btn.blockSignals(True)
            try:
                btn.setChecked(key == preset)
            finally:
                btn.blockSignals(False)

    def apply_compress_enhance_preset(self, preset_name: PresetName) -> None:
        """Enable Compress-tab cleanup/darkening and apply a named preset."""
        config = PRESETS[preset_name]
        self._updating_controls = True
        try:
            self.compress_enhance_group.setChecked(True)
            self._compress_enhance_body.setVisible(True)
            self._apply_compress_enhance_config(config)
            self._set_active_compress_enhance_preset(preset_name)
        finally:
            self._updating_controls = False
        self.statusBar().showMessage(
            f"Applied cleanup preset in Compress mode: {PRESET_LABELS[preset_name]}"
        )
        if self.active_mode == "compress":
            self._schedule_preview_update(immediate=True)

    def current_compress_enhancement(self) -> EnhancementConfig | None:
        """Return active Compress-tab ``EnhancementConfig``, or ``None`` if disabled."""
        if not self.compress_enhance_group.isChecked():
            return None
        return EnhancementConfig(
            page_lightness=self.compress_lightness_slider.value() / 100.0,
            text_darkness=self.compress_darkness_slider.value() / 100.0,
            flatten_shadows=self.compress_flatten_shadows_checkbox.isChecked(),
            shadow_strength=self.compress_shadow_strength_slider.value() / 100.0,
            grayscale=self.compress_grayscale_checkbox.isChecked(),
        )

    def current_compress_options(self) -> CompressionOptions:
        """Build :class:`CompressionOptions` from the Compress tab controls."""
        mask_data = self.compress_mask_dpi_combo.currentData()
        keep_orig_mask = mask_data == _ORIGINAL_DPI_SETTING
        mask_dpi = int(mask_data) if isinstance(mask_data, int) else None

        layer_data = self.compress_layer_dpi_combo.currentData()
        keep_orig_layer = layer_data == _ORIGINAL_DPI_SETTING
        layer_dpi = int(layer_data) if isinstance(layer_data, int) else None

        tdpi_data = self.compress_target_dpi_combo.currentData()
        keep_orig = tdpi_data == _ORIGINAL_DPI_SETTING
        target_dpi = int(tdpi_data) if isinstance(tdpi_data, int) else None

        codec_data = self.compress_codec_combo.currentData()
        codec: ResolutionCodec = "auto"
        if isinstance(codec_data, str):
            for c_key in RESOLUTION_CODEC_LABELS:
                if codec_data == c_key:
                    codec = c_key
                    break

        raw_range = self.compress_page_range_input.text().strip()
        raw_skip = self.compress_skip_page_range_input.text().strip()
        return CompressionOptions(
            strategy=self.selected_compress_strategy(),
            preset=self._active_compress_preset,
            mask_dpi=mask_dpi,
            keep_original_mask_dpi=keep_orig_mask,
            layer_dpi=layer_dpi,
            keep_original_layer_dpi=keep_orig_layer,
            target_dpi=target_dpi,
            keep_original_dpi=keep_orig,
            resolution_codec=codec,
            grayscale=self.compress_grayscale_checkbox.isChecked(),
            universal_jpeg=self.compress_universal_jpeg_checkbox.isChecked(),
            page_range=raw_range if raw_range else None,
            skip_page_range=raw_skip if raw_skip else None,
            never_inflate=not self.force_mrc_checkbox.isChecked(),
            preserve_first_page=self.compress_preserve_first_page_checkbox.isChecked(),
            enhancement=self.current_compress_enhancement(),
        )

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
        """Add a compact single-row labeled 0-100 percentage slider."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        title_label = QLabel(title)
        title_label.setFixedWidth(88)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(0)
        slider.setMaximum(100)
        slider.setMinimumWidth(60)
        value_label = QLabel("0%")
        value_label.setFixedWidth(30)
        value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        slider.valueChanged.connect(lambda val, lbl=value_label: lbl.setText(f"{val}%"))
        if callable(on_change):
            slider.valueChanged.connect(on_change)
        row.addWidget(title_label)
        row.addWidget(slider, stretch=1)
        row.addWidget(value_label)
        parent_layout.addLayout(row)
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
            if self.active_mode == "compress":
                self.preview.set_compress_labels(
                    self._current_page_original_dpi,
                    original_bytes=self._current_page_original_bytes,
                    compressed_bytes=self._last_compressed_bytes,
                    detail_label=self._last_compress_detail,
                )
            else:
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
        raw_skip = self.skip_page_range_input.text().strip()
        return ExportOptions(
            dpi=self.selected_dpi(),
            enhancement=self.current_config(),
            page_range=raw_range if raw_range else None,
            skip_page_range=raw_skip if raw_skip else None,
            compression=self.selected_compression(),
            auto_grayscale=self.auto_grayscale_checkbox.isChecked(),
            preserve_first_page=self.preserve_first_page_checkbox.isChecked(),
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
        if self.is_busy:
            self._show_error(
                "Operation in Progress",
                "Cancel or wait for the current operation before opening another PDF.",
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
        self.skip_page_range_input.clear()
        self.compress_page_range_input.clear()
        self.compress_skip_page_range_input.clear()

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
        if self._document_path is None or self._doc is None or self.is_busy:
            return False

        options = self.current_export_options()
        try:
            resolve_selected_pages(
                options.page_range,
                options.skip_page_range,
                self.page_count,
                preserve_first_page=options.preserve_first_page,
            )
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
        if self._document_path is None or self._doc is None or self.is_busy:
            return False

        dst = Path(output_path)
        opts = options if options is not None else self.current_export_options()

        try:
            resolve_selected_pages(
                opts.page_range,
                opts.skip_page_range,
                self.page_count,
                preserve_first_page=opts.preserve_first_page,
            )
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

    def trigger_compress(self) -> bool:
        """Validate compression settings, prompt Save As, and launch background run."""
        if self._document_path is None or self._doc is None or self.is_busy:
            return False

        options = self.current_compress_options()
        try:
            resolve_selected_pages(
                options.page_range,
                options.skip_page_range,
                self.page_count,
                preserve_first_page=options.preserve_first_page,
            )
        except ValueError as exc:
            self._show_error("Invalid Page Range", str(exc))
            return False

        suggested = (
            default_mrc_output_path(self._document_path)
            if options.strategy == "mrc"
            else default_compressed_output_path(self._document_path)
        )
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save MRC PDF" if options.strategy == "mrc" else "Save Compressed PDF",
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

        return self.start_compress(output_path, options=options)

    def start_compress(
        self,
        output_path: Path | str,
        *,
        options: CompressionOptions | None = None,
    ) -> bool:
        """Start compressing the open document to ``output_path`` in the background."""
        if self._document_path is None or self._doc is None or self.is_busy:
            return False

        dst = Path(output_path)
        opts = options if options is not None else self.current_compress_options()

        try:
            resolve_selected_pages(
                opts.page_range,
                opts.skip_page_range,
                self.page_count,
                preserve_first_page=opts.preserve_first_page,
            )
        except ValueError as exc:
            self._show_error("Invalid Page Range", str(exc))
            return False

        worker = PdfCompressWorker(
            input_path=self._document_path,
            output_path=dst,
            options=opts,
            password=self._document_password,
        )
        worker.signals.progress.connect(self._on_compress_progress)
        worker.signals.finished.connect(self._on_compress_finished)
        worker.signals.cancelled.connect(self._on_compress_cancelled)
        worker.signals.failed.connect(self._on_compress_failed)

        self._active_compress_worker = worker
        self.compress_progress_bar.setMaximum(max(1, self.page_count))
        self.compress_progress_bar.setValue(0)
        self.compress_progress_bar.show()
        self.cancel_compress_button.setEnabled(True)
        self.cancel_compress_button.show()
        self._update_navigation_state()
        self.statusBar().showMessage(f"Compressing to {dst.name}...")

        self._thread_pool.start(worker)
        return True

    def cancel_compress(self) -> None:
        """Request cancellation of the currently running background compression."""
        if self._active_compress_worker is None:
            return
        self.cancel_compress_button.setEnabled(False)
        self.statusBar().showMessage("Cancelling compression...")
        self._active_compress_worker.cancel()

    def _finish_compress_ui(self) -> None:
        """Reset compression progress widgets and re-enable controls."""
        self._active_compress_worker = None
        self.compress_progress_bar.hide()
        self.cancel_compress_button.hide()
        self._update_navigation_state()

    def _on_compress_progress(self, completed: int, total: int) -> None:
        self.compress_progress_bar.setMaximum(max(1, total))
        self.compress_progress_bar.setValue(completed)
        if completed >= total:
            self.statusBar().showMessage(
                f"Optimizing and saving PDF ({completed} of {total})..."
            )
        else:
            self.statusBar().showMessage(f"Compressing page {completed} of {total}...")
        self.compress_progress.emit(completed, total)

    def _on_compress_finished(self, stats_obj: object) -> None:
        self._finish_compress_ui()
        if isinstance(stats_obj, CompressionStats):
            self.statusBar().showMessage(
                f"Compressed {stats_obj.output_path.name}: {stats_obj.format_summary()}"
            )
        else:
            self.statusBar().showMessage("Compression complete.")
        self.compress_finished.emit(stats_obj)

    def _on_compress_cancelled(self) -> None:
        self._finish_compress_ui()
        self.statusBar().showMessage("Compression cancelled.")
        self.compress_cancelled.emit()

    def _on_compress_failed(self, message: str) -> None:
        self._finish_compress_ui()
        self._show_error("Compression Failed", message)
        self.compress_failed.emit(message)

    # ------------------------------------------------------------------
    # Batch Queue management & execution
    # ------------------------------------------------------------------

    def _find_queue_index(self, input_path: Path) -> int | None:
        """Return index of existing queued job matching ``input_path``, or ``None``."""
        target = input_path.resolve()
        for idx, job in enumerate(self._queue_jobs):
            if job.input_path.resolve() == target:
                return idx
        return None

    def _sync_queue_add_buttons(self) -> None:
        """Toggle Add/Update Queue button labels based on whether open PDF is queued."""
        is_queued = (
            self._document_path is not None
            and self._find_queue_index(self._document_path) is not None
        )
        label = "Update Queue" if is_queued else "Add to Queue"
        self.add_enhance_queue_button.setText(label)
        self.add_compress_queue_button.setText(label)

    def _refresh_queue_list(self, *, select_row: int | None = None) -> None:
        """Rebuild the Queue QListWidget items and update the Queue tab badge."""
        prev_row = (
            select_row if select_row is not None else self.queue_list.currentRow()
        )
        self.queue_list.blockSignals(True)
        try:
            self.queue_list.clear()
            for job in self._queue_jobs:
                badge = STATUS_BADGES.get(job.status, job.status)
                line1 = f"{job.input_path.name}  [{badge}]"
                line2 = job.detail if job.detail else job.summary_line()
                item = QListWidgetItem(f"{line1}\n{line2}")
                item.setToolTip(job.tooltip_text())
                self.queue_list.addItem(item)
            if self._queue_jobs and 0 <= prev_row < len(self._queue_jobs):
                self.queue_list.setCurrentRow(prev_row)
        finally:
            self.queue_list.blockSignals(False)

        self.mode_tabs.setTabText(2, f"Queue ({len(self._queue_jobs)})")
        self._sync_queue_add_buttons()
        self._update_queue_controls()

    def _update_queue_controls(self) -> None:
        """Sync enabled state of Queue tab controls with selection and busy state."""
        busy = self.is_busy
        has_jobs = bool(self._queue_jobs)
        has_sel = 0 <= self.queue_list.currentRow() < len(self._queue_jobs)
        has_runnable = any(job.is_runnable for job in self._queue_jobs)
        has_done = any(job.status in ("done", "discarded") for job in self._queue_jobs)

        self.queue_list.setEnabled(not busy)
        self.queue_edit_button.setEnabled(has_sel and not busy)
        self.queue_remove_button.setEnabled(has_sel and not busy)
        self.queue_clear_done_button.setEnabled(has_done and not busy)
        self.queue_clear_all_button.setEnabled(has_jobs and not busy)
        self.queue_save_button.setEnabled(has_jobs and not busy)
        self.queue_load_button.setEnabled(not busy)
        self.queue_discard_checkbox.setEnabled(not busy)
        self.queue_max_size_spinbox.setEnabled(
            self.queue_discard_checkbox.isChecked() and not busy
        )
        self.queue_run_button.setEnabled(has_runnable and not busy)

    def add_current_to_queue(self, mode: QueueJobMode | None = None) -> bool:
        """Add or update the currently open PDF in the batch queue.

        Args:
            mode: Explicit ``"enhance"`` or ``"compress"`` mode, or ``None`` to
                use :attr:`active_mode`.

        Returns:
            ``True`` if the job was added or updated, ``False`` on validation
            error or when no document is open.
        """
        if self._document_path is None or self._doc is None or self.is_busy:
            return False

        target_mode: QueueJobMode = mode if mode is not None else self.active_mode
        if target_mode == "enhance":
            export_opts = self.current_export_options()
            try:
                resolve_selected_pages(
                    export_opts.page_range,
                    export_opts.skip_page_range,
                    self.page_count,
                    preserve_first_page=export_opts.preserve_first_page,
                )
            except ValueError as exc:
                self._show_error("Invalid Page Range", str(exc))
                return False
            output_path = default_output_path(self._document_path)
            job = QueueJob(
                input_path=self._document_path,
                output_path=output_path,
                mode="enhance",
                export_options=export_opts,
                password=self._document_password,
            )
        else:
            comp_opts = self.current_compress_options()
            try:
                resolve_selected_pages(
                    comp_opts.page_range,
                    comp_opts.skip_page_range,
                    self.page_count,
                    preserve_first_page=comp_opts.preserve_first_page,
                )
            except ValueError as exc:
                self._show_error("Invalid Page Range", str(exc))
                return False
            output_path = (
                default_mrc_output_path(self._document_path)
                if comp_opts.strategy == "mrc"
                else default_compressed_output_path(self._document_path)
            )
            job = QueueJob(
                input_path=self._document_path,
                output_path=output_path,
                mode="compress",
                compression_options=comp_opts,
                password=self._document_password,
            )

        existing_idx = self._find_queue_index(self._document_path)
        if existing_idx is not None:
            self._queue_jobs[existing_idx] = job
            self._refresh_queue_list(select_row=existing_idx)
            self.statusBar().showMessage(
                f"Updated queued job for {self._document_path.name} "
                f"({job.summary_line()})."
            )
        else:
            self._queue_jobs.append(job)
            self._refresh_queue_list(select_row=len(self._queue_jobs) - 1)
            self.statusBar().showMessage(
                f"Added {self._document_path.name} to queue "
                f"({len(self._queue_jobs)} total)."
            )
        return True

    def _apply_enhance_options_to_ui(self, opts: ExportOptions) -> None:
        """Restore Enhance tab controls from ``opts`` without extra preview runs."""
        self._apply_config_to_controls(opts.enhancement)
        matched_preset: PresetName | None = None
        for key, preset_cfg in PRESETS.items():
            if preset_cfg == opts.enhancement:
                matched_preset = key
                break
        self._set_active_preset_indicator(matched_preset)

        self._updating_controls = True
        try:
            self.set_selected_dpi(opts.dpi)
            self.set_selected_compression(opts.compression)
            self.auto_grayscale_checkbox.setChecked(opts.auto_grayscale)
            self.preserve_first_page_checkbox.setChecked(opts.preserve_first_page)
            self.page_range_input.setText(opts.page_range or "")
            self.skip_page_range_input.setText(opts.skip_page_range or "")
        finally:
            self._updating_controls = False

    def _apply_compress_options_to_ui(self, opts: CompressionOptions) -> None:
        """Restore Compress tab controls from ``opts`` without extra preview runs."""
        self._updating_controls = True
        try:
            self._set_combo_by_data(self.compress_strategy_combo, opts.strategy)
            self._set_active_compress_preset_indicator(opts.preset)

            if opts.keep_original_mask_dpi:
                mask_data: int | str | None = _ORIGINAL_DPI_SETTING
            else:
                mask_data = opts.mask_dpi
            self._set_combo_by_data(self.compress_mask_dpi_combo, mask_data)

            if opts.keep_original_layer_dpi:
                layer_data: int | str | None = _ORIGINAL_DPI_SETTING
            else:
                layer_data = opts.layer_dpi
            self._set_combo_by_data(self.compress_layer_dpi_combo, layer_data)

            if opts.keep_original_dpi:
                target_data: int | str | None = _ORIGINAL_DPI_SETTING
            else:
                target_data = opts.target_dpi
            self._set_combo_by_data(self.compress_target_dpi_combo, target_data)

            self._set_combo_by_data(self.compress_codec_combo, opts.resolution_codec)
            self.compress_grayscale_checkbox.setChecked(opts.grayscale)
            self.compress_universal_jpeg_checkbox.setChecked(opts.universal_jpeg)
            self.force_mrc_checkbox.setChecked(not opts.never_inflate)
            self.compress_preserve_first_page_checkbox.setChecked(
                opts.preserve_first_page
            )
            self.compress_page_range_input.setText(opts.page_range or "")
            self.compress_skip_page_range_input.setText(opts.skip_page_range or "")

            has_enh = opts.enhancement is not None
            self.compress_enhance_group.setChecked(has_enh)
            self._compress_enhance_body.setVisible(has_enh)
            if opts.enhancement is not None:
                self._apply_compress_enhance_config(opts.enhancement)
                matched_cenh: PresetName | None = None
                for key, preset_cfg in PRESETS.items():
                    if (
                        preset_cfg.page_lightness == opts.enhancement.page_lightness
                        and preset_cfg.text_darkness == opts.enhancement.text_darkness
                        and preset_cfg.flatten_shadows
                        == opts.enhancement.flatten_shadows
                        and preset_cfg.shadow_strength
                        == opts.enhancement.shadow_strength
                    ):
                        matched_cenh = key
                        break
                self._set_active_compress_enhance_preset(matched_cenh)
            else:
                self._set_active_compress_enhance_preset(None)
            self._sync_compress_strategy_visibility()
        finally:
            self._updating_controls = False

    def edit_queue_job(self, index: int) -> bool:
        """Load the queued job at ``index`` into the editor for tweaking."""
        if self.is_busy or not (0 <= index < len(self._queue_jobs)):
            return False
        job = self._queue_jobs[index]
        already_open = (
            self._document_path is not None
            and self._document_path.resolve() == job.input_path.resolve()
        )
        if not already_open:
            if not self.open_document(job.input_path, password=job.password):
                return False
            if self._document_password is not None:
                job.password = self._document_password

        if job.mode == "enhance" and job.export_options is not None:
            self._apply_enhance_options_to_ui(job.export_options)
            self.set_active_mode("enhance")
        elif job.mode == "compress" and job.compression_options is not None:
            self._apply_compress_options_to_ui(job.compression_options)
            self.set_active_mode("compress")
        self._schedule_preview_update(immediate=True)
        self.statusBar().showMessage(
            f"Loaded queued settings for {job.input_path.name} — tweak and click "
            f"'Update Queue'."
        )
        return True

    def edit_selected_queue_job(self) -> bool:
        """Load the currently selected job in the Queue list for tweaking."""
        return self.edit_queue_job(self.queue_list.currentRow())

    def remove_selected_queue_job(self) -> bool:
        """Remove the currently selected job from the batch queue."""
        row = self.queue_list.currentRow()
        if self.is_busy or not (0 <= row < len(self._queue_jobs)):
            return False
        removed = self._queue_jobs.pop(row)
        next_row = min(row, len(self._queue_jobs) - 1) if self._queue_jobs else None
        self._refresh_queue_list(select_row=next_row)
        self.statusBar().showMessage(f"Removed {removed.input_path.name} from queue.")
        return True

    def clear_done_queue_jobs(self) -> int:
        """Remove all ``done`` and ``discarded`` jobs from the queue."""
        if self.is_busy:
            return 0
        before = len(self._queue_jobs)
        self._queue_jobs = [
            job for job in self._queue_jobs if job.status not in ("done", "discarded")
        ]
        removed = before - len(self._queue_jobs)
        self._refresh_queue_list()
        if removed:
            self.statusBar().showMessage(f"Cleared {removed} finished job(s).")
        return removed

    def clear_queue(self) -> None:
        """Remove all jobs from the batch queue."""
        if self.is_busy:
            return
        self._queue_jobs.clear()
        self._refresh_queue_list()
        self.statusBar().showMessage("Cleared batch queue.")

    def save_queue_to_file(self, path: Path) -> bool:
        """Persist the current queue to ``path`` as JSON (omitting passwords)."""
        try:
            save_queue_json(self._queue_jobs, path)
        except Exception as exc:  # noqa: BLE001
            self._show_error("Save Queue Failed", str(exc))
            return False
        self.statusBar().showMessage(
            f"Saved {len(self._queue_jobs)} queued job(s) to {path.name}."
        )
        return True

    def load_queue_from_file(self, path: Path) -> bool:
        """Load queued jobs from a JSON file, updating duplicates in place."""
        if self.is_busy:
            return False
        try:
            loaded = load_queue_json(path)
        except Exception as exc:  # noqa: BLE001
            self._show_error("Load Queue Failed", str(exc))
            return False

        for job in loaded:
            existing_idx = self._find_queue_index(job.input_path)
            if existing_idx is not None:
                job.password = self._queue_jobs[existing_idx].password
                self._queue_jobs[existing_idx] = job
            else:
                self._queue_jobs.append(job)
        self._refresh_queue_list()
        self.statusBar().showMessage(
            f"Loaded {len(loaded)} job(s) from {path.name} "
            f"({len(self._queue_jobs)} total in queue)."
        )
        return True

    def _on_save_queue_clicked(self) -> None:
        if not self._queue_jobs or self.is_busy:
            return
        start_dir = self._last_open_dir or str(self._queue_jobs[0].input_path.parent)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save Queue",
            str(Path(start_dir) / "dark_pdf_queue.json"),
            "JSON Files (*.json)",
        )
        if selected:
            out_path = Path(selected)
            if out_path.suffix.lower() != ".json":
                out_path = out_path.with_suffix(".json")
            self.save_queue_to_file(out_path)

    def _on_load_queue_clicked(self) -> None:
        if self.is_busy:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Load Queue",
            self._last_open_dir,
            "JSON Files (*.json);;All Files (*)",
        )
        if selected:
            self.load_queue_from_file(Path(selected))

    def trigger_run_queue(self, *, confirm_overwrite: bool = True) -> bool:
        """Start sequential execution of all runnable jobs in the batch queue.

        Args:
            confirm_overwrite: When ``True``, prompt once before running if any
                target output PDF already exists on disk.

        Returns:
            ``True`` if the background queue worker started, ``False`` otherwise.
        """
        if self.is_busy:
            return False
        runnable: list[tuple[int, QueueJob]] = [
            (idx, job) for idx, job in enumerate(self._queue_jobs) if job.is_runnable
        ]
        if not runnable:
            self.statusBar().showMessage("No pending jobs to run in the queue.")
            return False

        if confirm_overwrite:
            existing_outputs = [
                job.output_path.name
                for _idx, job in runnable
                if job.output_path.exists()
            ]
            if existing_outputs:
                preview_names = "\n".join(f"• {name}" for name in existing_outputs[:6])
                if len(existing_outputs) > 6:
                    preview_names += f"\n… and {len(existing_outputs) - 6} more"
                reply = QMessageBox.question(
                    self,
                    "Overwrite Existing Files?",
                    f"{len(existing_outputs)} output file(s) already exist and may be "
                    f"overwritten:\n\n{preview_names}\n\nContinue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return False

        max_size_pct: float | None = (
            float(self.queue_max_size_spinbox.value())
            if self.queue_discard_checkbox.isChecked()
            else None
        )
        self._queue_run_total = len(runnable)
        self._queue_run_completed = 0

        worker = PdfQueueWorker(runnable, max_size_percent=max_size_pct)
        worker.signals.job_started.connect(self._on_queue_job_started)
        worker.signals.job_progress.connect(self._on_queue_job_progress)
        worker.signals.job_finished.connect(self._on_queue_job_finished)
        worker.signals.queue_finished.connect(self._on_queue_finished)
        self._active_queue_worker = worker

        self.queue_status_label.setText(
            f"Starting queue ({self._queue_run_total} book(s))..."
        )
        self.queue_status_label.show()
        self.queue_progress_bar.setMaximum(100)
        self.queue_progress_bar.setValue(0)
        self.queue_progress_bar.show()
        self.queue_cancel_button.setEnabled(True)
        self.queue_cancel_button.show()
        self._update_navigation_state()

        self.statusBar().showMessage(
            f"Running batch queue ({self._queue_run_total} book(s))..."
        )
        self._thread_pool.start(worker)
        return True

    def cancel_queue(self) -> None:
        """Request cooperative cancellation of the currently running batch queue."""
        if self._active_queue_worker is None:
            return
        self.queue_cancel_button.setEnabled(False)
        self.queue_status_label.setText("Cancelling queue...")
        self.statusBar().showMessage("Cancelling batch queue...")
        self._active_queue_worker.cancel()

    def _on_queue_job_started(self, job_index: int) -> None:
        if 0 <= job_index < len(self._queue_jobs):
            job = self._queue_jobs[job_index]
            job.status = "running"
            job.detail = ""
            self._refresh_queue_list(select_row=job_index)
            book_num = self._queue_run_completed + 1
            self.queue_status_label.setText(
                f"Book {book_num}/{self._queue_run_total}: {job.input_path.name}"
            )
            self.queue_progress_bar.setValue(0)
            self.statusBar().showMessage(
                f"Queue [{book_num}/{self._queue_run_total}] "
                f"Processing {job.input_path.name}..."
            )
        self.queue_job_started.emit(job_index)

    def _on_queue_job_progress(
        self, job_index: int, completed: int, total: int
    ) -> None:
        self.queue_progress_bar.setMaximum(max(1, total))
        self.queue_progress_bar.setValue(completed)
        if 0 <= job_index < len(self._queue_jobs):
            name = self._queue_jobs[job_index].input_path.name
            book_num = self._queue_run_completed + 1
            self.queue_status_label.setText(
                f"Book {book_num}/{self._queue_run_total}: {name} "
                f"(page {completed}/{total})"
            )

    def _on_queue_job_finished(self, job_index: int, status: str, detail: str) -> None:
        self._queue_run_completed += 1
        if 0 <= job_index < len(self._queue_jobs):
            job = self._queue_jobs[job_index]
            job.status = cast(QueueJobStatus, status)
            job.detail = detail
            self._refresh_queue_list(select_row=job_index)
        self.queue_job_finished.emit(job_index, status, detail)

    def _on_queue_finished(
        self, done: int, discarded: int, failed: int, canceled: int
    ) -> None:
        self._active_queue_worker = None
        self.queue_status_label.hide()
        self.queue_progress_bar.hide()
        self.queue_cancel_button.hide()
        self._update_navigation_state()

        parts: list[str] = [f"{done} done"]
        if discarded:
            parts.append(f"{discarded} discarded")
        if failed:
            parts.append(f"{failed} failed")
        if canceled:
            parts.append(f"{canceled} canceled")
        summary = "Queue finished: " + ", ".join(parts) + "."
        self.statusBar().showMessage(summary)
        self.queue_finished.emit(done, discarded, failed, canceled)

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
        self._last_compressed_bytes = None
        self._last_compress_detail = ""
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
        """Launch a background preview worker for the active Enhance or Compress tab."""
        if self._current_original_rgb is None:
            return
        self._preview_request_id += 1
        request_id = self._preview_request_id

        if self.active_mode == "compress":
            if self._document_path is None:
                return
            comp_worker = PreviewCompressionWorker(
                request_id=request_id,
                input_path=self._document_path,
                page_index=self._current_page_index,
                options=self.current_compress_options(),
                password=self._document_password,
                preview_dpi=_PREVIEW_DPI,
                show_mask_overlay=self.show_mrc_mask_checkbox.isChecked(),
            )
            comp_worker.signals.finished.connect(self._on_compress_preview_ready)
            comp_worker.signals.failed.connect(self._on_preview_failed)
            self._active_preview_workers[request_id] = comp_worker
            if not self.is_busy:
                self.statusBar().showMessage("Updating compressed preview...")
            self._thread_pool.start(comp_worker)
            return

        raw_skip = self.skip_page_range_input.text().strip()
        is_skipped = False
        if raw_skip and self.page_count > 0:
            try:
                is_skipped = self._current_page_index in parse_page_range(
                    raw_skip, self.page_count
                )
            except ValueError:
                is_skipped = False

        if is_skipped or (
            self.preserve_first_page_checkbox.isChecked()
            and self._current_page_index == 0
            and self.page_count > 1
        ):
            preserved_rgb = self._current_original_rgb.copy()
            self._last_enhanced_rgb = preserved_rgb
            self._last_estimated_bytes = self._current_page_original_bytes
            self._last_estimated_approx = False
            self.preview.set_enhanced_image(preserved_rgb, reset_view=False)
            self._update_dpi_display()
            if self._doc is not None and not self.is_exporting:
                reason = "skipped" if is_skipped else "preserved (book cover)"
                self.statusBar().showMessage(
                    f"Page {self._current_page_index + 1} of {len(self._doc)} {reason}."
                )
            self.preview_updated.emit()
            return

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
        if not self.is_busy:
            self.statusBar().showMessage("Updating preview...")
        self._thread_pool.start(worker)

    def _on_compress_preview_ready(
        self,
        request_id: int,
        preview_obj: object,
        compressed_bytes: int,
        detail_label: str,
        _has_mask: bool,
    ) -> None:
        """Display the real compressed preview if it matches the latest request."""
        self._active_preview_workers.pop(request_id, None)
        if request_id != self._preview_request_id:
            return
        if not isinstance(preview_obj, np.ndarray):
            return
        preview_rgb: RGBImage = preview_obj
        self._last_enhanced_rgb = preview_rgb
        self._last_compressed_bytes = compressed_bytes
        self._last_compress_detail = detail_label
        self.preview.set_enhanced_image(preview_rgb, reset_view=False)
        self._update_dpi_display()
        if self._doc is not None and not self.is_busy:
            self.statusBar().showMessage(
                f"Page {self._current_page_index + 1} of {len(self._doc)} "
                f"compressed preview ready ({detail_label})."
            )
        self.preview_updated.emit()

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
        busy = self.is_busy

        self.page_spinbox.blockSignals(True)
        try:
            self.page_spinbox.setMinimum(1)
            self.page_spinbox.setMaximum(max(1, total))
            self.page_spinbox.setValue(self._current_page_index + 1 if has_doc else 1)
        finally:
            self.page_spinbox.blockSignals(False)

        self.open_button.setEnabled(not busy)
        self.page_spinbox.setEnabled(has_doc and not busy)
        self.page_count_label.setText(f"/ {total}")
        self.prev_10_button.setEnabled(
            has_doc and not busy and self._current_page_index > 0
        )
        self.prev_button.setEnabled(
            has_doc and not busy and self._current_page_index > 0
        )
        self.next_button.setEnabled(
            has_doc and not busy and self._current_page_index < total - 1
        )
        self.next_10_button.setEnabled(
            has_doc and not busy and self._current_page_index < total - 1
        )
        self.zoom_in_button.setEnabled(has_doc)
        self.zoom_out_button.setEnabled(has_doc)
        self.fit_page_button.setEnabled(has_doc)
        self.fit_width_button.setEnabled(has_doc)
        self.mode_tabs.tabBar().setEnabled(not busy)

        self.export_button.setEnabled(has_doc and not busy)
        self.add_enhance_queue_button.setEnabled(has_doc and not busy)
        self.dpi_combo.setEnabled(not busy)
        self.compression_combo.setEnabled(not busy)
        self.auto_grayscale_checkbox.setEnabled(not busy)
        self.preserve_first_page_checkbox.setEnabled(not busy)
        self.page_range_input.setEnabled(has_doc and not busy)
        self.skip_page_range_input.setEnabled(has_doc and not busy)

        self.compress_button.setEnabled(has_doc and not busy)
        self.add_compress_queue_button.setEnabled(has_doc and not busy)
        self.compress_strategy_combo.setEnabled(not busy)
        for btn in self.compress_preset_buttons.values():
            btn.setEnabled(not busy)
        self.compress_enhance_group.setEnabled(not busy)
        self.compress_mask_dpi_combo.setEnabled(not busy)
        self.compress_layer_dpi_combo.setEnabled(not busy)
        self.show_mrc_mask_checkbox.setEnabled(not busy)
        self.force_mrc_checkbox.setEnabled(not busy)
        self.compress_target_dpi_combo.setEnabled(not busy)
        self.compress_codec_combo.setEnabled(not busy)
        self.compress_grayscale_checkbox.setEnabled(not busy)
        self.compress_universal_jpeg_checkbox.setEnabled(not busy)
        self.compress_preserve_first_page_checkbox.setEnabled(not busy)
        self.compress_page_range_input.setEnabled(has_doc and not busy)
        self.compress_skip_page_range_input.setEnabled(has_doc and not busy)

        self._sync_queue_add_buttons()
        self._update_queue_controls()

    def _on_save_shortcut(self) -> None:
        if self.mode_tabs.currentIndex() == 2:
            return
        if self.active_mode == "compress":
            self.trigger_compress()
        else:
            self.trigger_export()

    def _on_mode_tab_changed(self, index: int) -> None:
        if self._updating_controls:
            return
        if index in (0, 1):
            self._last_edit_mode = "compress" if index == 1 else "enhance"
            self._update_dpi_display()
            if self._doc is not None:
                self._schedule_preview_update(immediate=True)

    def _on_compress_strategy_changed(self, _index: int) -> None:
        self._sync_compress_strategy_visibility()
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _on_compress_control_changed(self, *_args: object) -> None:
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _on_compress_enhance_toggled(self, checked: bool) -> None:
        self._compress_enhance_body.setVisible(checked)
        if not self._updating_controls and self._doc is not None:
            self._schedule_preview_update(immediate=True)

    def _on_compress_enhance_slider_changed(self, _value: int) -> None:
        if not self._updating_controls:
            self._set_active_compress_enhance_preset(None)
            if self._doc is not None and self.active_mode == "compress":
                self._schedule_preview_update(immediate=False)

    def _on_compress_flatten_toggled(self, checked: bool) -> None:
        self.compress_shadow_strength_slider.setEnabled(checked)
        if not self._updating_controls:
            self._set_active_compress_enhance_preset(None)
            if self._doc is not None and self.active_mode == "compress":
                self._schedule_preview_update(immediate=True)

    def _on_open_shortcut(self) -> None:
        if not self.is_busy:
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

    def _on_prev_10_pages(self) -> None:
        current_page = self._current_page_index + 1
        self.go_to_page(max(1, current_page - 10))

    def _on_prev_page(self) -> None:
        self.go_to_page(self._current_page_index)

    def _on_next_page(self) -> None:
        self.go_to_page(self._current_page_index + 2)

    def _on_next_10_pages(self) -> None:
        current_page = self._current_page_index + 1
        self.go_to_page(min(self.page_count, current_page + 10))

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
            and not self.is_busy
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
        if self.is_busy:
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
        if self.is_busy:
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
        """Persist settings, stop workers, cancel active jobs, and release handles."""
        self.save_settings()
        self._debounce_timer.stop()
        self._preview_request_id += 1
        if self._active_export_worker is not None:
            self._active_export_worker.cancel()
        if self._active_compress_worker is not None:
            self._active_compress_worker.cancel()
        if self._active_queue_worker is not None:
            self._active_queue_worker.cancel()
        self._thread_pool.waitForDone(5000)
        self._active_preview_workers.clear()
        self._active_export_worker = None
        self._active_compress_worker = None
        self._active_queue_worker = None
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
