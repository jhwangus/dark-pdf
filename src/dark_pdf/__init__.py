"""Dark PDF: lighten PDF page backgrounds and darken text."""

from dark_pdf.enhancer import (
    PRESET_LABELS,
    PRESETS,
    EnhancementConfig,
    PresetName,
    enhance_page_image,
    get_preset,
)
from dark_pdf.pipeline import (
    DEFAULT_VECTOR_DPI,
    CancelCheck,
    ExportCancelledError,
    ExportOptions,
    PdfAuthenticationError,
    ProgressCallback,
    detect_page_original_dpi,
    enhance_pdf,
    open_pdf,
    parse_page_range,
    render_page_rgb,
    resolve_page_export_dpi,
)

__all__ = [
    "DEFAULT_VECTOR_DPI",
    "PRESETS",
    "PRESET_LABELS",
    "CancelCheck",
    "EnhancementConfig",
    "ExportCancelledError",
    "ExportOptions",
    "PdfAuthenticationError",
    "PresetName",
    "ProgressCallback",
    "detect_page_original_dpi",
    "enhance_page_image",
    "enhance_pdf",
    "get_preset",
    "open_pdf",
    "parse_page_range",
    "render_page_rgb",
    "resolve_page_export_dpi",
]
