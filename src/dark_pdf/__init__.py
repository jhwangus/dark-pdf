"""Dark PDF: lighten PDF page backgrounds and darken text."""

from dark_pdf.compression import (
    COMPRESSION_LABELS,
    CompressionMode,
    apply_quantization_preview,
    encode_page_image,
    is_monochrome_image,
)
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
    detect_page_original_image_bytes,
    enhance_pdf,
    open_pdf,
    parse_page_range,
    render_page_rgb,
    resolve_page_export_dpi,
)

__all__ = [
    "COMPRESSION_LABELS",
    "DEFAULT_VECTOR_DPI",
    "PRESETS",
    "PRESET_LABELS",
    "CancelCheck",
    "CompressionMode",
    "EnhancementConfig",
    "ExportCancelledError",
    "ExportOptions",
    "PdfAuthenticationError",
    "PresetName",
    "ProgressCallback",
    "apply_quantization_preview",
    "detect_page_original_dpi",
    "detect_page_original_image_bytes",
    "encode_page_image",
    "enhance_page_image",
    "enhance_pdf",
    "get_preset",
    "is_monochrome_image",
    "open_pdf",
    "parse_page_range",
    "render_page_rgb",
    "resolve_page_export_dpi",
]
