"""Parallel MRC and resolution-based PDF compression pipeline."""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import math
import multiprocessing
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image

from dark_pdf.compression import (
    encode_mrc_layer,
    encode_page_image,
    is_monochrome_image,
)
from dark_pdf.enhancer import (
    EnhancementConfig,
    RGBImage,
    enhance_gray_image,
    enhance_page_image,
)
from dark_pdf.mrc import (
    EncodedMask,
    EncodedMrcPage,
    EncodedRasterLayer,
    RasterFilter,
    encode_1bit_mask,
    encode_layer_smallest,
    encode_mrc_page_layers,
    render_mask_overlay,
    segment_page_mrc,
    write_mrc_page_to_pdf,
)
from dark_pdf.pipeline import (
    DEFAULT_VECTOR_DPI,
    CancelCheck,
    ProgressCallback,
    _check_cancelled,
    _copy_invisible_text_layer,
    _copy_page_links,
    _decode_xref_rgb,
    _dominant_image_infos,
    _page_mask_map,
    detect_page_original_dpi,
    detect_page_original_image_bytes,
    is_mrc_page,
    open_pdf,
    parse_page_range,
    render_page_rgb,
    resolve_selected_pages,
)

CompressionStrategy = Literal["mrc", "resolution"]
CompressionPreset = Literal["smallest", "balanced", "sharp-text", "original"]
ResolutionCodec = Literal["auto", "jpeg", "gray4", "bw1"]
PageKind = Literal["mrc", "vector", "flat_raster"]

COMPRESS_STRATEGY_LABELS: dict[CompressionStrategy, str] = {
    "mrc": "MRC (Sharp Text, Smallest Size)",
    "resolution": "Resolution / Downsample",
}

COMPRESS_PRESET_LABELS: dict[CompressionPreset, str] = {
    "smallest": "Smallest",
    "balanced": "Balanced",
    "sharp-text": "Sharpest",
    "original": "Original",
}

RESOLUTION_CODEC_LABELS: dict[ResolutionCodec, str] = {
    "auto": "Auto (JP2 / JPEG)",
    "jpeg": "JPEG Only",
    "gray4": "Crisp 4-Level Gray",
    "bw1": "1-Bit B&W (CCITT G4)",
}


@dataclass(frozen=True, slots=True)
class MrcPresetSpec:
    """Default parameters for an MRC compression preset."""

    mask_dpi_cap: int | None
    layer_dpi: int | None
    jpeg_quality: int
    jpx_db: int


@dataclass(frozen=True, slots=True)
class ResolutionPresetSpec:
    """Default parameters for a resolution-based compression preset."""

    target_dpi: int | None
    jpeg_quality: int
    jpx_db: int


MRC_PRESETS: dict[CompressionPreset, MrcPresetSpec] = {
    "smallest": MrcPresetSpec(
        mask_dpi_cap=None, layer_dpi=72, jpeg_quality=45, jpx_db=27
    ),
    "balanced": MrcPresetSpec(
        mask_dpi_cap=None, layer_dpi=96, jpeg_quality=58, jpx_db=30
    ),
    "sharp-text": MrcPresetSpec(
        mask_dpi_cap=None, layer_dpi=150, jpeg_quality=72, jpx_db=34
    ),
    "original": MrcPresetSpec(
        mask_dpi_cap=None, layer_dpi=None, jpeg_quality=78, jpx_db=35
    ),
}

RESOLUTION_PRESETS: dict[CompressionPreset, ResolutionPresetSpec] = {
    "smallest": ResolutionPresetSpec(target_dpi=120, jpeg_quality=55, jpx_db=29),
    "balanced": ResolutionPresetSpec(target_dpi=150, jpeg_quality=68, jpx_db=32),
    "sharp-text": ResolutionPresetSpec(target_dpi=200, jpeg_quality=80, jpx_db=36),
    "original": ResolutionPresetSpec(target_dpi=None, jpeg_quality=82, jpx_db=36),
}

_STORE_SHRINK_INTERVAL = 16
_MP_MIN_PAGES = 4
_MP_MAX_WORKERS = 8
_FULL_PAGE_SCAN_AREA_RATIO = 0.65
_MIN_EMBEDDED_IMAGE_DIM = 32
_MIN_LAYER_DIM = 16


@dataclass(frozen=True, slots=True)
class CompressionOptions:
    """Configuration for compressing a PDF via MRC or resolution downsampling.

    Attributes:
        strategy: Compression strategy (``"mrc"`` or ``"resolution"``).
        preset: Quality/size preset (``"smallest"``, ``"balanced"``,
            ``"sharp-text"``, or ``"original"``).
        mask_dpi: Optional explicit MRC 1-bit text mask DPI override, or ``None``
            to use the active preset cap (clamped to original DPI).
        keep_original_mask_dpi: When ``True`` in MRC mode (and ``mask_dpi`` is
            ``None``), preserve each page's native original DPI for the mask.
        layer_dpi: Optional explicit MRC background/foreground DPI override, or
            ``None`` to use the active preset layer DPI.
        keep_original_layer_dpi: When ``True`` in MRC mode (and ``layer_dpi`` is
            ``None``), preserve each page's native original DPI for layers.
        target_dpi: Optional explicit Resolution target DPI override, or ``None``
            to use the active preset target DPI.
        keep_original_dpi: When ``True`` in Resolution mode (and ``target_dpi`` is
            ``None``), keep each page's detected original DPI instead of the preset DPI.
        resolution_codec: Codec used in Resolution mode (``auto``, ``jpeg``,
            ``gray4``, or ``bw1``).
        grayscale: When ``True``, force monochrome grayscale output.
        universal_jpeg: When ``True``, disallow JPEG2000 (``/JPXDecode``) and use
            universal JPEG (``/DCTDecode``) for continuous-tone layers.
        page_range: Optional 1-based page range expression (e.g., ``"2-49"``).
            Excluded pages remain untouched in the output PDF.
        skip_page_range: Optional 1-based page range expression to exclude from
            compression (e.g., ``"1, 10-15, 200-"``). Skipped pages remain
            untouched in the output PDF.
        never_inflate: When ``True``, keep any original page untouched if its
            compressed representation would be larger (except when ``grayscale``
            explicitly converts a color page or ``enhancement`` is active).
        discard_if_larger: When ``True``, discard the generated output PDF
            without writing ``output_path`` if its byte size exceeds the
            allowed size threshold (input size, or ``input_bytes *
            max_output_ratio`` when ``max_output_ratio`` is set).
        max_output_ratio: Optional maximum allowed ratio of output bytes to
            input bytes when ``discard_if_larger`` is ``True`` (e.g., ``0.8``
            discards outputs larger than 80% of the original). ``None``
            discards when ``output_bytes >= input_bytes``.
        preserve_first_page: When ``True`` and the PDF has more than one page,
            copy page 1 (book cover) verbatim without compression or MRC.
        preserve_photo_pages: When ``True``, copy photo-dominated pages
            verbatim without downsampling, enhancement, or recompression.
        enhancement: Optional :class:`EnhancementConfig` to whiten backgrounds,
            flatten shadows, and darken text prior to MRC / resolution encoding.
            ``None`` performs pure compression without altering visual tone.
    """

    strategy: CompressionStrategy = "mrc"
    preset: CompressionPreset = "balanced"
    mask_dpi: int | None = None
    keep_original_mask_dpi: bool = False
    layer_dpi: int | None = None
    keep_original_layer_dpi: bool = False
    target_dpi: int | None = None
    keep_original_dpi: bool = False
    resolution_codec: ResolutionCodec = "auto"
    grayscale: bool = False
    universal_jpeg: bool = False
    page_range: str | None = None
    skip_page_range: str | None = None
    never_inflate: bool = True
    discard_if_larger: bool = False
    max_output_ratio: float | None = None
    preserve_first_page: bool = False
    preserve_photo_pages: bool = False
    enhancement: EnhancementConfig | None = None

    def __post_init__(self) -> None:
        """Validate compression option values."""
        if self.strategy not in COMPRESS_STRATEGY_LABELS:
            raise ValueError(f"Unknown compression strategy: {self.strategy!r}")
        if self.preset not in COMPRESS_PRESET_LABELS:
            raise ValueError(f"Unknown compression preset: {self.preset!r}")
        if self.resolution_codec not in RESOLUTION_CODEC_LABELS:
            raise ValueError(f"Unknown resolution codec: {self.resolution_codec!r}")
        for field_name, val in (
            ("mask_dpi", self.mask_dpi),
            ("layer_dpi", self.layer_dpi),
            ("target_dpi", self.target_dpi),
        ):
            if val is not None and val <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {val}")
        if self.max_output_ratio is not None and self.max_output_ratio <= 0.0:
            raise ValueError(
                f"max_output_ratio must be positive, got {self.max_output_ratio}"
            )


@dataclass(frozen=True, slots=True)
class CompressionStats:
    """Summary metrics and per-page breakdown returned by :func:`compress_pdf`."""

    input_path: Path
    output_path: Path
    input_bytes: int
    output_bytes: int
    total_pages: int
    mrc_pages: int = 0
    mrc_recompressed_pages: int = 0
    vector_pages: int = 0
    resolution_pages: int = 0
    photo_fallback_pages: int = 0
    kept_original_pages: int = 0
    skipped_pages: int = 0
    discarded: bool = False

    @property
    def saved_bytes(self) -> int:
        """Return net byte reduction (negative if output grew)."""
        return self.input_bytes - self.output_bytes

    @property
    def saved_percent(self) -> float:
        """Return percentage reduction relative to ``input_bytes``."""
        if self.input_bytes <= 0:
            return 0.0
        return (float(self.saved_bytes) / float(self.input_bytes)) * 100.0

    def format_summary(self) -> str:
        """Return a concise human-readable before/after summary string."""
        in_str = _format_bytes_human(self.input_bytes)
        out_str = _format_bytes_human(self.output_bytes)
        pct = self.saved_percent
        sign = "-" if pct >= 0 else "+"
        parts: list[str] = []
        total_mrc = self.mrc_pages + self.mrc_recompressed_pages
        if total_mrc:
            parts.append(f"{total_mrc} MRC")
        if self.resolution_pages:
            parts.append(f"{self.resolution_pages} resolution")
        if self.vector_pages:
            parts.append(f"{self.vector_pages} vector")
        if self.photo_fallback_pages:
            parts.append(f"{self.photo_fallback_pages} photo")
        if self.kept_original_pages:
            parts.append(f"{self.kept_original_pages} kept original")
        if self.skipped_pages:
            parts.append(f"{self.skipped_pages} untouched")
        breakdown = f" — {', '.join(parts)}" if parts else ""
        return f"{in_str} → {out_str} ({sign}{abs(pct):.1f}%){breakdown}"


@dataclass(frozen=True, slots=True)
class CompressionPreviewResult:
    """Output of single-page WYSIWYG compression preview."""

    preview_rgb: RGBImage
    compressed_bytes: int
    original_bytes: int | None
    detail_label: str
    has_mrc_mask: bool


def format_bytes_human(num_bytes: int) -> str:
    """Format a byte size cleanly in B, KB, or MB."""
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes} B"


_format_bytes_human = format_bytes_human


def _has_visible_vector_text(page: pymupdf.Page) -> bool:
    """Return ``True`` if ``page`` contains visible (non-invisible-OCR) text."""
    try:
        traces: list[dict[str, Any]] = page.get_texttrace()
    except Exception:  # noqa: BLE001
        return False
    for entry in traces:
        # In MuPDF texttrace, type 3 is invisible/OCR text (render_mode 3).
        if int(entry.get("type", 3)) != 3:
            chars = entry.get("chars")
            if chars:
                return True
    return False


def _has_full_page_raster_scan(page: pymupdf.Page) -> bool:
    """Return ``True`` if a single raster image covers >= 65% of ``page`` area."""
    page_area = float(page.rect.width) * float(page.rect.height)
    if page_area <= 0.0:
        return False
    for info in _dominant_image_infos(page):
        bbox = info.get("bbox")
        if bbox is None:
            continue
        bbox_w = abs(float(bbox[2]) - float(bbox[0]))
        bbox_h = abs(float(bbox[3]) - float(bbox[1]))
        if (bbox_w * bbox_h) / page_area >= _FULL_PAGE_SCAN_AREA_RATIO:
            return True
    return False


def classify_page(doc: pymupdf.Document, page: pymupdf.Page) -> PageKind:
    """Classify ``page`` as ``"mrc"``, ``"vector"``, or ``"flat_raster"``.

    - ``"mrc"``: Existing Mixed Raster Content page carrying an image ``/Mask``
      or ``/SMask``.
    - ``"vector"``: Born-digital page containing visible native vector text or
      lacking a full-page raster scan image.
    - ``"flat_raster"``: Single-layer scanned/rasterized page (optionally with
      invisible ``render_mode=3`` OCR text).

    Args:
        doc: Owning PyMuPDF document.
        page: Page to classify.

    Returns:
        Detected :data:`PageKind`.
    """
    if is_mrc_page(doc, page):
        return "mrc"
    if not _has_full_page_raster_scan(page):
        return "vector"
    if _has_visible_vector_text(page):
        return "vector"
    return "flat_raster"


def _resolve_mrc_dpis(
    orig_dpi: int | None,
    options: CompressionOptions,
) -> tuple[int, int]:
    """Return concrete ``(mask_dpi, layer_dpi)`` without upsampling."""
    spec = MRC_PRESETS[options.preset]
    source_dpi = orig_dpi if orig_dpi is not None else DEFAULT_VECTOR_DPI
    if options.mask_dpi is not None:
        mask_dpi = (
            min(source_dpi, options.mask_dpi)
            if orig_dpi is not None
            else options.mask_dpi
        )
    elif options.keep_original_mask_dpi or spec.mask_dpi_cap is None:
        mask_dpi = source_dpi
    else:
        mask_dpi = min(source_dpi, spec.mask_dpi_cap)

    if options.layer_dpi is not None:
        layer_dpi = min(mask_dpi, options.layer_dpi)
    elif options.keep_original_layer_dpi or spec.layer_dpi is None:
        layer_dpi = mask_dpi
    else:
        layer_dpi = min(mask_dpi, spec.layer_dpi)
    return max(72, mask_dpi), max(50, layer_dpi)


def _resolve_existing_mrc_layer_dpi(options: CompressionOptions) -> int | None:
    """Return target layer DPI cap for existing MRC pages, or ``None`` for original."""
    if options.layer_dpi is not None:
        return options.layer_dpi
    if options.keep_original_layer_dpi:
        return None
    return MRC_PRESETS[options.preset].layer_dpi


def _resolve_resolution_dpi(
    orig_dpi: int | None,
    options: CompressionOptions,
) -> int:
    """Return concrete target DPI for Resolution mode without upsampling."""
    spec = RESOLUTION_PRESETS[options.preset]
    source_dpi = orig_dpi if orig_dpi is not None else DEFAULT_VECTOR_DPI
    if options.target_dpi is not None:
        if orig_dpi is not None:
            return max(72, min(orig_dpi, options.target_dpi))
        return max(72, options.target_dpi)
    if options.keep_original_dpi or spec.target_dpi is None:
        return max(72, source_dpi)
    if orig_dpi is not None:
        return max(72, min(orig_dpi, spec.target_dpi))
    return max(72, spec.target_dpi)


def _resolve_vector_image_dpi(
    options: CompressionOptions,
) -> tuple[int | None, int, int]:
    """Return ``(max_img_dpi, jpeg_quality, jpx_db)`` for vector-page images."""
    if options.strategy == "mrc":
        spec = MRC_PRESETS[options.preset]
        if options.layer_dpi is not None:
            dpi: int | None = options.layer_dpi
        elif options.keep_original_layer_dpi or spec.layer_dpi is None:
            dpi = None
        else:
            dpi = max(spec.layer_dpi, 150)
        return dpi, min(85, spec.jpeg_quality + 12), min(38, spec.jpx_db + 4)
    res_spec = RESOLUTION_PRESETS[options.preset]
    if options.target_dpi is not None:
        res_dpi: int | None = options.target_dpi
    elif options.keep_original_dpi or res_spec.target_dpi is None:
        res_dpi = None
    else:
        res_dpi = res_spec.target_dpi
    return res_dpi, res_spec.jpeg_quality, res_spec.jpx_db


def _unrotate_rgb(rgb: RGBImage, rotation: int) -> RGBImage:
    """Unrotate a visually oriented RGB array back into mediabox orientation."""
    norm = rotation % 360
    if not norm:
        return rgb
    return np.ascontiguousarray(np.rot90(rgb, k=norm // 90))


def _effective_grayscale(options: CompressionOptions) -> bool:
    """Return ``True`` if grayscale is requested on options or enhancement."""
    return options.grayscale or (
        options.enhancement is not None and options.enhancement.grayscale
    )


def _effective_enhancement(options: CompressionOptions) -> EnhancementConfig | None:
    """Return an active ``EnhancementConfig`` synced with grayscale, or ``None``."""
    enh = options.enhancement
    if enh is None:
        return None
    shadows_active = enh.flatten_shadows and enh.shadow_strength > 0.0
    if enh.page_lightness == 0.0 and enh.text_darkness == 0.0 and not shadows_active:
        return None
    eff_gray = _effective_grayscale(options)
    return replace(enh, grayscale=eff_gray) if enh.grayscale != eff_gray else enh


def _encode_resolution_payload(
    rgb: RGBImage,
    options: CompressionOptions,
) -> tuple[EncodedRasterLayer | EncodedMask | bytes, str, int]:
    """Encode a flat page for Resolution mode.

    Returns:
        Tuple of ``(payload, payload_kind, byte_length)`` where ``payload_kind``
        is ``"raster_xobj"``, ``"bw1_xobj"``, or ``"image_stream"``.
    """
    spec = RESOLUTION_PRESETS[options.preset]
    codec = options.resolution_codec
    eff_gray = _effective_grayscale(options)
    is_mono = eff_gray or is_monochrome_image(rgb)

    if codec == "bw1" and is_mono:
        gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        # Adaptive Sauvola/Otsu blend keeps crisp letters even under mild shadows.
        otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = max(110.0, min(210.0, float(otsu_t)))
        fg_mask = gray < thresh
        encoded_mask = encode_1bit_mask(fg_mask)
        return encoded_mask, "bw1_xobj", len(encoded_mask.data)

    if codec == "gray4" and is_mono:
        png_bytes = encode_page_image(
            rgb,
            mode="gray4",
            grayscale=eff_gray,
            auto_grayscale=True,
        )
        return png_bytes, "image_stream", len(png_bytes)

    universal_jpeg = options.universal_jpeg or codec == "jpeg"
    layer = encode_layer_smallest(
        rgb,
        jpeg_quality=spec.jpeg_quality,
        jpx_db=spec.jpx_db,
        grayscale=eff_gray,
        universal_jpeg=universal_jpeg,
    )
    return layer, "raster_xobj", len(layer.data)


def _write_resolution_page_to_pdf(
    out_doc: pymupdf.Document,
    payload: EncodedRasterLayer | EncodedMask | bytes,
    payload_kind: str,
    *,
    mediabox_width: float,
    mediabox_height: float,
    rotation: int,
) -> pymupdf.Page:
    """Append a resolution-compressed page to ``out_doc``."""
    page = out_doc.new_page(width=mediabox_width, height=mediabox_height)

    if payload_kind == "image_stream" and isinstance(payload, bytes):
        page.insert_image(page.rect, stream=payload, keep_proportion=False)
    elif payload_kind == "bw1_xobj" and isinstance(payload, EncodedMask):
        xref = int(out_doc.get_new_xref())
        obj_def = (
            "<< /Type /XObject /Subtype /Image"
            f" /Width {payload.width} /Height {payload.height}"
            " /ColorSpace /DeviceGray /BitsPerComponent 1 /Decode [0 1] >>"
        )
        out_doc.update_object(xref, obj_def)
        out_doc.update_stream(xref, payload.data, compress=False)
        out_doc.xref_set_key(xref, "Filter", payload.pdf_filter)
        if payload.decode_parms:
            out_doc.xref_set_key(xref, "DecodeParms", payload.decode_parms)
        out_doc.xref_set_key(
            page.xref, "Resources", f"<< /XObject << /Im0 {xref} 0 R >> >>"
        )
        w_str = f"{mediabox_width:.4f}"
        h_str = f"{mediabox_height:.4f}"
        content_xref = int(out_doc.get_new_xref())
        out_doc.update_object(content_xref, "<< >>")
        out_doc.update_stream(
            content_xref, f"q {w_str} 0 0 {h_str} 0 0 cm /Im0 Do Q\n".encode("ascii")
        )
        out_doc.xref_set_key(page.xref, "Contents", f"{content_xref} 0 R")
    elif payload_kind == "raster_xobj" and isinstance(payload, EncodedRasterLayer):
        xref = int(out_doc.get_new_xref())
        cs = "/DeviceGray" if payload.is_grayscale else "/DeviceRGB"
        obj_def = (
            "<< /Type /XObject /Subtype /Image"
            f" /Width {payload.width} /Height {payload.height}"
            f" /ColorSpace {cs} /BitsPerComponent 8 >>"
        )
        out_doc.update_object(xref, obj_def)
        out_doc.update_stream(xref, payload.data, compress=False)
        out_doc.xref_set_key(xref, "Filter", payload.pdf_filter)
        out_doc.xref_set_key(
            page.xref, "Resources", f"<< /XObject << /Im0 {xref} 0 R >> >>"
        )
        w_str = f"{mediabox_width:.4f}"
        h_str = f"{mediabox_height:.4f}"
        content_xref = int(out_doc.get_new_xref())
        out_doc.update_object(content_xref, "<< >>")
        out_doc.update_stream(
            content_xref, f"q {w_str} 0 0 {h_str} 0 0 cm /Im0 Do Q\n".encode("ascii")
        )
        out_doc.xref_set_key(page.xref, "Contents", f"{content_xref} 0 R")

    norm_rot = rotation % 360
    if norm_rot:
        page.set_rotation(norm_rot)
    return page


# --- Picklable multi-process workers (Windows spawn safe) ---


def _detect_dominant_image_filter(doc: pymupdf.Document, page: pymupdf.Page) -> str:
    """Return the PDF ``/Filter`` string of ``page``'s largest dominant raster."""
    dominant = _dominant_image_infos(page)
    for info in dominant:
        xref = int(info.get("xref", 0))
        if xref > 0:
            return str(doc.xref_get_key(xref, "Filter")[1])
    return ""


def _coerce_raster_filter(pdf_filter: str) -> RasterFilter:
    """Narrow a PDF filter string to a supported :data:`RasterFilter`."""
    if pdf_filter == "/JPXDecode":
        return "/JPXDecode"
    if pdf_filter == "/FlateDecode":
        return "/FlateDecode"
    return "/DCTDecode"


def _encode_single_layer_budget(
    rgb: RGBImage,
    *,
    orig_bytes: int,
    orig_filter: str,
    grayscale: bool,
    universal_jpeg: bool,
) -> EncodedMrcPage:
    """Encode a page as a single continuous-tone layer matching ``orig_bytes``."""
    effective_filter = "" if universal_jpeg else orig_filter
    data, pdf_filter, is_gray = encode_mrc_layer(
        rgb,
        orig_filter=effective_filter,
        mode="match",
        grayscale=grayscale,
        auto_grayscale=True,
        target_bytes=orig_bytes,
    )
    height, width = rgb.shape[:2]
    layer = EncodedRasterLayer(
        data=data,
        pdf_filter=_coerce_raster_filter(pdf_filter),
        width=width,
        height=height,
        is_grayscale=is_gray,
    )
    return EncodedMrcPage(
        bg=layer,
        fg=None,
        mask=None,
        solid_ink_rgb=(0, 0, 0),
        is_photo_fallback=True,
        total_bytes=len(data),
    )


def _flat_mrc_worker(
    args: tuple[
        RGBImage,
        int,
        int,
        int,
        int,
        int,
        bool,
        bool,
        EnhancementConfig | None,
        int | None,
        str,
        bool,
        bool,
    ],
) -> tuple[EncodedMrcPage | None, bool]:
    """Optionally enhance, segment, and encode a flat scanned page in a worker.

    When ``preserve_photo_pages`` is ``True`` and ``segment_page_mrc`` detects a
    photo-dominated page, returns ``(None, source_had_color)`` so the caller
    copies the original page verbatim without recompression.

    When enhancement is active and MRC would exceed ``orig_bytes``, falls back
    to encoding the enhanced page in its original single-layer format within the
    original byte budget (picking whichever representation is smaller).

    Returns ``(encoded_mrc_page_or_none, source_had_color)``.
    """
    (
        rgb,
        rotation,
        mask_dpi,
        layer_dpi,
        jpeg_q,
        jpx_db,
        grayscale,
        universal_jpeg,
        enhancement,
        orig_bytes,
        orig_filter,
        never_inflate,
        preserve_photo_pages,
    ) = args
    source_had_color = not is_monochrome_image(rgb)
    unrot = _unrotate_rgb(rgb, rotation)
    if enhancement is not None:
        unrot = enhance_page_image(unrot, enhancement)
    seg = segment_page_mrc(
        unrot,
        mask_dpi=mask_dpi,
        layer_dpi=layer_dpi,
        grayscale=grayscale,
    )
    if preserve_photo_pages and seg.is_photo_fallback:
        return None, source_had_color
    encoded = encode_mrc_page_layers(
        seg,
        jpeg_quality=jpeg_q,
        jpx_db=jpx_db,
        grayscale=grayscale,
        universal_jpeg=universal_jpeg,
    )
    if (
        enhancement is not None
        and never_inflate
        and orig_bytes is not None
        and orig_bytes > 0
        and encoded.total_bytes >= orig_bytes
    ):
        fallback = _encode_single_layer_budget(
            unrot,
            orig_bytes=orig_bytes,
            orig_filter=orig_filter,
            grayscale=grayscale,
            universal_jpeg=universal_jpeg,
        )
        if fallback.total_bytes < encoded.total_bytes:
            return fallback, source_had_color
    return encoded, source_had_color


def _flat_resolution_worker(
    args: tuple[RGBImage, int, CompressionOptions],
) -> tuple[EncodedRasterLayer | EncodedMask | bytes, str, int, bool]:
    """Optionally enhance and encode a rendered page for Resolution mode."""
    rgb, rotation, options = args
    source_had_color = not is_monochrome_image(rgb)
    unrot = _unrotate_rgb(rgb, rotation)
    eff_enh = _effective_enhancement(options)
    if eff_enh is not None:
        unrot = enhance_page_image(unrot, eff_enh)
    payload, kind, byte_len = _encode_resolution_payload(unrot, options)
    return payload, kind, byte_len, source_had_color


def _recompress_layer_worker(
    args: tuple[
        bytes,
        str,
        int | None,
        int | None,
        int,
        int,
        bool,
        bool,
        EnhancementConfig | None,
        bool,
    ],
) -> tuple[bytes, str, bool, int, int, bool] | None:
    """Decode, optionally enhance/downsample, and re-encode a JPX/JPEG PDF stream.

    Returns ``(data, pdf_filter, is_gray, width, height, source_had_color)`` or
    ``None`` when Pillow cannot decode the raw stream directly.
    """
    (
        raw_bytes,
        orig_filter,
        target_w,
        target_h,
        jpeg_q,
        jpx_db,
        grayscale,
        universal_jpeg,
        layer_enh,
        never_inflate,
    ) = args
    orig_len = len(raw_bytes)
    if "/JPXDecode" not in orig_filter and "/DCTDecode" not in orig_filter:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode == "CMYK":
                return None
            shadows_active = (
                layer_enh is not None
                and layer_enh.flatten_shadows
                and layer_enh.shadow_strength > 0.0
            )
            if grayscale and layer_enh is not None and not shadows_active:
                source_had_color = img.mode not in ("L", "1")
                gray = np.asarray(img.convert("L"), dtype=np.uint8)
                if (
                    target_w is not None
                    and target_h is not None
                    and (target_w < gray.shape[1] or target_h < gray.shape[0])
                ):
                    gray = np.asarray(
                        cv2.resize(
                            gray, (target_w, target_h), interpolation=cv2.INTER_AREA
                        ),
                        dtype=np.uint8,
                    )
                enhanced_gray = enhance_gray_image(gray, layer_enh)
                rgb: RGBImage = np.repeat(enhanced_gray[:, :, np.newaxis], 3, axis=2)
                encoded = encode_layer_smallest(
                    rgb,
                    jpeg_quality=jpeg_q,
                    jpx_db=jpx_db,
                    grayscale=True,
                    universal_jpeg=universal_jpeg,
                )
                best_data = encoded.data
                best_filter: str = encoded.pdf_filter
                if never_inflate and orig_len > 0 and len(best_data) > orig_len:
                    matched_data, matched_flt, _ = encode_mrc_layer(
                        rgb,
                        orig_filter="" if universal_jpeg else orig_filter,
                        mode="match",
                        grayscale=True,
                        auto_grayscale=True,
                        target_bytes=orig_len,
                    )
                    if len(matched_data) < len(best_data):
                        best_data = matched_data
                        best_filter = matched_flt
                return (
                    best_data,
                    best_filter,
                    True,
                    encoded.width,
                    encoded.height,
                    source_had_color,
                )
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None

    source_had_color = not is_monochrome_image(rgb)
    height, width = rgb.shape[:2]
    if (
        target_w is not None
        and target_h is not None
        and (target_w < width or target_h < height)
    ):
        rgb = np.asarray(
            cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    if layer_enh is not None:
        rgb = enhance_page_image(rgb, layer_enh)
    encoded = encode_layer_smallest(
        rgb,
        jpeg_quality=jpeg_q,
        jpx_db=jpx_db,
        grayscale=grayscale,
        universal_jpeg=universal_jpeg,
    )
    best_data = encoded.data
    best_filter = encoded.pdf_filter
    best_gray = encoded.is_grayscale
    if (
        layer_enh is not None
        and never_inflate
        and orig_len > 0
        and len(best_data) > orig_len
    ):
        matched_data, matched_flt, matched_gray = encode_mrc_layer(
            rgb,
            orig_filter="" if universal_jpeg else orig_filter,
            mode="match",
            grayscale=grayscale,
            auto_grayscale=True,
            target_bytes=orig_len,
        )
        if len(matched_data) < len(best_data):
            best_data = matched_data
            best_filter = matched_flt
            best_gray = matched_gray
    return (
        best_data,
        best_filter,
        best_gray,
        encoded.width,
        encoded.height,
        source_had_color,
    )


def _apply_layer_stream_update(
    doc: pymupdf.Document,
    xref: int,
    data: bytes,
    pdf_filter: str,
    *,
    is_gray: bool,
    width: int,
    height: int,
) -> None:
    """Update an existing PDF image xref stream and its stream-dependent keys."""
    doc.update_stream(xref, data, compress=False)
    doc.xref_set_key(xref, "Filter", pdf_filter)
    doc.xref_set_key(xref, "ColorSpace", "/DeviceGray" if is_gray else "/DeviceRGB")
    doc.xref_set_key(xref, "BitsPerComponent", "8")
    doc.xref_set_key(xref, "Width", str(width))
    doc.xref_set_key(xref, "Height", str(height))
    doc.xref_set_key(xref, "DecodeParms", "null")
    doc.xref_set_key(xref, "Decode", "null")


def _compute_image_target_dims(
    info: dict[str, Any],
    max_dpi: int,
) -> tuple[int, int] | None:
    """Return downsampled ``(w, h)`` if image effective DPI exceeds ``max_dpi``."""
    px_w = int(info.get("width", 0))
    px_h = int(info.get("height", 0))
    bbox = info.get("bbox")
    if px_w < _MIN_EMBEDDED_IMAGE_DIM or px_h < _MIN_EMBEDDED_IMAGE_DIM or bbox is None:
        return None
    bbox_w = abs(float(bbox[2]) - float(bbox[0]))
    bbox_h = abs(float(bbox[3]) - float(bbox[1]))
    area = bbox_w * bbox_h
    if area <= 0.0:
        return None
    eff_dpi = 72.0 * math.sqrt((px_w * px_h) / area)
    if eff_dpi <= float(max_dpi) * 1.05:
        return None
    scale = float(max_dpi) / eff_dpi
    new_w = max(_MIN_LAYER_DIM, int(round(px_w * scale)))
    new_h = max(_MIN_LAYER_DIM, int(round(px_h * scale)))
    if new_w >= px_w and new_h >= px_h:
        return None
    return min(px_w, new_w), min(px_h, new_h)


def _recompress_xref_in_process(
    doc: pymupdf.Document,
    xref: int,
    *,
    target_dims: tuple[int, int] | None,
    jpeg_q: int,
    jpx_db: int,
    options: CompressionOptions,
    layer_enh: EnhancementConfig | None = None,
) -> bool:
    """Re-encode a single PDF image xref in-place; return ``True`` if updated."""
    orig_raw = doc.xref_stream_raw(xref)
    orig_len = len(orig_raw) if orig_raw else 0
    orig_filter = doc.xref_get_key(xref, "Filter")[1]
    eff_gray = _effective_grayscale(options)

    tw = target_dims[0] if target_dims is not None else None
    th = target_dims[1] if target_dims is not None else None

    if orig_raw:
        fast = _recompress_layer_worker(
            (
                orig_raw,
                orig_filter,
                tw,
                th,
                jpeg_q,
                jpx_db,
                eff_gray,
                options.universal_jpeg,
                layer_enh,
                options.never_inflate,
            )
        )
        if fast is not None:
            data, pdf_filter, is_gray, width, height, had_color = fast
            force_update = (layer_enh is not None) or (eff_gray and had_color)
            if (
                not options.never_inflate
                or force_update
                or orig_len == 0
                or len(data) < orig_len
            ):
                _apply_layer_stream_update(
                    doc,
                    xref,
                    data,
                    pdf_filter,
                    is_gray=is_gray,
                    width=width,
                    height=height,
                )
                return True
            return False

    try:
        rgb = _decode_xref_rgb(doc, xref)
    except Exception:  # noqa: BLE001
        return False

    had_color = not is_monochrome_image(rgb)
    if tw is not None and th is not None and (tw < rgb.shape[1] or th < rgb.shape[0]):
        rgb = np.asarray(
            cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )
    if layer_enh is not None:
        rgb = enhance_page_image(rgb, layer_enh)
    encoded = encode_layer_smallest(
        rgb,
        jpeg_quality=jpeg_q,
        jpx_db=jpx_db,
        grayscale=eff_gray,
        universal_jpeg=options.universal_jpeg,
    )
    best_data = encoded.data
    best_filter: str = encoded.pdf_filter
    best_gray = encoded.is_grayscale
    if (
        layer_enh is not None
        and options.never_inflate
        and orig_len > 0
        and len(best_data) > orig_len
    ):
        matched_data, matched_flt, matched_gray = encode_mrc_layer(
            rgb,
            orig_filter="" if options.universal_jpeg else orig_filter,
            mode="match",
            grayscale=eff_gray,
            auto_grayscale=True,
            target_bytes=orig_len,
        )
        if len(matched_data) < len(best_data):
            best_data = matched_data
            best_filter = matched_flt
            best_gray = matched_gray

    force_update = (layer_enh is not None) or (eff_gray and had_color)
    if (
        not options.never_inflate
        or force_update
        or orig_len == 0
        or len(best_data) < orig_len
    ):
        _apply_layer_stream_update(
            doc,
            xref,
            best_data,
            best_filter,
            is_gray=best_gray,
            width=encoded.width,
            height=encoded.height,
        )
        return True
    return False


def _collect_recompress_layer_jobs(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    *,
    max_dpi: int | None,
    processed_xrefs: set[int],
) -> list[tuple[int, int, bytes, str, int, tuple[int, int] | None]]:
    """Collect unique non-mask image xrefs on ``page`` eligible for recompression."""
    entries = page.get_images(full=True)
    mask_xrefs = {int(entry[1]) for entry in entries if int(entry[1]) > 0}
    mask_map = _page_mask_map(page)
    mask_xrefs.update(m for m in mask_map.values() if m > 0)

    # Map xref -> largest bbox area entry for DPI calculation without decoding images.
    info_by_xref: dict[int, dict[str, Any]] = {}
    if max_dpi is not None:
        for info in page.get_image_info(xrefs=True):
            ix = int(info.get("xref", 0))
            if ix > 0 and ix not in info_by_xref:
                info_by_xref[ix] = info

    jobs: list[tuple[int, int, bytes, str, int, tuple[int, int] | None]] = []
    for entry in entries:
        xref = int(entry[0])
        smask = int(entry[1])
        width = int(entry[2])
        height = int(entry[3])
        bpc = int(entry[4])
        if (
            xref <= 0
            or bpc == 1
            or width < _MIN_EMBEDDED_IMAGE_DIM
            or height < _MIN_EMBEDDED_IMAGE_DIM
            or xref in mask_xrefs
            or xref in processed_xrefs
        ):
            continue
        # Detect explicit /Mask xrefs in addition to /SMask so foreground layers
        # skip shadow flattening just like ADR-0001.
        has_mask = smask > 0 or doc.xref_get_key(xref, "Mask")[0] == "xref"
        processed_xrefs.add(xref)
        orig_raw = doc.xref_stream_raw(xref) or b""
        orig_filter = doc.xref_get_key(xref, "Filter")[1]
        info_entry = info_by_xref.get(xref)
        target_dims = (
            _compute_image_target_dims(info_entry, max_dpi)
            if (max_dpi is not None and info_entry is not None)
            else None
        )
        jobs.append(
            (
                xref,
                1 if has_mask else 0,
                orig_raw,
                orig_filter,
                len(orig_raw),
                target_dims,
            )
        )
    return jobs


def _optimize_vector_page_in_place(
    out_doc: pymupdf.Document,
    page: pymupdf.Page,
    options: CompressionOptions,
    processed_xrefs: set[int],
) -> None:
    """Keep native vectors untouched and compress oversized embedded images."""
    max_dpi, jpeg_q, jpx_db = _resolve_vector_image_dpi(options)
    jobs = _collect_recompress_layer_jobs(
        out_doc,
        page,
        max_dpi=max_dpi,
        processed_xrefs=processed_xrefs,
    )
    for xref, _has_mask, _raw, _flt, _orig_len, target_dims in jobs:
        _recompress_xref_in_process(
            out_doc,
            xref,
            target_dims=target_dims,
            jpeg_q=jpeg_q,
            jpx_db=jpx_db,
            options=options,
            layer_enh=None,
        )


def _should_keep_compressed(
    compressed_bytes: int,
    original_bytes: int | None,
    *,
    options: CompressionOptions,
    source_had_color: bool,
) -> bool:
    """Apply the never-inflate guard with enhancement and grayscale exceptions."""
    if not options.never_inflate:
        return True
    if _effective_enhancement(options) is not None:
        return True
    if _effective_grayscale(options) and source_had_color:
        return True
    if original_bytes is None or original_bytes <= 0:
        return True
    return compressed_bytes < original_bytes


def compress_pdf(
    input_path: Path | str,
    output_path: Path | str,
    options: CompressionOptions | None = None,
    *,
    password: str | None = None,
    progress_callback: ProgressCallback | None = None,
    is_cancelled: CancelCheck | None = None,
) -> CompressionStats:
    """Compress a PDF using MRC or resolution downsampling while preserving fidelity.

    The source PDF is never modified. Preserves embedded/OCR selectable text,
    bookmarks/TOC, hyperlinks, document metadata, and page sizes/rotations.

    Args:
        input_path: Path to the source PDF file.
        output_path: Destination path for the compressed PDF file.
        options: Optional compression configuration; defaults to balanced MRC.
        password: Optional password used to unlock encrypted input PDFs.
        progress_callback: Optional callback invoked per page with
            ``(completed_pages, total_pages)``.
        is_cancelled: Optional predicate polled between pages to abort cleanly.

    Returns:
        :class:`CompressionStats` with before/after sizes and page breakdown.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If ``output_path`` matches ``input_path`` or ``page_range``
            is invalid.
        PdfAuthenticationError: If input is encrypted and authentication fails.
        ExportCancelledError: If ``is_cancelled`` returns ``True``.
    """
    src = Path(input_path)
    dst = Path(output_path)
    opts = options if options is not None else CompressionOptions()

    if not src.is_file():
        raise FileNotFoundError(f"Input PDF not found: {src}")
    if src.resolve() == dst.resolve():
        raise ValueError(
            "Output path must be different from input path to protect the original PDF."
        )

    input_bytes = src.stat().st_size
    src_doc = open_pdf(src, password=password)
    tmp_path: Path | None = None

    mrc_pages = 0
    mrc_recompressed_pages = 0
    vector_pages = 0
    resolution_pages = 0
    photo_fallback_pages = 0
    kept_original_pages = 0
    skipped_pages = 0

    try:
        total_pages = len(src_doc)
        pages_to_compress = resolve_selected_pages(
            opts.page_range,
            opts.skip_page_range,
            total_pages,
            preserve_first_page=opts.preserve_first_page,
        )
        _check_cancelled(is_cancelled)

        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.stem}_",
            suffix=".tmp.pdf",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        shared_font = pymupdf.Font("helv")
        processed_xrefs: set[int] = set()

        worker_count = min(_MP_MAX_WORKERS, max(1, os.cpu_count() or 1))
        use_mp_pool = len(pages_to_compress) >= _MP_MIN_PAGES and worker_count > 1
        chunk_limit = worker_count * 2

        executor: concurrent.futures.ProcessPoolExecutor | None = (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if use_mp_pool
            else None
        )

        mrc_spec = MRC_PRESETS[opts.preset]
        eff_enh = _effective_enhancement(opts)
        eff_gray = _effective_grayscale(opts)

        # Pending parallel tasks (each entry tagged by task kind so ordering is exact).
        pending: list[tuple[int, str, Any]] = []
        rebuilt_page_indices: list[int] = []

        def _flush_pending(out_doc: pymupdf.Document) -> None:
            nonlocal mrc_pages, mrc_recompressed_pages, resolution_pages
            nonlocal photo_fallback_pages, kept_original_pages
            if not pending:
                return
            for page_idx, item_kind, payload in pending:
                _check_cancelled(is_cancelled)
                src_page = src_doc[page_idx]
                if item_kind == "flat_mrc":
                    fut, orig_bytes = payload
                    encoded, had_color = fut.result()
                    if encoded is not None and _should_keep_compressed(
                        encoded.total_bytes,
                        orig_bytes,
                        options=opts,
                        source_had_color=had_color,
                    ):
                        new_page = write_mrc_page_to_pdf(
                            out_doc,
                            encoded,
                            mediabox_width=float(src_page.mediabox.width),
                            mediabox_height=float(src_page.mediabox.height),
                            rotation=int(src_page.rotation),
                        )
                        _copy_invisible_text_layer(src_page, new_page, font=shared_font)
                        rebuilt_page_indices.append(page_idx)
                        if encoded.is_photo_fallback:
                            photo_fallback_pages += 1
                        else:
                            mrc_pages += 1
                    else:
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        kept_original_pages += 1
                elif item_kind == "flat_res":
                    fut, orig_bytes = payload
                    res_payload, res_kind, byte_len, had_color = fut.result()
                    if _should_keep_compressed(
                        byte_len,
                        orig_bytes,
                        options=opts,
                        source_had_color=had_color,
                    ):
                        new_page = _write_resolution_page_to_pdf(
                            out_doc,
                            res_payload,
                            res_kind,
                            mediabox_width=float(src_page.mediabox.width),
                            mediabox_height=float(src_page.mediabox.height),
                            rotation=int(src_page.rotation),
                        )
                        _copy_invisible_text_layer(src_page, new_page, font=shared_font)
                        rebuilt_page_indices.append(page_idx)
                        resolution_pages += 1
                    else:
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        kept_original_pages += 1
                elif item_kind == "existing_mrc":
                    layer_futs = payload
                    any_updated = False
                    for xref, orig_len, target_dims, layer_enh, fut in layer_futs:
                        result = fut.result()
                        if result is not None:
                            data, flt, is_gray, w, h, had_color = result
                            force_update = (layer_enh is not None) or (
                                eff_gray and had_color
                            )
                            if (
                                not opts.never_inflate
                                or force_update
                                or orig_len == 0
                                or len(data) < orig_len
                            ):
                                _apply_layer_stream_update(
                                    out_doc,
                                    xref,
                                    data,
                                    flt,
                                    is_gray=is_gray,
                                    width=w,
                                    height=h,
                                )
                                any_updated = True
                        else:
                            if _recompress_xref_in_process(
                                out_doc,
                                xref,
                                target_dims=target_dims,
                                jpeg_q=mrc_spec.jpeg_quality,
                                jpx_db=mrc_spec.jpx_db,
                                options=opts,
                                layer_enh=layer_enh,
                            ):
                                any_updated = True
                    if any_updated:
                        mrc_recompressed_pages += 1
                    else:
                        kept_original_pages += 1

                if progress_callback is not None:
                    progress_callback(page_idx + 1, total_pages)
            pending.clear()
            pymupdf.TOOLS.store_shrink(100)

        try:
            with pymupdf.open() as out_doc:
                for page_idx in range(total_pages):
                    _check_cancelled(is_cancelled)
                    src_page = src_doc[page_idx]

                    if page_idx not in pages_to_compress:
                        _flush_pending(out_doc)
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        skipped_pages += 1
                        if progress_callback is not None:
                            progress_callback(page_idx + 1, total_pages)
                        continue

                    page_kind = classify_page(src_doc, src_page)

                    if page_kind == "vector":
                        _flush_pending(out_doc)
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        _optimize_vector_page_in_place(
                            out_doc, out_doc[-1], opts, processed_xrefs
                        )
                        vector_pages += 1
                        if (page_idx + 1) % _STORE_SHRINK_INTERVAL == 0:
                            pymupdf.TOOLS.store_shrink(100)
                        if progress_callback is not None:
                            progress_callback(page_idx + 1, total_pages)
                        continue

                    if page_kind == "mrc" and opts.strategy == "mrc":
                        layer_dpi = _resolve_existing_mrc_layer_dpi(opts)
                        if executor is not None:
                            # Flush deferred flat pages before inserting so page order
                            # in out_doc stays strictly sequential.
                            if any(kind != "existing_mrc" for _, kind, _ in pending):
                                _flush_pending(out_doc)
                            out_doc.insert_pdf(
                                src_doc, from_page=page_idx, to_page=page_idx
                            )
                            jobs = _collect_recompress_layer_jobs(
                                out_doc,
                                out_doc[-1],
                                max_dpi=layer_dpi,
                                processed_xrefs=processed_xrefs,
                            )
                            layer_futs = []
                            for xref, has_mask, raw, flt, orig_len, tdims in jobs:
                                tw = tdims[0] if tdims is not None else None
                                th = tdims[1] if tdims is not None else None
                                layer_enh = (
                                    replace(eff_enh, flatten_shadows=False)
                                    if (eff_enh is not None and has_mask > 0)
                                    else eff_enh
                                )
                                layer_fut = executor.submit(
                                    _recompress_layer_worker,
                                    (
                                        raw,
                                        flt,
                                        tw,
                                        th,
                                        mrc_spec.jpeg_quality,
                                        mrc_spec.jpx_db,
                                        eff_gray,
                                        opts.universal_jpeg,
                                        layer_enh,
                                        opts.never_inflate,
                                    ),
                                )
                                layer_futs.append(
                                    (xref, orig_len, tdims, layer_enh, layer_fut)
                                )
                            pending.append((page_idx, "existing_mrc", layer_futs))
                            if len(pending) >= chunk_limit:
                                _flush_pending(out_doc)
                        else:
                            out_doc.insert_pdf(
                                src_doc, from_page=page_idx, to_page=page_idx
                            )
                            jobs = _collect_recompress_layer_jobs(
                                out_doc,
                                out_doc[-1],
                                max_dpi=layer_dpi,
                                processed_xrefs=processed_xrefs,
                            )
                            updated = False
                            for xref, has_mask, _raw, _flt, _olen, tdims in jobs:
                                layer_enh = (
                                    replace(eff_enh, flatten_shadows=False)
                                    if (eff_enh is not None and has_mask > 0)
                                    else eff_enh
                                )
                                if _recompress_xref_in_process(
                                    out_doc,
                                    xref,
                                    target_dims=tdims,
                                    jpeg_q=mrc_spec.jpeg_quality,
                                    jpx_db=mrc_spec.jpx_db,
                                    options=opts,
                                    layer_enh=layer_enh,
                                ):
                                    updated = True
                            if updated:
                                mrc_recompressed_pages += 1
                            else:
                                kept_original_pages += 1
                            if progress_callback is not None:
                                progress_callback(page_idx + 1, total_pages)
                        continue

                    # Flat raster page (or MRC page flattened by Resolution strategy).
                    orig_dpi = detect_page_original_dpi(src_page)
                    orig_bytes = detect_page_original_image_bytes(src_doc, src_page)
                    rotation = int(src_page.rotation) % 360

                    if opts.strategy == "mrc":
                        mask_dpi, layer_dpi = _resolve_mrc_dpis(orig_dpi, opts)
                        orig_filter = _detect_dominant_image_filter(src_doc, src_page)
                        rgb = render_page_rgb(src_page, mask_dpi)
                        worker_args = (
                            rgb,
                            rotation,
                            mask_dpi,
                            layer_dpi,
                            mrc_spec.jpeg_quality,
                            mrc_spec.jpx_db,
                            eff_gray,
                            opts.universal_jpeg,
                            eff_enh,
                            orig_bytes,
                            orig_filter,
                            opts.never_inflate,
                            opts.preserve_photo_pages,
                        )
                        if executor is not None:
                            mrc_fut = executor.submit(_flat_mrc_worker, worker_args)
                            pending.append(
                                (page_idx, "flat_mrc", (mrc_fut, orig_bytes))
                            )
                            if len(pending) >= chunk_limit:
                                _flush_pending(out_doc)
                        else:
                            encoded, had_color = _flat_mrc_worker(worker_args)
                            del rgb
                            if encoded is not None and _should_keep_compressed(
                                encoded.total_bytes,
                                orig_bytes,
                                options=opts,
                                source_had_color=had_color,
                            ):
                                new_page = write_mrc_page_to_pdf(
                                    out_doc,
                                    encoded,
                                    mediabox_width=float(src_page.mediabox.width),
                                    mediabox_height=float(src_page.mediabox.height),
                                    rotation=rotation,
                                )
                                _copy_invisible_text_layer(
                                    src_page, new_page, font=shared_font
                                )
                                rebuilt_page_indices.append(page_idx)
                                if encoded.is_photo_fallback:
                                    photo_fallback_pages += 1
                                else:
                                    mrc_pages += 1
                            else:
                                out_doc.insert_pdf(
                                    src_doc, from_page=page_idx, to_page=page_idx
                                )
                                kept_original_pages += 1
                            if progress_callback is not None:
                                progress_callback(page_idx + 1, total_pages)
                    else:
                        target_dpi = _resolve_resolution_dpi(orig_dpi, opts)
                        rgb = render_page_rgb(src_page, target_dpi)
                        res_args = (rgb, rotation, opts)
                        if executor is not None:
                            res_fut = executor.submit(_flat_resolution_worker, res_args)
                            pending.append(
                                (page_idx, "flat_res", (res_fut, orig_bytes))
                            )
                            if len(pending) >= chunk_limit:
                                _flush_pending(out_doc)
                        else:
                            res_payload, res_kind, byte_len, had_color = (
                                _flat_resolution_worker(res_args)
                            )
                            del rgb
                            if _should_keep_compressed(
                                byte_len,
                                orig_bytes,
                                options=opts,
                                source_had_color=had_color,
                            ):
                                new_page = _write_resolution_page_to_pdf(
                                    out_doc,
                                    res_payload,
                                    res_kind,
                                    mediabox_width=float(src_page.mediabox.width),
                                    mediabox_height=float(src_page.mediabox.height),
                                    rotation=rotation,
                                )
                                _copy_invisible_text_layer(
                                    src_page, new_page, font=shared_font
                                )
                                rebuilt_page_indices.append(page_idx)
                                resolution_pages += 1
                            else:
                                out_doc.insert_pdf(
                                    src_doc, from_page=page_idx, to_page=page_idx
                                )
                                kept_original_pages += 1
                            if progress_callback is not None:
                                progress_callback(page_idx + 1, total_pages)

                    if (
                        executor is None
                        and (page_idx + 1) % _STORE_SHRINK_INTERVAL == 0
                    ):
                        pymupdf.TOOLS.store_shrink(100)

                _flush_pending(out_doc)
                _check_cancelled(is_cancelled)

                # Copy links after all pages exist so forward LINK_GOTO targets resolve.
                for rebuilt_idx in rebuilt_page_indices:
                    _copy_page_links(src_doc[rebuilt_idx], out_doc[rebuilt_idx])

                metadata = src_doc.metadata
                if metadata:
                    out_doc.set_metadata(metadata)
                toc = src_doc.get_toc(simple=False)
                if toc:
                    out_doc.set_toc(toc)

                with contextlib.suppress(Exception):
                    out_doc.subset_fonts()

                out_doc.save(
                    tmp_path,
                    garbage=4,
                    deflate=True,
                    deflate_images=True,
                    deflate_fonts=True,
                )
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        _check_cancelled(is_cancelled)
        tmp_bytes = tmp_path.stat().st_size
        if not opts.discard_if_larger:
            discarded = False
        elif opts.max_output_ratio is not None:
            discarded = tmp_bytes > input_bytes * opts.max_output_ratio
        else:
            discarded = tmp_bytes >= input_bytes
        if discarded:
            tmp_path.unlink(missing_ok=True)
            output_bytes = tmp_bytes
        else:
            os.replace(tmp_path, dst)
            output_bytes = dst.resolve().stat().st_size
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        src_doc.close()
        pymupdf.TOOLS.store_shrink(100)

    resolved_dst = dst.resolve()
    return CompressionStats(
        input_path=src.resolve(),
        output_path=resolved_dst,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        total_pages=total_pages,
        mrc_pages=mrc_pages,
        mrc_recompressed_pages=mrc_recompressed_pages,
        vector_pages=vector_pages,
        resolution_pages=resolution_pages,
        photo_fallback_pages=photo_fallback_pages,
        kept_original_pages=kept_original_pages,
        skipped_pages=skipped_pages,
        discarded=discarded,
    )


def _extract_existing_mrc_mask(
    doc: pymupdf.Document,
    page: pymupdf.Page,
) -> NDArray[np.bool_] | None:
    """Extract the dominant 1-bit mask array from an existing MRC page for overlay."""
    mask_map = _page_mask_map(page)
    for mask_xref in mask_map.values():
        if mask_xref <= 0:
            continue
        try:
            pix = pymupdf.Pixmap(doc, mask_xref)
            if pix.n > 1:
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width
            )
            # In PDF /ImageMask, 0 is ink and 255 is transparent (or vice versa
            # depending on Decode; pick minority polarity as foreground text).
            dark_ratio = float(np.mean(arr < 128))
            mask = (arr < 128) if dark_ratio <= 0.5 else (arr >= 128)
            return np.asarray(mask, dtype=np.bool_)
        except Exception:  # noqa: BLE001
            continue
    return None


def preview_compress_page(
    input_path: Path | str,
    page_index: int,
    options: CompressionOptions,
    *,
    password: str | None = None,
    preview_dpi: int = 150,
    show_mask_overlay: bool = False,
) -> CompressionPreviewResult:
    """Run real single-page compression into memory for WYSIWYG GUI preview.

    Opens ``input_path`` independently so it is 100% thread-safe when invoked
    from a Qt background worker thread.

    Args:
        input_path: Source PDF file path.
        page_index: 0-based page index to preview.
        options: Active :class:`CompressionOptions`.
        password: Optional PDF password for encrypted files.
        preview_dpi: Render DPI for the returned preview bitmap.
        show_mask_overlay: When ``True``, tint 1-bit MRC text mask pixels.

    Returns:
        :class:`CompressionPreviewResult` with rendered RGB, real byte size,
        and strategy label.
    """
    src_doc = open_pdf(input_path, password=password)
    try:
        src_page = src_doc[page_index]
        orig_bytes = detect_page_original_image_bytes(src_doc, src_page)

        if options.preserve_first_page and page_index == 0 and len(src_doc) > 1:
            rendered = render_page_rgb(src_page, dpi=preview_dpi)
            return CompressionPreviewResult(
                preview_rgb=rendered,
                compressed_bytes=orig_bytes or 0,
                original_bytes=orig_bytes,
                detail_label="Preserved (Cover)",
                has_mrc_mask=False,
            )

        if options.skip_page_range and options.skip_page_range.strip():
            try:
                skipped = parse_page_range(options.skip_page_range, len(src_doc))
            except ValueError:
                skipped = frozenset()
            if page_index in skipped:
                rendered = render_page_rgb(src_page, dpi=preview_dpi)
                return CompressionPreviewResult(
                    preview_rgb=rendered,
                    compressed_bytes=orig_bytes or 0,
                    original_bytes=orig_bytes,
                    detail_label="Skipped",
                    has_mrc_mask=False,
                )

        page_kind = classify_page(src_doc, src_page)
        orig_dpi = detect_page_original_dpi(src_page)
        rotation = int(src_page.rotation) % 360

        mask_for_overlay: NDArray[np.bool_] | None = None
        detail_label = ""
        compressed_bytes = 0
        eff_enh = _effective_enhancement(options)
        eff_gray = _effective_grayscale(options)

        with pymupdf.open() as tmp_doc:
            if page_kind == "vector":
                tmp_doc.insert_pdf(src_doc, from_page=page_index, to_page=page_index)
                _optimize_vector_page_in_place(tmp_doc, tmp_doc[0], options, set())
                compressed_bytes = detect_page_original_image_bytes(
                    tmp_doc, tmp_doc[0]
                ) or len(tmp_doc.tobytes(garbage=4, deflate=True))
                detail_label = "Vector"
            elif page_kind == "mrc" and options.strategy == "mrc":
                spec = MRC_PRESETS[options.preset]
                layer_dpi = _resolve_existing_mrc_layer_dpi(options)
                tmp_doc.insert_pdf(src_doc, from_page=page_index, to_page=page_index)
                jobs = _collect_recompress_layer_jobs(
                    tmp_doc, tmp_doc[0], max_dpi=layer_dpi, processed_xrefs=set()
                )
                updated = False
                for xref, has_mask, _raw, _flt, _olen, tdims in jobs:
                    layer_enh = (
                        replace(eff_enh, flatten_shadows=False)
                        if (eff_enh is not None and has_mask > 0)
                        else eff_enh
                    )
                    if _recompress_xref_in_process(
                        tmp_doc,
                        xref,
                        target_dims=tdims,
                        jpeg_q=spec.jpeg_quality,
                        jpx_db=spec.jpx_db,
                        options=options,
                        layer_enh=layer_enh,
                    ):
                        updated = True
                compressed_bytes = (
                    detect_page_original_image_bytes(tmp_doc, tmp_doc[0]) or 0
                )
                layer_tag = (
                    f"{layer_dpi} DPI" if layer_dpi is not None else "Original DPI"
                )
                detail_label = f"MRC {layer_tag} layers" if updated else "Kept Original"
                if show_mask_overlay:
                    mask_for_overlay = _extract_existing_mrc_mask(tmp_doc, tmp_doc[0])
            elif options.strategy == "mrc":
                spec = MRC_PRESETS[options.preset]
                mask_dpi, layer_dpi = _resolve_mrc_dpis(orig_dpi, options)
                orig_filter = _detect_dominant_image_filter(src_doc, src_page)
                rgb = render_page_rgb(src_page, mask_dpi)
                had_color = not is_monochrome_image(rgb)
                unrot = _unrotate_rgb(rgb, rotation)
                if eff_enh is not None:
                    unrot = enhance_page_image(unrot, eff_enh)
                seg = segment_page_mrc(
                    unrot,
                    mask_dpi=mask_dpi,
                    layer_dpi=layer_dpi,
                    grayscale=eff_gray,
                )
                if options.preserve_photo_pages and seg.is_photo_fallback:
                    tmp_doc.insert_pdf(
                        src_doc, from_page=page_index, to_page=page_index
                    )
                    compressed_bytes = orig_bytes or 0
                    detail_label = "Preserved (Photo)"
                else:
                    encoded = encode_mrc_page_layers(
                        seg,
                        jpeg_quality=spec.jpeg_quality,
                        jpx_db=spec.jpx_db,
                        grayscale=eff_gray,
                        universal_jpeg=options.universal_jpeg,
                    )
                    fell_back_orig_format = False
                    if (
                        eff_enh is not None
                        and options.never_inflate
                        and orig_bytes is not None
                        and orig_bytes > 0
                        and encoded.total_bytes >= orig_bytes
                    ):
                        fallback_single = _encode_single_layer_budget(
                            unrot,
                            orig_bytes=orig_bytes,
                            orig_filter=orig_filter,
                            grayscale=eff_gray,
                            universal_jpeg=options.universal_jpeg,
                        )
                        if fallback_single.total_bytes < encoded.total_bytes:
                            encoded = fallback_single
                            fell_back_orig_format = True

                    if _should_keep_compressed(
                        encoded.total_bytes,
                        orig_bytes,
                        options=options,
                        source_had_color=had_color,
                    ):
                        write_mrc_page_to_pdf(
                            tmp_doc,
                            encoded,
                            mediabox_width=float(src_page.mediabox.width),
                            mediabox_height=float(src_page.mediabox.height),
                            rotation=rotation,
                        )
                        compressed_bytes = encoded.total_bytes
                        if fell_back_orig_format:
                            detail_label = "Original Format (Enhanced)"
                        elif encoded.is_photo_fallback:
                            detail_label = f"Photo ({layer_dpi} DPI)"
                        else:
                            layers_tag = (
                                "3-Layer MRC"
                                if encoded.fg is not None
                                else "2-Layer MRC"
                            )
                            detail_label = f"{layers_tag} ({mask_dpi}/{layer_dpi} DPI)"
                            if show_mask_overlay:
                                # Rotate mask back into visual orientation if rotated.
                                vis_mask = seg.mask
                                if rotation:
                                    vis_mask = np.rot90(
                                        vis_mask, k=(4 - (rotation // 90)) % 4
                                    )
                                mask_for_overlay = vis_mask
                    else:
                        tmp_doc.insert_pdf(
                            src_doc, from_page=page_index, to_page=page_index
                        )
                        compressed_bytes = orig_bytes or encoded.total_bytes
                        detail_label = "Kept Original"
            else:
                target_dpi = _resolve_resolution_dpi(orig_dpi, options)
                rgb = render_page_rgb(src_page, target_dpi)
                had_color = not is_monochrome_image(rgb)
                unrot = _unrotate_rgb(rgb, rotation)
                if eff_enh is not None:
                    unrot = enhance_page_image(unrot, eff_enh)
                res_payload, res_kind, byte_len = _encode_resolution_payload(
                    unrot, options
                )
                if _should_keep_compressed(
                    byte_len,
                    orig_bytes,
                    options=options,
                    source_had_color=had_color,
                ):
                    _write_resolution_page_to_pdf(
                        tmp_doc,
                        res_payload,
                        res_kind,
                        mediabox_width=float(src_page.mediabox.width),
                        mediabox_height=float(src_page.mediabox.height),
                        rotation=rotation,
                    )
                    compressed_bytes = byte_len
                    detail_label = f"{target_dpi} DPI"
                else:
                    tmp_doc.insert_pdf(
                        src_doc, from_page=page_index, to_page=page_index
                    )
                    compressed_bytes = orig_bytes or byte_len
                    detail_label = "Kept Original"

            rendered = render_page_rgb(tmp_doc[0], dpi=preview_dpi)

        if show_mask_overlay and mask_for_overlay is not None:
            rendered = render_mask_overlay(rendered, mask_for_overlay)

        return CompressionPreviewResult(
            preview_rgb=rendered,
            compressed_bytes=compressed_bytes,
            original_bytes=orig_bytes,
            detail_label=detail_label,
            has_mrc_mask=mask_for_overlay is not None,
        )
    finally:
        src_doc.close()
        pymupdf.TOOLS.store_shrink(100)
