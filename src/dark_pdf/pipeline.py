"""Core PDF rendering, enhancement, fidelity, and atomic export pipeline."""

from __future__ import annotations

import concurrent.futures
import io
import math
import multiprocessing
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image

from dark_pdf.compression import (
    COMPRESSION_LABELS,
    CompressionMode,
    encode_mrc_gray_layer,
    encode_mrc_layer,
    encode_page_image,
)
from dark_pdf.enhancer import (
    EnhancementConfig,
    RGBImage,
    enhance_gray_image,
    enhance_page_image,
)

ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]
_MrcLayerJob = tuple[int, int, bytes, str, EnhancementConfig, int | None]
_MrcWorkerResult = tuple[bytes, str, bool, int, int] | None

_STORE_SHRINK_INTERVAL = 16
DEFAULT_VECTOR_DPI = 200
_MIN_ORIGINAL_DPI = 72
_MAX_ORIGINAL_DPI = 600
_MIN_DOMINANT_IMAGE_AREA_RATIO = 0.15
_MIN_MRC_IMAGE_DIM = 100
_MP_MRC_MIN_PAGES = 4
_MP_MAX_WORKERS = 8


class PdfAuthenticationError(RuntimeError):
    """Raised when an encrypted PDF cannot be opened with the provided password.

    Attributes:
        password_provided: ``True`` if a password was supplied and rejected,
            ``False`` if the PDF requires a password and none was supplied.
    """

    def __init__(self, message: str, *, password_provided: bool) -> None:
        super().__init__(message)
        self.password_provided = password_provided


class ExportCancelledError(RuntimeError):
    """Raised when an in-progress PDF export is cancelled by the caller."""


@dataclass(frozen=True, slots=True)
class ExportOptions:
    """Configuration for exporting an enhanced PDF.

    Attributes:
        dpi: Render resolution in dots per inch (must be positive), or ``None``
            to export each enhanced page at its own detected original DPI
            (falling back to ``DEFAULT_VECTOR_DPI`` on pure vector pages).
        enhancement: Luminance enhancement parameters applied to enhanced pages.
        page_range: Optional 1-based page range expression (e.g., ``"2-4, 7"``).
            When provided, only those pages are enhanced while all other pages
            remain untouched in the exported document. ``None`` or blank means
            enhance all pages.
        skip_page_range: Optional 1-based page range expression to exclude from
            enhancement (e.g., ``"1, 10-15, 200-"``). Skipped pages remain
            untouched in the exported document.
        compression: Output image compression mode (default ``"match"``).
        auto_grayscale: When ``True``, automatically encode monochrome pages as
            1-channel grayscale even when ``enhancement.grayscale`` is ``False``.
        discard_if_larger: When ``True``, discard the generated output PDF
            without writing ``output_path`` if its byte size exceeds the
            allowed threshold (input size, or ``input_bytes * max_output_ratio``
            when ``max_output_ratio`` is set).
        max_output_ratio: Optional maximum allowed ratio of output bytes to
            input bytes when ``discard_if_larger`` is ``True`` (e.g., ``0.8``
            discards outputs larger than 80% of the original). ``None``
            discards when ``output_bytes >= input_bytes``.
        preserve_first_page: When ``True`` and the PDF has more than one page,
            copy page 1 (book cover) verbatim without enhancement.
    """

    dpi: int | None = None
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)
    page_range: str | None = None
    skip_page_range: str | None = None
    compression: CompressionMode = "match"
    auto_grayscale: bool = True
    discard_if_larger: bool = False
    max_output_ratio: float | None = None
    preserve_first_page: bool = False

    def __post_init__(self) -> None:
        """Validate export options.

        Raises:
            ValueError: If ``dpi`` is specified and not a positive integer,
                ``compression`` is not a known compression mode, or
                ``max_output_ratio`` is non-positive.
        """
        if self.dpi is not None and self.dpi <= 0:
            raise ValueError(f"dpi must be a positive integer, got {self.dpi}")
        if self.compression not in COMPRESSION_LABELS:
            valid = ", ".join(COMPRESSION_LABELS.keys())
            raise ValueError(
                f"Unknown compression mode {self.compression!r}. Valid: {valid}"
            )
        if self.max_output_ratio is not None and self.max_output_ratio <= 0.0:
            raise ValueError(
                f"max_output_ratio must be positive, got {self.max_output_ratio}"
            )


def parse_page_range(spec: str | None, page_count: int) -> frozenset[int]:
    """Parse a 1-based page-range expression into 0-based page indices.

    Accepts comma-separated page numbers, inclusive ranges, and open-ended or
    open-beginning ranges such as ``"1, 3-5, 8"``, ``"-10"`` (pages 1..10), or
    ``"2-"`` (pages 2..last). ``None`` or whitespace-only input selects all
    pages.

    Args:
        spec: 1-based page-range string or ``None``.
        page_count: Total number of pages in the document (must be >= 0).

    Returns:
        Frozen set of 0-based page indices to process.

    Raises:
        ValueError: If ``spec`` is malformed, contains reversed bounds, or
            references pages outside ``1..page_count``.
    """
    if page_count < 0:
        raise ValueError(f"page_count must be non-negative, got {page_count}")

    if spec is None or not spec.strip():
        return frozenset(range(page_count))

    if page_count == 0:
        raise ValueError("Cannot select pages from an empty document.")

    selected: set[int] = set()
    normalized = spec.replace("\u2013", "-").replace("\u2014", "-")
    parts = normalized.split(",")
    for raw_part in parts:
        token = raw_part.strip()
        if not token:
            raise ValueError(f"Invalid page range {spec!r}: empty entry near comma.")

        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(
                    f"Invalid page range {spec!r}: malformed range {token!r}."
                )
            raw_start = bounds[0].strip()
            raw_end = bounds[1].strip()
            if not raw_start and not raw_end:
                raise ValueError(
                    f"Invalid page range {spec!r}: malformed range {token!r}."
                )
            start = _parse_positive_int(raw_start, spec) if raw_start else 1
            end = _parse_positive_int(raw_end, spec) if raw_end else page_count
            if start > page_count:
                raise ValueError(
                    f"Invalid page range {spec!r}: page {start} exceeds document "
                    f"page count ({page_count})."
                )
            if end > page_count:
                raise ValueError(
                    f"Invalid page range {spec!r}: page {end} exceeds document "
                    f"page count ({page_count})."
                )
            if start > end:
                raise ValueError(
                    f"Invalid page range {spec!r}: range start {start} exceeds "
                    f"end {end}."
                )
            selected.update(range(start - 1, end))
        else:
            page_num = _parse_positive_int(token, spec)
            if page_num > page_count:
                raise ValueError(
                    f"Invalid page range {spec!r}: page {page_num} exceeds document "
                    f"page count ({page_count})."
                )
            selected.add(page_num - 1)

    return frozenset(selected)


def resolve_selected_pages(
    page_range: str | None,
    skip_page_range: str | None,
    page_count: int,
    *,
    preserve_first_page: bool = False,
) -> frozenset[int]:
    """Compute final 0-based page indices to process after skip/cover rules.

    Args:
        page_range: Optional 1-based include range (``None``/blank = all pages).
        skip_page_range: Optional 1-based exclude range (``None``/blank = none).
        page_count: Total number of pages in the document.
        preserve_first_page: When ``True`` and ``page_count > 1``, exclude page 1.

    Returns:
        Frozen set of 0-based page indices to process.
    """
    selected = parse_page_range(page_range, page_count)
    if skip_page_range is not None and skip_page_range.strip():
        skipped = parse_page_range(skip_page_range, page_count)
        selected = selected - skipped
    if preserve_first_page and page_count > 1:
        selected = selected - {0}
    return selected


def _parse_positive_int(raw: str, full_spec: str) -> int:
    """Parse a strictly positive 1-based page number token."""
    if not raw.isdigit():
        raise ValueError(
            f"Invalid page range {full_spec!r}: {raw!r} is not a positive page number."
        )
    value = int(raw)
    if value < 1:
        raise ValueError(
            f"Invalid page range {full_spec!r}: page numbers must start at 1."
        )
    return value


def open_pdf(path: Path | str, password: str | None = None) -> pymupdf.Document:
    """Open a PDF file, authenticating with ``password`` if encrypted.

    Args:
        path: Path to the PDF file.
        password: Optional password for encrypted PDFs.

    Returns:
        Opened, authenticated ``pymupdf.Document`` instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        PdfAuthenticationError: If the PDF is encrypted and ``password`` is
            missing or rejected.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Input PDF not found: {src}")

    doc = pymupdf.open(src)
    if doc.needs_pass:
        if password is None:
            doc.close()
            raise PdfAuthenticationError(
                f"PDF is password-protected: {src.name}",
                password_provided=False,
            )
        if not doc.authenticate(password):
            doc.close()
            raise PdfAuthenticationError(
                f"Incorrect password for PDF: {src.name}",
                password_provided=True,
            )
    return doc


def _dominant_image_infos(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Return image info entries covering at least 15% of ``page`` area."""
    page_area = float(page.rect.width) * float(page.rect.height)
    if page_area <= 0.0:
        return []

    dominant: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = page.get_image_info(xrefs=True)
    for info in images:
        px_w = int(info.get("width", 0))
        px_h = int(info.get("height", 0))
        bbox = info.get("bbox")
        if px_w <= 0 or px_h <= 0 or bbox is None:
            continue
        bbox_w = abs(float(bbox[2]) - float(bbox[0]))
        bbox_h = abs(float(bbox[3]) - float(bbox[1]))
        area = bbox_w * bbox_h
        if area > 0.0 and (area / page_area) >= _MIN_DOMINANT_IMAGE_AREA_RATIO:
            dominant.append(info)
    return dominant


def _page_mask_map(page: pymupdf.Page) -> dict[int, int]:
    """Map each image xref on ``page`` to its ``/Mask`` or ``/SMask`` xref."""
    mapping: dict[int, int] = {}
    for entry in page.get_images(full=True):
        xref = int(entry[0])
        smask = int(entry[1])
        if xref > 0:
            mapping[xref] = smask
    return mapping


def detect_page_original_dpi(page: pymupdf.Page) -> int | None:
    """Detect the highest effective DPI across a page's dominant raster layers.

    Uses rotation-invariant area-based resolution
    (``72 * sqrt((px_w * px_h) / (bbox_w * bbox_h))``) across all images
    covering at least 15% of the page area, returning the highest detected DPI
    clamped to ``72..600 DPI``. On multi-layer MRC pages (e.g., 100 DPI
    background + 300 DPI foreground/mask), this returns the crisp 300 DPI layer.

    Args:
        page: PyMuPDF page object to inspect.

    Returns:
        Detected integer DPI in ``[72, 600]``, or ``None`` if the page has no
        dominant raster image (e.g., a pure vector/born-digital page).
    """
    dominant = _dominant_image_infos(page)
    if not dominant:
        return None

    max_dpi = 0
    for info in dominant:
        px_w = int(info.get("width", 0))
        px_h = int(info.get("height", 0))
        bbox = info["bbox"]
        bbox_w = abs(float(bbox[2]) - float(bbox[0]))
        bbox_h = abs(float(bbox[3]) - float(bbox[1]))
        area = bbox_w * bbox_h
        if area <= 0.0:
            continue
        detected = int(round(72.0 * math.sqrt((px_w * px_h) / area)))
        if detected > max_dpi:
            max_dpi = detected

    if max_dpi <= 0:
        return None
    return max(_MIN_ORIGINAL_DPI, min(_MAX_ORIGINAL_DPI, max_dpi))


def detect_page_original_image_bytes(
    doc: pymupdf.Document,
    page: pymupdf.Page,
) -> int | None:
    """Return total encoded byte size of a page's dominant raster layers and masks.

    Sums ``doc.xref_stream_raw`` lengths across all unique dominant image xrefs
    and their associated ``/Mask`` or ``/SMask`` xrefs without decompressing
    any stream.

    Args:
        doc: Owning PyMuPDF document.
        page: Page to inspect.

    Returns:
        Total stored byte size across dominant layers and masks, or ``None`` for
        a pure vector page with no dominant raster scan.
    """
    dominant = _dominant_image_infos(page)
    if not dominant:
        return None

    mask_map = _page_mask_map(page)
    xrefs: set[int] = set()
    for info in dominant:
        xref = int(info.get("xref", 0))
        if xref <= 0:
            continue
        xrefs.add(xref)
        mask_xref = mask_map.get(xref, 0)
        if mask_xref > 0:
            xrefs.add(mask_xref)

    total = 0
    for xref in xrefs:
        try:
            raw_stream = doc.xref_stream_raw(xref)
        except Exception:  # noqa: BLE001
            continue
        if raw_stream:
            total += len(raw_stream)

    return total if total > 0 else None


def is_mrc_page(doc: pymupdf.Document, page: pymupdf.Page) -> bool:
    """Return ``True`` if ``page`` is a Mixed Raster Content (MRC) page.

    Uses metadata-only inspection (``page.get_images(full=True)`` and xref
    ``/Mask`` lookup) without decoding image streams, running in <1 ms/page.
    An MRC page has at least one raster image (>= 100x100 px) carrying an image
    xref ``/Mask`` or ``/SMask`` (such as Internet Archive / ABBYY FineReader
    books with separate foreground, background, and 1-bit text mask layers).

    Args:
        doc: Owning PyMuPDF document.
        page: Page to inspect.

    Returns:
        ``True`` if the page qualifies for in-place MRC layer enhancement.
    """
    for entry in page.get_images(full=True):
        xref = int(entry[0])
        smask = int(entry[1])
        width = int(entry[2])
        height = int(entry[3])
        if xref <= 0 or width < _MIN_MRC_IMAGE_DIM or height < _MIN_MRC_IMAGE_DIM:
            continue
        if smask > 0:
            return True
        mask_key = doc.xref_get_key(xref, "Mask")
        if mask_key[0] == "xref":
            return True
        image_mask_key = doc.xref_get_key(xref, "ImageMask")
        if image_mask_key[1] == "true":
            return True
    return False


def detect_page_mrc_mask_bytes(
    doc: pymupdf.Document,
    page: pymupdf.Page,
) -> int:
    """Return total stored bytes of ``/Mask``/``/SMask`` streams on ``page``."""
    mask_map = _page_mask_map(page)
    mask_xrefs = {m for m in mask_map.values() if m > 0}
    total = 0
    for xref in mask_xrefs:
        try:
            raw = doc.xref_stream_raw(xref)
        except Exception:  # noqa: BLE001
            continue
        if raw:
            total += len(raw)
    return total


def resolve_page_export_dpi(
    page: pymupdf.Page,
    requested_dpi: int | None,
) -> int:
    """Resolve the concrete export DPI for ``page``.

    Args:
        page: Source PDF page.
        requested_dpi: Explicit positive DPI, or ``None`` for Original DPI mode.

    Returns:
        Concrete positive DPI used to render ``page``.
    """
    if requested_dpi is not None:
        return requested_dpi
    detected = detect_page_original_dpi(page)
    return detected if detected is not None else DEFAULT_VECTOR_DPI


def render_page_rgb(page: pymupdf.Page, dpi: int) -> RGBImage:
    """Render a PDF page to an RGB ``uint8`` array at the given DPI.

    Args:
        page: PyMuPDF page object.
        dpi: Resolution in dots per inch.

    Returns:
        Rendered page pixels as an ``(H, W, 3)`` ``uint8`` array in visual orientation.
    """
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return (
        np.frombuffer(pix.samples, dtype=np.uint8)
        .reshape(pix.height, pix.width, 3)
        .copy()
    )


def _direction_to_rotate(dir_vec: tuple[float, float]) -> int:
    """Map a PyMuPDF text-line direction vector ``(cos, sin)`` to a 90° rotation."""
    dx, dy = dir_vec
    angle_deg = math.degrees(math.atan2(-dy, dx)) % 360.0
    snapped = int(round(angle_deg / 90.0)) * 90 % 360
    return snapped


def _copy_invisible_text_layer(
    src_page: pymupdf.Page,
    dst_page: pymupdf.Page,
    *,
    font: pymupdf.Font | None = None,
) -> None:
    """Re-embed source selectable text onto ``dst_page`` using invisible mode 3.

    Batches horizontal spans into a single ``pymupdf.TextWriter`` stream per page
    so large OCR/text PDFs do not explode XRef object counts or stall final save.

    Args:
        src_page: Source page providing text spans and positions.
        dst_page: Destination page with matching visual rect and rotation.
        font: Optional shared ``pymupdf.Font`` instance reused across pages.
    """
    raw: dict[str, Any] = src_page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    blocks: list[dict[str, Any]] = raw.get("blocks", [])
    if not blocks:
        return

    text_font = font if font is not None else pymupdf.Font("helv")
    writer = pymupdf.TextWriter(dst_page.rect)
    wrote_batched = False

    for block in blocks:
        if block.get("type") != 0:
            continue
        lines: list[dict[str, Any]] = block.get("lines", [])
        for line in lines:
            raw_dir = line.get("dir", (1.0, 0.0))
            text_rotate = _direction_to_rotate((float(raw_dir[0]), float(raw_dir[1])))
            spans: list[dict[str, Any]] = line.get("spans", [])
            for span in spans:
                text = str(span.get("text", ""))
                if not text:
                    continue
                origin_raw = span.get("origin")
                if origin_raw is None:
                    continue
                origin = pymupdf.Point(float(origin_raw[0]), float(origin_raw[1]))
                fontsize = max(float(span.get("size", 10.0)), 1.0)
                if text_rotate == 0:
                    writer.append(origin, text, font=text_font, fontsize=fontsize)
                    wrote_batched = True
                else:
                    dst_page.insert_text(
                        origin,
                        text,
                        fontsize=fontsize,
                        fontname="helv",
                        rotate=text_rotate,
                        render_mode=3,
                    )

    if wrote_batched:
        writer.write_text(dst_page, render_mode=3)


def _copy_page_links(src_page: pymupdf.Page, dst_page: pymupdf.Page) -> None:
    """Copy internal and external hyperlinks from ``src_page`` to ``dst_page``.

    Skips malformed internal ``LINK_GOTO`` targets whose destination page falls
    outside the destination document bounds.
    """
    dst_doc = dst_page.parent
    dst_page_count = len(dst_doc) if dst_doc is not None else 0
    links: list[dict[str, Any]] = src_page.get_links()
    for link in links:
        if link.get("kind") == pymupdf.LINK_GOTO:
            target_page = link.get("page")
            if not isinstance(target_page, int) or not (
                0 <= target_page < dst_page_count
            ):
                continue
        link_copy = {k: v for k, v in link.items() if k not in {"xref", "id"}}
        try:
            dst_page.insert_link(link_copy)
        except (ValueError, RuntimeError):
            continue


def _decode_xref_rgb(doc: pymupdf.Document, xref: int) -> RGBImage:
    """Decode an embedded PDF image xref into a contiguous RGB ``uint8`` array."""
    pix = pymupdf.Pixmap(doc, xref)
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    if (
        pix.colorspace is None
        or pix.colorspace.n != 3
        or pix.colorspace != pymupdf.csRGB
    ):
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return (
        np.frombuffer(pix.samples, dtype=np.uint8)
        .reshape(pix.height, pix.width, 3)
        .copy()
    )


def _process_mrc_stream_worker(
    args: tuple[
        bytes,
        str,
        EnhancementConfig,
        CompressionMode,
        bool,
        int | None,
    ],
) -> tuple[bytes, str, bool, int, int] | None:
    """Decode, enhance, and re-encode a raw JPX/JPEG MRC stream in a worker process.

    Returns ``None`` if Pillow cannot safely decode the stream directly (e.g.,
    CMYK or non-standard PDF filters), signaling the caller to fall back to
    PyMuPDF decoding on the main thread.
    """
    raw_bytes, orig_filter, layer_config, mode, auto_grayscale, orig_len = args
    if "/JPXDecode" not in orig_filter and "/DCTDecode" not in orig_filter:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode == "CMYK":
                return None
            width, height = img.size
            shadows_active = (
                layer_config.flatten_shadows and layer_config.shadow_strength > 0.0
            )
            if layer_config.grayscale and not shadows_active:
                gray = np.asarray(img.convert("L"), dtype=np.uint8)
                enhanced_gray = enhance_gray_image(gray, layer_config)
                del gray
                stream_bytes, pdf_filter = encode_mrc_gray_layer(
                    enhanced_gray,
                    orig_filter=orig_filter,
                    mode=mode,
                    target_bytes=orig_len,
                )
                return stream_bytes, pdf_filter, True, width, height

            rgb: RGBImage = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return None

    enhanced_rgb = enhance_page_image(rgb, layer_config)
    del rgb
    stream_bytes, pdf_filter, is_gray = encode_mrc_layer(
        enhanced_rgb,
        orig_filter=orig_filter,
        mode=mode,
        grayscale=layer_config.grayscale,
        auto_grayscale=auto_grayscale,
        target_bytes=orig_len,
    )
    return stream_bytes, pdf_filter, is_gray, width, height


def _apply_mrc_layer_update(
    out_doc: pymupdf.Document,
    xref: int,
    stream_bytes: bytes,
    pdf_filter: str,
    *,
    is_gray: bool,
    width: int,
    height: int,
) -> None:
    """Write an enhanced MRC layer stream and update its PDF dictionary keys."""
    out_doc.update_stream(xref, stream_bytes, compress=False)
    out_doc.xref_set_key(xref, "Filter", pdf_filter)
    out_doc.xref_set_key(xref, "ColorSpace", "/DeviceGray" if is_gray else "/DeviceRGB")
    out_doc.xref_set_key(xref, "BitsPerComponent", "8")
    out_doc.xref_set_key(xref, "Width", str(width))
    out_doc.xref_set_key(xref, "Height", str(height))
    out_doc.xref_set_key(xref, "DecodeParms", "null")
    out_doc.xref_set_key(xref, "Decode", "null")


def _enhance_mrc_xref_in_process(
    out_doc: pymupdf.Document,
    xref: int,
    smask: int,
    options: ExportOptions,
) -> None:
    """Enhance a single MRC layer xref on the current thread."""
    orig_raw = out_doc.xref_stream_raw(xref)
    orig_len = len(orig_raw) if orig_raw else None
    orig_filter = out_doc.xref_get_key(xref, "Filter")[1]

    layer_config = (
        replace(options.enhancement, flatten_shadows=False)
        if smask > 0
        else options.enhancement
    )

    if orig_raw:
        fast_result = _process_mrc_stream_worker(
            (
                orig_raw,
                orig_filter,
                layer_config,
                options.compression,
                options.auto_grayscale,
                orig_len,
            )
        )
        if fast_result is not None:
            stream_bytes, pdf_filter, is_gray, width, height = fast_result
            _apply_mrc_layer_update(
                out_doc,
                xref,
                stream_bytes,
                pdf_filter,
                is_gray=is_gray,
                width=width,
                height=height,
            )
            return

    rgb = _decode_xref_rgb(out_doc, xref)
    height, width = rgb.shape[:2]
    enhanced_rgb = enhance_page_image(rgb, layer_config)
    del rgb

    stream_bytes, pdf_filter, is_gray = encode_mrc_layer(
        enhanced_rgb,
        orig_filter=orig_filter,
        mode=options.compression,
        grayscale=layer_config.grayscale,
        auto_grayscale=options.auto_grayscale,
        target_bytes=orig_len,
    )
    del enhanced_rgb
    _apply_mrc_layer_update(
        out_doc,
        xref,
        stream_bytes,
        pdf_filter,
        is_gray=is_gray,
        width=width,
        height=height,
    )


def _collect_mrc_page_layers(
    out_doc: pymupdf.Document,
    page: pymupdf.Page,
    options: ExportOptions,
    processed_xrefs: set[int],
) -> list[tuple[int, int, bytes, str, EnhancementConfig, int | None]]:
    """Collect unique non-mask MRC layer jobs from ``page`` for enhancement."""
    entries = page.get_images(full=True)
    mask_xrefs = {int(entry[1]) for entry in entries if int(entry[1]) > 0}
    jobs: list[tuple[int, int, bytes, str, EnhancementConfig, int | None]] = []

    for entry in entries:
        xref = int(entry[0])
        smask = int(entry[1])
        bpc = int(entry[4])
        if xref <= 0 or bpc == 1 or xref in mask_xrefs or xref in processed_xrefs:
            continue
        processed_xrefs.add(xref)
        orig_raw = out_doc.xref_stream_raw(xref) or b""
        orig_len = len(orig_raw) if orig_raw else None
        orig_filter = out_doc.xref_get_key(xref, "Filter")[1]
        layer_config = (
            replace(options.enhancement, flatten_shadows=False)
            if smask > 0
            else options.enhancement
        )
        jobs.append((xref, smask, orig_raw, orig_filter, layer_config, orig_len))
    return jobs


def _enhance_mrc_page_in_place(
    out_doc: pymupdf.Document,
    page: pymupdf.Page,
    options: ExportOptions,
    processed_xrefs: set[int],
) -> None:
    """Enhance MRC foreground and background image streams in-place on one thread."""
    entries = page.get_images(full=True)
    mask_xrefs = {int(entry[1]) for entry in entries if int(entry[1]) > 0}

    for entry in entries:
        xref = int(entry[0])
        smask = int(entry[1])
        bpc = int(entry[4])
        if xref <= 0 or bpc == 1 or xref in mask_xrefs or xref in processed_xrefs:
            continue
        processed_xrefs.add(xref)
        _enhance_mrc_xref_in_process(out_doc, xref, smask, options)


def _check_cancelled(is_cancelled: CancelCheck | None) -> None:
    """Raise ``ExportCancelledError`` if the caller requested cancellation."""
    if is_cancelled is not None and is_cancelled():
        raise ExportCancelledError("PDF export was cancelled.")


@dataclass(frozen=True, slots=True)
class EnhanceResult:
    """Outcome summary returned by :func:`enhance_pdf_with_result`.

    Attributes:
        input_path: Resolved path to the source PDF.
        output_path: Resolved destination path for the enhanced PDF.
        input_bytes: Byte size of ``input_path``.
        output_bytes: Byte size of the generated output PDF (even when discarded).
        discarded: ``True`` when ``discard_if_larger`` dropped the output file.
    """

    input_path: Path
    output_path: Path
    input_bytes: int
    output_bytes: int
    discarded: bool = False


def enhance_pdf_with_result(
    input_path: Path | str,
    output_path: Path | str,
    options: ExportOptions | None = None,
    *,
    password: str | None = None,
    progress_callback: ProgressCallback | None = None,
    is_cancelled: CancelCheck | None = None,
) -> EnhanceResult:
    """Render, enhance, and atomically write an enhanced copy of a PDF.

    The source PDF is never modified. Preserves existing selectable text as an
    invisible text layer, bookmarks/TOC, hyperlinks, document metadata, and
    page dimensions/rotations. Pages excluded by ``options.page_range`` are
    copied verbatim so the full document structure stays intact.

    Args:
        input_path: Path to the source PDF file.
        output_path: Destination path for the enhanced PDF file.
        options: Optional export configuration; defaults to original DPI and
            default enhancement parameters.
        password: Optional password used to unlock encrypted input PDFs.
            Exported PDFs are always saved unlocked.
        progress_callback: Optional callback invoked after each page with
            ``(completed_pages, total_pages)``.
        is_cancelled: Optional zero-argument predicate polled between pages;
            returning ``True`` aborts export cleanly and removes temp files.

    Returns:
        :class:`EnhanceResult` with input/output sizes and discard status.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If ``output_path`` matches ``input_path`` or
            ``options.page_range`` is invalid.
        PdfAuthenticationError: If ``input_path`` is encrypted and ``password``
            is missing or incorrect.
        ExportCancelledError: If ``is_cancelled`` returns ``True``.
    """
    src = Path(input_path)
    dst = Path(output_path)
    opts = options if options is not None else ExportOptions()

    if not src.is_file():
        raise FileNotFoundError(f"Input PDF not found: {src}")

    if src.resolve() == dst.resolve():
        raise ValueError(
            "Output path must be different from input path to protect the original PDF."
        )

    input_bytes = src.stat().st_size
    src_doc = open_pdf(src, password=password)
    tmp_path: Path | None = None
    try:
        total_pages = len(src_doc)
        pages_to_enhance = resolve_selected_pages(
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
        processed_mrc_xrefs: set[int] = set()
        mrc_compression_eligible = opts.dpi is None and opts.compression in (
            "match",
            "high",
            "balanced",
            "compact",
        )
        mrc_page_indices: set[int] = (
            {idx for idx in pages_to_enhance if is_mrc_page(src_doc, src_doc[idx])}
            if mrc_compression_eligible
            else set()
        )
        use_mp_pool = len(mrc_page_indices) >= _MP_MRC_MIN_PAGES
        worker_count = min(_MP_MAX_WORKERS, max(1, os.cpu_count() or 1))
        chunk_limit = worker_count * 2

        executor: concurrent.futures.ProcessPoolExecutor | None = (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if use_mp_pool and worker_count > 1
            else None
        )

        def _flush_mrc_batch(
            out_doc: pymupdf.Document,
            batch_pages: list[tuple[int, list[_MrcLayerJob]]],
        ) -> None:
            """Process a bounded batch of MRC pages in parallel and update PDF xrefs."""
            if not batch_pages:
                return
            assert executor is not None
            futures_by_page: list[
                tuple[
                    int,
                    list[tuple[int, int, concurrent.futures.Future[_MrcWorkerResult]]],
                ]
            ] = []
            for p_idx, layer_jobs in batch_pages:
                page_futs: list[
                    tuple[int, int, concurrent.futures.Future[_MrcWorkerResult]]
                ] = []
                for (
                    xref,
                    smask,
                    raw_bytes,
                    orig_filter,
                    layer_config,
                    orig_len,
                ) in layer_jobs:
                    fut = executor.submit(
                        _process_mrc_stream_worker,
                        (
                            raw_bytes,
                            orig_filter,
                            layer_config,
                            opts.compression,
                            opts.auto_grayscale,
                            orig_len,
                        ),
                    )
                    page_futs.append((xref, smask, fut))
                futures_by_page.append((p_idx, page_futs))

            for p_idx, page_futs in futures_by_page:
                _check_cancelled(is_cancelled)
                for xref, smask, fut in page_futs:
                    result = fut.result()
                    if result is not None:
                        stream_bytes, pdf_filter, is_gray, width, height = result
                        _apply_mrc_layer_update(
                            out_doc,
                            xref,
                            stream_bytes,
                            pdf_filter,
                            is_gray=is_gray,
                            width=width,
                            height=height,
                        )
                    else:
                        _enhance_mrc_xref_in_process(out_doc, xref, smask, opts)
                if progress_callback is not None:
                    progress_callback(p_idx + 1, total_pages)
            pymupdf.TOOLS.store_shrink(100)

        try:
            with pymupdf.open() as out_doc:
                pending_mrc_batch: list[tuple[int, list[_MrcLayerJob]]] = []
                rebuilt_page_indices: list[int] = []

                for page_idx in range(total_pages):
                    _check_cancelled(is_cancelled)
                    src_page = src_doc[page_idx]

                    if page_idx in mrc_page_indices and executor is not None:
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        layer_jobs = _collect_mrc_page_layers(
                            out_doc,
                            out_doc[-1],
                            opts,
                            processed_mrc_xrefs,
                        )
                        pending_mrc_batch.append((page_idx, layer_jobs))
                        if len(pending_mrc_batch) >= chunk_limit:
                            _flush_mrc_batch(out_doc, pending_mrc_batch)
                            pending_mrc_batch.clear()
                        continue

                    if pending_mrc_batch:
                        _flush_mrc_batch(out_doc, pending_mrc_batch)
                        pending_mrc_batch.clear()

                    if page_idx not in pages_to_enhance:
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                    elif page_idx in mrc_page_indices:
                        out_doc.insert_pdf(
                            src_doc, from_page=page_idx, to_page=page_idx
                        )
                        _enhance_mrc_page_in_place(
                            out_doc,
                            out_doc[-1],
                            opts,
                            processed_mrc_xrefs,
                        )
                    else:
                        page_dpi = resolve_page_export_dpi(src_page, opts.dpi)
                        rgb = render_page_rgb(src_page, page_dpi)
                        enhanced_rgb = enhance_page_image(rgb, opts.enhancement)
                        del rgb

                        # Unrotate the visually oriented pixmap back into mediabox
                        # orientation before inserting, then re-apply page rotation.
                        rotation = int(src_page.rotation) % 360
                        if rotation:
                            enhanced_rgb = np.ascontiguousarray(
                                np.rot90(enhanced_rgb, k=rotation // 90)
                            )

                        target_bytes = (
                            detect_page_original_image_bytes(src_doc, src_page)
                            if opts.compression == "match"
                            else None
                        )
                        image_bytes = encode_page_image(
                            enhanced_rgb,
                            mode=opts.compression,
                            grayscale=opts.enhancement.grayscale,
                            auto_grayscale=opts.auto_grayscale,
                            target_bytes=target_bytes,
                        )
                        del enhanced_rgb

                        new_page = out_doc.new_page(
                            width=src_page.mediabox.width,
                            height=src_page.mediabox.height,
                        )
                        new_page.insert_image(
                            new_page.rect,
                            stream=image_bytes,
                            keep_proportion=False,
                        )
                        del image_bytes

                        if rotation:
                            new_page.set_rotation(rotation)
                        _copy_invisible_text_layer(src_page, new_page, font=shared_font)
                        rebuilt_page_indices.append(page_idx)

                    if (page_idx + 1) % _STORE_SHRINK_INTERVAL == 0:
                        pymupdf.TOOLS.store_shrink(100)

                    if progress_callback is not None:
                        progress_callback(page_idx + 1, total_pages)

                if pending_mrc_batch:
                    _flush_mrc_batch(out_doc, pending_mrc_batch)
                    pending_mrc_batch.clear()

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

                out_doc.save(tmp_path, deflate=True, garbage=1)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        _check_cancelled(is_cancelled)
        tmp_bytes = tmp_path.stat().st_size
        if opts.discard_if_larger:
            if opts.max_output_ratio is not None:
                discarded = tmp_bytes > int(input_bytes * opts.max_output_ratio)
            else:
                discarded = tmp_bytes >= input_bytes
        else:
            discarded = False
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

    return EnhanceResult(
        input_path=src.resolve(),
        output_path=dst.resolve(),
        input_bytes=input_bytes,
        output_bytes=output_bytes,
        discarded=discarded,
    )


def enhance_pdf(
    input_path: Path | str,
    output_path: Path | str,
    options: ExportOptions | None = None,
    *,
    password: str | None = None,
    progress_callback: ProgressCallback | None = None,
    is_cancelled: CancelCheck | None = None,
) -> Path:
    """Render, enhance, and atomically write an enhanced copy of a PDF.

    Wrapper around :func:`enhance_pdf_with_result` that returns the resolved
    output path.
    """
    result = enhance_pdf_with_result(
        input_path,
        output_path,
        options,
        password=password,
        progress_callback=progress_callback,
        is_cancelled=is_cancelled,
    )
    return result.output_path
