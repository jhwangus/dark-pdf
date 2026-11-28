"""Core PDF rendering, enhancement, fidelity, and atomic export pipeline."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from dark_pdf.compression import (
    COMPRESSION_LABELS,
    CompressionMode,
    encode_page_image,
)
from dark_pdf.enhancer import EnhancementConfig, RGBImage, enhance_page_image

ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]

_STORE_SHRINK_INTERVAL = 16
DEFAULT_VECTOR_DPI = 200
_MIN_ORIGINAL_DPI = 72
_MAX_ORIGINAL_DPI = 600
_MIN_DOMINANT_IMAGE_AREA_RATIO = 0.15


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
        compression: Output image compression mode (default ``"match"``).
        auto_grayscale: When ``True``, automatically encode monochrome pages as
            1-channel grayscale even when ``enhancement.grayscale`` is ``False``.
    """

    dpi: int | None = None
    enhancement: EnhancementConfig = field(default_factory=EnhancementConfig)
    page_range: str | None = None
    compression: CompressionMode = "match"
    auto_grayscale: bool = True

    def __post_init__(self) -> None:
        """Validate export options.

        Raises:
            ValueError: If ``dpi`` is specified and not a positive integer, or
                ``compression`` is not a known compression mode.
        """
        if self.dpi is not None and self.dpi <= 0:
            raise ValueError(f"dpi must be a positive integer, got {self.dpi}")
        if self.compression not in COMPRESSION_LABELS:
            valid = ", ".join(COMPRESSION_LABELS.keys())
            raise ValueError(
                f"Unknown compression mode {self.compression!r}. Valid: {valid}"
            )


def parse_page_range(spec: str | None, page_count: int) -> frozenset[int]:
    """Parse a 1-based page-range expression into 0-based page indices.

    Accepts comma-separated page numbers and inclusive ranges such as
    ``"1, 3-5, 8"``. ``None`` or whitespace-only input selects all pages.

    Args:
        spec: 1-based page-range string or ``None``.
        page_count: Total number of pages in the document (must be >= 0).

    Returns:
        Frozen set of 0-based page indices to enhance.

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
    parts = spec.split(",")
    for raw_part in parts:
        token = raw_part.strip()
        if not token:
            raise ValueError(f"Invalid page range {spec!r}: empty entry near comma.")

        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(
                    f"Invalid page range {spec!r}: malformed range {token!r}."
                )
            start = _parse_positive_int(bounds[0].strip(), spec)
            end = _parse_positive_int(bounds[1].strip(), spec)
            if start > end:
                raise ValueError(
                    f"Invalid page range {spec!r}: range start {start} exceeds "
                    f"end {end}."
                )
            if end > page_count:
                raise ValueError(
                    f"Invalid page range {spec!r}: page {end} exceeds document "
                    f"page count ({page_count})."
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


def detect_page_original_dpi(page: pymupdf.Page) -> int | None:
    """Detect the effective DPI of a page's dominant embedded raster image.

    Uses rotation-invariant area-based resolution
    (``72 * sqrt((px_w * px_h) / (bbox_w * bbox_h))``) on the largest image
    covering at least 15% of the page area, clamped to ``72..600 DPI``.

    Args:
        page: PyMuPDF page object to inspect.

    Returns:
        Detected integer DPI in ``[72, 600]``, or ``None`` if the page has no
        dominant raster image (e.g., a pure vector/born-digital page).
    """
    page_area = float(page.rect.width) * float(page.rect.height)
    if page_area <= 0.0:
        return None

    best_area = 0.0
    best_pixels = 0
    images: list[dict[str, Any]] = page.get_image_info(xrefs=False)
    for info in images:
        px_w = int(info.get("width", 0))
        px_h = int(info.get("height", 0))
        bbox = info.get("bbox")
        if px_w <= 0 or px_h <= 0 or bbox is None:
            continue
        bbox_w = abs(float(bbox[2]) - float(bbox[0]))
        bbox_h = abs(float(bbox[3]) - float(bbox[1]))
        area = bbox_w * bbox_h
        if area > best_area:
            best_area = area
            best_pixels = px_w * px_h

    if best_area <= 0.0 or (best_area / page_area) < _MIN_DOMINANT_IMAGE_AREA_RATIO:
        return None

    detected = int(round(72.0 * math.sqrt(best_pixels / best_area)))
    return max(_MIN_ORIGINAL_DPI, min(_MAX_ORIGINAL_DPI, detected))


def detect_page_original_image_bytes(
    doc: pymupdf.Document,
    page: pymupdf.Page,
) -> int | None:
    """Return the encoded byte size of a page's dominant embedded raster image.

    Uses ``doc.xref_stream_raw`` to measure stored stream size in O(1) without
    decompressing the image.

    Args:
        doc: Owning PyMuPDF document.
        page: Page to inspect.

    Returns:
        Byte length of the dominant embedded image stream, or ``None`` for a
        pure vector page with no dominant raster scan.
    """
    page_area = float(page.rect.width) * float(page.rect.height)
    if page_area <= 0.0:
        return None

    best_area = 0.0
    best_xref = 0
    images: list[dict[str, Any]] = page.get_image_info(xrefs=True)
    for info in images:
        xref = int(info.get("xref", 0))
        bbox = info.get("bbox")
        if xref <= 0 or bbox is None:
            continue
        bbox_w = abs(float(bbox[2]) - float(bbox[0]))
        bbox_h = abs(float(bbox[3]) - float(bbox[1]))
        area = bbox_w * bbox_h
        if area > best_area:
            best_area = area
            best_xref = xref

    if (
        best_xref <= 0
        or best_area <= 0.0
        or (best_area / page_area) < _MIN_DOMINANT_IMAGE_AREA_RATIO
    ):
        return None

    try:
        raw_stream = doc.xref_stream_raw(best_xref)
    except Exception:  # noqa: BLE001
        return None
    return len(raw_stream) if raw_stream else None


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
    """Copy internal and external hyperlinks from ``src_page`` to ``dst_page``."""
    links: list[dict[str, Any]] = src_page.get_links()
    for link in links:
        link_copy = {k: v for k, v in link.items() if k not in {"xref", "id"}}
        dst_page.insert_link(link_copy)


def _check_cancelled(is_cancelled: CancelCheck | None) -> None:
    """Raise ``ExportCancelledError`` if the caller requested cancellation."""
    if is_cancelled is not None and is_cancelled():
        raise ExportCancelledError("PDF export was cancelled.")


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

    The source PDF is never modified. Preserves existing selectable text as an
    invisible text layer, bookmarks/TOC, hyperlinks, document metadata, and
    page dimensions/rotations. Pages excluded by ``options.page_range`` are
    copied verbatim so the full document structure stays intact.

    Args:
        input_path: Path to the source PDF file.
        output_path: Destination path for the enhanced PDF file.
        options: Optional export configuration; defaults to 200 DPI and
            default enhancement parameters.
        password: Optional password used to unlock encrypted input PDFs.
            Exported PDFs are always saved unlocked.
        progress_callback: Optional callback invoked after each page with
            ``(completed_pages, total_pages)``.
        is_cancelled: Optional zero-argument predicate polled between pages;
            returning ``True`` aborts export cleanly and removes temp files.

    Returns:
        Resolved path to the newly written enhanced PDF.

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

    src_doc = open_pdf(src, password=password)
    tmp_path: Path | None = None
    try:
        total_pages = len(src_doc)
        pages_to_enhance = parse_page_range(opts.page_range, total_pages)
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
        with pymupdf.open() as out_doc:
            for page_idx in range(total_pages):
                _check_cancelled(is_cancelled)
                src_page = src_doc[page_idx]

                if page_idx not in pages_to_enhance:
                    out_doc.insert_pdf(src_doc, from_page=page_idx, to_page=page_idx)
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
                    _copy_page_links(src_page, new_page)

                if (page_idx + 1) % _STORE_SHRINK_INTERVAL == 0:
                    pymupdf.TOOLS.store_shrink(100)

                if progress_callback is not None:
                    progress_callback(page_idx + 1, total_pages)

            _check_cancelled(is_cancelled)

            metadata = src_doc.metadata
            if metadata:
                out_doc.set_metadata(metadata)

            toc = src_doc.get_toc(simple=False)
            if toc:
                out_doc.set_toc(toc)

            out_doc.save(tmp_path, deflate=True, garbage=1)

        _check_cancelled(is_cancelled)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        src_doc.close()
        pymupdf.TOOLS.store_shrink(100)

    return dst.resolve()
