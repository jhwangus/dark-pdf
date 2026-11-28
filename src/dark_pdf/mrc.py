"""Self-contained Mixed Raster Content (MRC) segmentation and PDF XObject encoding."""

from __future__ import annotations

import io
import zlib
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
import pymupdf
from numpy.typing import NDArray
from PIL import Image, TiffImagePlugin

from dark_pdf.compression import has_jpeg2000_support, is_monochrome_image
from dark_pdf.enhancer import RGBImage

MaskFilter = Literal["/CCITTFaxDecode", "/FlateDecode"]
RasterFilter = Literal["/JPXDecode", "/DCTDecode", "/FlateDecode"]

_TIFF_TAG_PHOTOMETRIC = 262
_TIFF_TAG_STRIP_OFFSETS = 273
_TIFF_TAG_ROWS_PER_STRIP = 278
_TIFF_TAG_STRIP_BYTE_COUNTS = 279

_SAUVOLA_K = 0.22
_MIN_LOCAL_CONTRAST = 18.0
_MAX_TEXT_LUMA = 215
_MIN_MASK_RATIO = 0.001
_MAX_PHOTO_BLOB_AREA_RATIO = 0.025
_DARK_BANNER_LUMA = 110.0
_UNIFORM_BG_STD_THRESHOLD = 3.5
_UNIFORM_INK_CHROMA_P95 = 22.0
_UNIFORM_INK_LUMA_STD = 40.0
_MIN_LAYER_DIM = 16


@dataclass(frozen=True, slots=True)
class MrcSegmentResult:
    """Segmented layers produced from a flat raster page for MRC encoding.

    Attributes:
        mask: ``(H, W)`` boolean array where ``True`` marks sharp foreground
            text and line-art pixels at ``mask_dpi``.
        bg_rgb: Halo-free downsampled background RGB image at ``layer_dpi``
            (or a compact flat image for uniform near-white backgrounds).
        fg_rgb: Downsampled foreground color RGB image at ``layer_dpi`` for
            3-layer MRC, or ``None`` for 2-layer solid-ink stencil MRC.
        solid_ink_rgb: Median ink ``(R, G, B)`` tuple used when ``fg_rgb`` is
            ``None`` (2-layer MRC).
        is_photo_fallback: ``True`` when the page is photo/cover dominated and
            should be encoded as a single continuous-tone layer instead of MRC.
    """

    mask: NDArray[np.bool_]
    bg_rgb: RGBImage
    fg_rgb: RGBImage | None
    solid_ink_rgb: tuple[int, int, int]
    is_photo_fallback: bool


@dataclass(frozen=True, slots=True)
class EncodedMask:
    """Encoded 1-bit PDF ``/ImageMask`` stream ready for XObject embedding.

    Polarity follows PDF's default ``/Decode [0 1]`` convention for
    ``/ImageMask true``: bit ``0`` paints foreground ink and bit ``1`` is
    transparent so the background shows through.

    Attributes:
        data: Encoded bitstream bytes.
        pdf_filter: PDF stream filter name (``/CCITTFaxDecode`` or ``/FlateDecode``).
        width: Mask pixel width.
        height: Mask pixel height.
        decode_parms: Optional PDF dictionary string for ``/DecodeParms``.
    """

    data: bytes
    pdf_filter: MaskFilter
    width: int
    height: int
    decode_parms: str = ""


@dataclass(frozen=True, slots=True)
class EncodedRasterLayer:
    """Encoded continuous-tone PDF image stream for an MRC background or foreground.

    Attributes:
        data: Compressed stream bytes.
        pdf_filter: PDF stream filter name.
        width: Layer pixel width.
        height: Layer pixel height.
        is_grayscale: ``True`` for ``/DeviceGray``, ``False`` for ``/DeviceRGB``.
    """

    data: bytes
    pdf_filter: RasterFilter
    width: int
    height: int
    is_grayscale: bool


@dataclass(frozen=True, slots=True)
class EncodedMrcPage:
    """Complete encoded MRC payload ready to embed onto a PDF page.

    Attributes:
        bg: Encoded background (or full-page continuous-tone fallback) layer.
        fg: Encoded foreground color layer for 3-layer MRC, or ``None`` for
            2-layer stencil MRC and photo fallback.
        mask: Encoded 1-bit text mask, or ``None`` for photo fallback.
        solid_ink_rgb: Fill color ``(R, G, B)`` used for 2-layer stencil MRC.
        is_photo_fallback: ``True`` when encoded as a single continuous-tone layer.
        total_bytes: Sum of all encoded stream byte lengths on the page.
    """

    bg: EncodedRasterLayer
    fg: EncodedRasterLayer | None
    mask: EncodedMask | None
    solid_ink_rgb: tuple[int, int, int]
    is_photo_fallback: bool
    total_bytes: int


def _scaled_dimensions(
    width: int,
    height: int,
    src_dpi: int,
    dst_dpi: int,
) -> tuple[int, int]:
    """Compute positive downsampled ``(w, h)`` clamped to never upsample."""
    if dst_dpi >= src_dpi or src_dpi <= 0:
        return width, height
    scale = float(dst_dpi) / float(src_dpi)
    out_w = max(_MIN_LAYER_DIM, int(round(width * scale)))
    out_h = max(_MIN_LAYER_DIM, int(round(height * scale)))
    return min(width, out_w), min(height, out_h)


def _detect_dark_banners(gray: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Identify large dark/inverted banner regions to exclude from the text mask.

    Args:
        gray: ``(H, W)`` ``uint8`` luminance array.

    Returns:
        Boolean mask where ``True`` marks dark background banner zones.
    """
    height, width = gray.shape
    work_scale = min(1.0, 256.0 / float(max(height, width, 1)))
    w_small = max(16, int(round(width * work_scale)))
    h_small = max(16, int(round(height * work_scale)))
    small = cv2.resize(gray, (w_small, h_small), interpolation=cv2.INTER_AREA)

    # Local mean luminance stays bright (~200+) over normal dark text on white
    # paper (mostly paper pixels), while dropping below _DARK_BANNER_LUMA inside
    # genuine dark boxes even when they contain thin white inverted text.
    k_size = max(7, int(round(min(w_small, h_small) * 0.055))) | 1
    local_mean = cv2.boxFilter(
        small.astype(np.float32),
        cv2.CV_32F,
        (k_size, k_size),
        borderType=cv2.BORDER_REPLICATE,
    )
    dark_small = (local_mean < _DARK_BANNER_LUMA).astype(np.uint8)

    # Keep only sizable dark regions (>= 0.8% of page area) so bold text never triggers.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark_small, connectivity=8
    )
    min_banner_area = max(25, int(round(w_small * h_small * 0.008)))
    banner_small = np.zeros((h_small, w_small), dtype=np.uint8)
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        if area >= min_banner_area and bw >= 8 and bh >= 5:
            banner_small[labels == label_id] = 255

    if not np.any(banner_small):
        return np.zeros((height, width), dtype=np.bool_)

    # Slightly dilate to cover banner borders cleanly.
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    banner_small = cv2.dilate(banner_small, dil_k)
    resized = cv2.resize(banner_small, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.asarray(resized > 0, dtype=np.bool_)


def _filter_photo_and_large_blobs(
    candidate_mask: NDArray[np.bool_],
    mask_dpi: int,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Separate crisp text/line-art components from large solid photo/graphic blobs.

    Args:
        candidate_mask: Initial ``(H, W)`` boolean foreground candidate mask.
        mask_dpi: Effective DPI of ``candidate_mask``.

    Returns:
        Tuple of ``(text_mask, excluded_blob_mask)``.
    """
    height, width = candidate_mask.shape
    total_area = float(height * width)
    if total_area <= 0.0 or not np.any(candidate_mask):
        empty = np.zeros((height, width), dtype=np.bool_)
        return empty, empty

    mask_u8 = candidate_mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )

    max_blob_area = max(400, int(round(total_area * _MAX_PHOTO_BLOB_AREA_RATIO)))
    # Solid filled regions thicker than ~16 px at 300 DPI (scaled by DPI) that also
    # occupy substantial bbox area are typically photos/graphics, not text strokes.
    max_text_h = max(36, int(round(height * 0.14)))
    max_text_w = max(36, int(round(width * 0.35)))
    min_speckle_area = 1 if mask_dpi <= 150 else 2

    keep_lut = np.zeros(num_labels, dtype=np.bool_)
    exclude_lut = np.zeros(num_labels, dtype=np.bool_)

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])

        if area < min_speckle_area:
            continue

        bbox_area = max(1, bw * bh)
        fill_ratio = float(area) / float(bbox_area)
        is_huge_blob = area > max_blob_area
        is_large_dense_block = bw > max_text_w and bh > max_text_h and fill_ratio > 0.28

        if is_huge_blob or is_large_dense_block:
            exclude_lut[label_id] = True
        else:
            keep_lut[label_id] = True

    text_mask = keep_lut[labels]
    excluded_mask = exclude_lut[labels]

    # Also detect thick solid photographic patches inside remaining mask via
    # morphological opening with a stroke-width kernel (~18 px at 300 DPI).
    thick_px = max(9, int(round(mask_dpi * 0.065))) | 1
    thick_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick_px, thick_px))
    thick_core = cv2.morphologyEx(
        text_mask.astype(np.uint8), cv2.MORPH_OPEN, thick_kernel
    )
    if np.any(thick_core):
        # Expand thick core to remove the connected solid region from text_mask.
        expand_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (thick_px + 4, thick_px + 4)
        )
        thick_zone = cv2.dilate(thick_core, expand_k) > 0
        # Only drop thick zones that are genuinely photo/figure-sized (>= 0.4% area).
        if float(np.count_nonzero(thick_zone)) / total_area >= 0.004:
            excluded_mask = excluded_mask | (text_mask & thick_zone)
            text_mask = text_mask & (~thick_zone)

    return text_mask, excluded_mask


def _build_halo_free_background(
    rgb: RGBImage,
    text_mask: NDArray[np.bool_],
    photo_mask: NDArray[np.bool_],
    *,
    bg_w: int,
    bg_h: int,
    grayscale: bool,
) -> RGBImage:
    """Build a halo-free, gently denoised background layer at ``(bg_w, bg_h)``.

    Uses normalized area downsampling over non-text pixels so dark letter
    strokes cannot bleed gray halos into the low-resolution background, followed
    by low-resolution inpainting for any fully covered cells.
    """
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    erased = cv2.dilate(text_mask.astype(np.uint8), dil_kernel) > 0
    valid = (~erased).astype(np.float32)

    valid_small = cv2.resize(valid, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    holes = valid_small < 0.05

    if grayscale:
        gray_u8 = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        weighted = gray_u8.astype(np.float32) * valid
        weighted_small = cv2.resize(
            weighted, (bg_w, bg_h), interpolation=cv2.INTER_AREA
        )
        denom = np.where(holes, np.float32(1.0), valid_small)
        bg_gray_f = np.clip(weighted_small / denom, 0.0, 255.0)
        bg_gray = np.rint(bg_gray_f).astype(np.uint8)
        if np.any(holes):
            bg_gray = np.asarray(
                cv2.inpaint(
                    bg_gray,
                    holes.astype(np.uint8) * 255,
                    inpaintRadius=3,
                    flags=cv2.INPAINT_TELEA,
                ),
                dtype=np.uint8,
            )
        bg_rgb = np.repeat(bg_gray[:, :, np.newaxis], 3, axis=2)
    else:
        weighted_rgb = rgb.astype(np.float32) * valid[:, :, np.newaxis]
        weighted_small = cv2.resize(
            weighted_rgb, (bg_w, bg_h), interpolation=cv2.INTER_AREA
        )
        denom = np.where(holes, np.float32(1.0), valid_small)[:, :, np.newaxis]
        bg_f = np.clip(weighted_small / denom, 0.0, 255.0)
        bg_rgb = np.rint(bg_f).astype(np.uint8)
        if np.any(holes):
            bg_bgr = cv2.cvtColor(bg_rgb, cv2.COLOR_RGB2BGR)
            inpainted = cv2.inpaint(
                bg_bgr,
                holes.astype(np.uint8) * 255,
                inpaintRadius=3,
                flags=cv2.INPAINT_TELEA,
            )
            bg_rgb = np.asarray(
                cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB), dtype=np.uint8
            )

    # Lightly smooth paper grain outside photo/banner regions without altering tone.
    has_photo_zones = bool(np.any(photo_mask))
    if not has_photo_zones:
        # Measure spatial std per channel so uniform tinted/warm paper still collapses.
        bg_spatial_std = float(np.max(np.std(bg_rgb.astype(np.float32), axis=(0, 1))))
        if bg_spatial_std < _UNIFORM_BG_STD_THRESHOLD:
            median_col = np.rint(np.median(bg_rgb.reshape(-1, 3), axis=0)).astype(
                np.uint8
            )
            return np.broadcast_to(
                median_col[np.newaxis, np.newaxis, :],
                (_MIN_LAYER_DIM, _MIN_LAYER_DIM, 3),
            ).copy()
        return np.asarray(
            cv2.GaussianBlur(bg_rgb, (3, 3), sigmaX=0.75, sigmaY=0.75),
            dtype=np.uint8,
        )

    photo_small = (
        cv2.resize(
            photo_mask.astype(np.uint8), (bg_w, bg_h), interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    smoothed = np.asarray(
        cv2.GaussianBlur(bg_rgb, (3, 3), sigmaX=0.75, sigmaY=0.75),
        dtype=np.uint8,
    )
    return np.where(photo_small[:, :, np.newaxis], bg_rgb, smoothed)


def _build_foreground_layer(
    rgb: RGBImage,
    text_mask: NDArray[np.bool_],
    *,
    fg_w: int,
    fg_h: int,
    grayscale: bool,
) -> tuple[RGBImage | None, tuple[int, int, int]]:
    """Build either a 2-layer solid ink color or a 3-layer downsampled foreground.

    Returns:
        Tuple of ``(fg_rgb_or_none, solid_ink_rgb)``.
    """
    ink_pixels = rgb[text_mask]
    if ink_pixels.size == 0:
        return None, (0, 0, 0)

    if grayscale:
        luma = (
            0.299 * ink_pixels[:, 0].astype(np.float32)
            + 0.587 * ink_pixels[:, 1].astype(np.float32)
            + 0.114 * ink_pixels[:, 2].astype(np.float32)
        )
        core_luma = int(np.clip(round(float(np.percentile(luma, 25.0))), 0, 120))
        return None, (core_luma, core_luma, core_luma)

    # Check if ink is effectively monochrome (ignore anti-aliased fringe luminance
    # spread by sampling core ink pixels at the 25th luminance percentile).
    spread = np.max(ink_pixels, axis=1).astype(np.int16) - np.min(
        ink_pixels, axis=1
    ).astype(np.int16)
    p95_chroma = float(np.percentile(spread, 95.0))
    ink_luma = (
        0.299 * ink_pixels[:, 0].astype(np.float32)
        + 0.587 * ink_pixels[:, 1].astype(np.float32)
        + 0.114 * ink_pixels[:, 2].astype(np.float32)
    )
    core_mask = ink_luma <= float(np.percentile(ink_luma, 50.0))
    core_std = float(np.std(ink_luma[core_mask])) if np.any(core_mask) else 0.0

    if p95_chroma < _UNIFORM_INK_CHROMA_P95 and core_std < _UNIFORM_INK_LUMA_STD:
        core_rgb = ink_pixels[core_mask] if np.any(core_mask) else ink_pixels
        med_rgb = np.rint(np.median(core_rgb, axis=0)).astype(np.int32)
        return None, (
            int(np.clip(med_rgb[0], 0, 255)),
            int(np.clip(med_rgb[1], 0, 255)),
            int(np.clip(med_rgb[2], 0, 255)),
        )

    # 3-layer MRC: normalized area downsample over ink pixels, then fill empty
    # background cells via nearest-ink Voronoi propagation so no white paper
    # bleeds into colored text edges when resampled.
    ink_f = text_mask.astype(np.float32)
    ink_small = cv2.resize(ink_f, (fg_w, fg_h), interpolation=cv2.INTER_AREA)
    has_ink = ink_small >= 0.02

    weighted_fg = rgb.astype(np.float32) * ink_f[:, :, np.newaxis]
    weighted_small = cv2.resize(weighted_fg, (fg_w, fg_h), interpolation=cv2.INTER_AREA)
    denom = np.where(has_ink, ink_small, np.float32(1.0))[:, :, np.newaxis]
    fg_rgb = np.rint(np.clip(weighted_small / denom, 0.0, 255.0)).astype(np.uint8)

    if not np.all(has_ink):
        missing = (~has_ink).astype(np.uint8)
        # distanceTransformWithLabels maps every missing pixel to its nearest ink pixel.
        _, nearest_labels = cv2.distanceTransformWithLabels(
            missing,
            cv2.DIST_L2,
            cv2.DIST_MASK_3,
            labelType=cv2.DIST_LABEL_PIXEL,
        )
        # Labels are 1-indexed over the zero (present-ink) pixels in row-major order.
        ink_coords = np.flatnonzero(has_ink)
        if ink_coords.size > 0:
            flat_fg = fg_rgb.reshape(-1, 3)
            label_idx = np.clip(nearest_labels.reshape(-1) - 1, 0, ink_coords.size - 1)
            filled = flat_fg[ink_coords[label_idx]].reshape(fg_h, fg_w, 3)
            fg_rgb = np.where(has_ink[:, :, np.newaxis], fg_rgb, filled)

    return fg_rgb, (0, 0, 0)


def segment_page_mrc(
    rgb: RGBImage,
    *,
    mask_dpi: int,
    layer_dpi: int,
    grayscale: bool = False,
) -> MrcSegmentResult:
    """Segment a flat raster page into MRC layers (2-layer, 3-layer, or photo fallback).

    Args:
        rgb: Input ``(H, W, 3)`` ``uint8`` page image rendered at ``mask_dpi``.
        mask_dpi: Effective DPI of ``rgb`` (used for the 1-bit text mask).
        layer_dpi: Target DPI for downsampled background and foreground layers.
        grayscale: When ``True``, produce grayscale background and 2-layer ink.

    Returns:
        :class:`MrcSegmentResult` holding the segmented layers and fallback flag.
    """
    height, width = rgb.shape[:2]
    gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    gray_f = gray.astype(np.float32)

    # 1. Detect large dark/inverted banner regions first so they stay in background.
    dark_banners = _detect_dark_banners(gray)

    # 2. Sauvola-style local adaptive thresholding via fast box filters.
    win = max(15, int(round(mask_dpi * 0.12))) | 1
    mean = cv2.boxFilter(
        gray_f, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE
    )
    sq_mean = cv2.boxFilter(
        gray_f * gray_f, cv2.CV_32F, (win, win), borderType=cv2.BORDER_REPLICATE
    )
    std = np.sqrt(np.maximum(sq_mean - mean * mean, np.float32(0.0)))
    sauvola_thresh = mean * (
        np.float32(1.0)
        + np.float32(_SAUVOLA_K) * (std / np.float32(128.0) - np.float32(1.0))
    )

    candidate: NDArray[np.bool_] = (
        (gray_f < sauvola_thresh)
        & ((mean - gray_f) >= np.float32(_MIN_LOCAL_CONTRAST))
        & (gray < _MAX_TEXT_LUMA)
        & (~dark_banners)
    )

    # 3. Filter large photo/graphic blobs out of the 1-bit text mask.
    text_mask, excluded_blobs = _filter_photo_and_large_blobs(candidate, mask_dpi)
    photo_zones = dark_banners | excluded_blobs

    total_pixels = float(max(1, height * width))
    mask_ratio = float(np.count_nonzero(text_mask)) / total_pixels
    photo_ratio = float(np.count_nonzero(photo_zones)) / total_pixels

    # 4. Photo-only / cover page fallback: avoid harsh binarization on photo pages.
    if mask_ratio < _MIN_MASK_RATIO or (photo_ratio > 0.35 and mask_ratio < 0.015):
        fallback_w, fallback_h = _scaled_dimensions(
            width, height, mask_dpi, max(layer_dpi, min(mask_dpi, 150))
        )
        if (fallback_w, fallback_h) != (width, height):
            fallback_rgb: RGBImage = np.asarray(
                cv2.resize(rgb, (fallback_w, fallback_h), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
        else:
            fallback_rgb = rgb.copy()
        if grayscale:
            g = np.asarray(
                cv2.cvtColor(fallback_rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8
            )
            fallback_rgb = np.repeat(g[:, :, np.newaxis], 3, axis=2)
        return MrcSegmentResult(
            mask=np.zeros((height, width), dtype=np.bool_),
            bg_rgb=fallback_rgb,
            fg_rgb=None,
            solid_ink_rgb=(0, 0, 0),
            is_photo_fallback=True,
        )

    # 5. Build halo-free downsampled background and 2-layer/3-layer foreground.
    layer_w, layer_h = _scaled_dimensions(width, height, mask_dpi, layer_dpi)
    bg_rgb = _build_halo_free_background(
        rgb,
        text_mask,
        photo_zones,
        bg_w=layer_w,
        bg_h=layer_h,
        grayscale=grayscale,
    )
    fg_rgb, solid_ink_rgb = _build_foreground_layer(
        rgb,
        text_mask,
        fg_w=layer_w,
        fg_h=layer_h,
        grayscale=grayscale,
    )
    return MrcSegmentResult(
        mask=text_mask,
        bg_rgb=bg_rgb,
        fg_rgb=fg_rgb,
        solid_ink_rgb=solid_ink_rgb,
        is_photo_fallback=False,
    )


def _encode_ccitt_g4_mask(mask: NDArray[np.bool_]) -> EncodedMask | None:
    """Encode ``mask`` (``True`` = ink) as a raw CCITT Group 4 bitstream via Pillow.

    Returns ``None`` if Pillow cannot emit a single-strip Group 4 TIFF stream.
    """
    height, width = mask.shape
    # In Pillow mode="1" + Group 4 TIFF (MinIsWhite), False (0) is black (ink)
    # and True (255) is white (transparent), matching PDF /BlackIs1 false +
    # /ImageMask true default /Decode [0 1].
    white_bg = ~mask
    img = Image.fromarray(white_bg)
    try:
        with io.BytesIO() as buf:
            img.save(
                buf,
                format="TIFF",
                compression="group4",
                tiffinfo={_TIFF_TAG_ROWS_PER_STRIP: height},
            )
            tiff_bytes = buf.getvalue()
    except Exception:  # noqa: BLE001
        return None
    finally:
        img.close()

    try:
        with Image.open(io.BytesIO(tiff_bytes)) as parsed:
            if not isinstance(parsed, TiffImagePlugin.TiffImageFile):
                return None
            offsets = parsed.tag_v2.get(_TIFF_TAG_STRIP_OFFSETS)
            counts = parsed.tag_v2.get(_TIFF_TAG_STRIP_BYTE_COUNTS)
            photometric = int(parsed.tag_v2.get(_TIFF_TAG_PHOTOMETRIC, 0))
            if offsets is None or counts is None:
                return None
            if isinstance(offsets, int):
                offset_list = [offsets]
            else:
                offset_list = [int(x) for x in offsets]
            if isinstance(counts, int):
                count_list = [counts]
            else:
                count_list = [int(x) for x in counts]
            if len(offset_list) != 1 or len(count_list) != 1:
                return None
            start = offset_list[0]
            length = count_list[0]
            if start < 0 or length <= 0 or start + length > len(tiff_bytes):
                return None
            g4_bytes = tiff_bytes[start : start + length]
    except Exception:  # noqa: BLE001
        return None

    # Pillow mode="1" saves TIFF Photometric=1 (MinIsBlack) where white=1 and
    # black=0, so PDF /BlackIs1 true matches Pillow's Group 4 polarity cleanly.
    black_is_1 = "true" if photometric == 1 else "false"
    parms = f"<< /K -1 /Columns {width} /Rows {height} /BlackIs1 {black_is_1} >>"
    return EncodedMask(
        data=g4_bytes,
        pdf_filter="/CCITTFaxDecode",
        width=width,
        height=height,
        decode_parms=parms,
    )


def _encode_flate_1bit_mask(mask: NDArray[np.bool_]) -> EncodedMask:
    """Encode ``mask`` (``True`` = ink) as zlib-compressed 1-bit packed rows."""
    height, width = mask.shape
    # Bit 0 = ink (painted), Bit 1 = transparent background (matches /Decode [0 1]).
    packed = np.packbits((~mask).astype(np.uint8), axis=1, bitorder="big")
    flate_bytes = zlib.compress(np.ascontiguousarray(packed).tobytes(), level=9)
    return EncodedMask(
        data=flate_bytes,
        pdf_filter="/FlateDecode",
        width=width,
        height=height,
        decode_parms="",
    )


def _encode_jbig2_mask(mask: NDArray[np.bool_]) -> EncodedMask | None:
    """Extension hook for optional external lossless JBIG2 encoding."""
    _ = mask
    return None


def encode_1bit_mask(mask: NDArray[np.bool_]) -> EncodedMask:
    """Encode a 1-bit foreground text mask using the smallest self-contained codec.

    Compares lossless CCITT Group 4 (``/CCITTFaxDecode``) against 1-bit zlib
    (``/FlateDecode``) and returns whichever stream is smaller.

    Args:
        mask: ``(H, W)`` boolean array where ``True`` marks foreground ink.

    Returns:
        Smallest :class:`EncodedMask` representation.
    """
    jbig2 = _encode_jbig2_mask(mask)
    if jbig2 is not None:
        return jbig2

    flate = _encode_flate_1bit_mask(mask)
    g4 = _encode_ccitt_g4_mask(mask)
    if g4 is not None and len(g4.data) < len(flate.data):
        return g4
    return flate


def encode_layer_smallest(
    rgb: RGBImage,
    *,
    jpeg_quality: int,
    jpx_db: int,
    grayscale: bool = False,
    universal_jpeg: bool = False,
) -> EncodedRasterLayer:
    """Encode a continuous-tone layer choosing the smallest valid PDF stream.

    Compares OpenJPEG ``/JPXDecode`` (when enabled and available) against
    optimized JPEG ``/DCTDecode`` and lossless ``/FlateDecode`` (for tiny flat
    backgrounds), returning the smallest payload.

    Args:
        rgb: Input ``(H, W, 3)`` ``uint8`` image.
        jpeg_quality: JPEG quality in ``[25, 95]``.
        jpx_db: OpenJPEG target PSNR in dB.
        grayscale: When ``True``, force 1-channel ``/DeviceGray``.
        universal_jpeg: When ``True``, skip ``/JPXDecode`` for legacy-viewer
            compatibility.

    Returns:
        :class:`EncodedRasterLayer` with the smallest encoded byte stream.
    """
    height, width = rgb.shape[:2]
    use_gray = grayscale or is_monochrome_image(rgb)
    if use_gray:
        gray = np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
        pil_img = Image.fromarray(gray, mode="L")
        raw_bytes = np.ascontiguousarray(gray).tobytes()
    else:
        pil_img = Image.fromarray(rgb, mode="RGB")
        raw_bytes = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()

    try:
        with io.BytesIO() as jpeg_buf:
            pil_img.save(
                jpeg_buf,
                format="JPEG",
                quality=max(25, min(95, jpeg_quality)),
                optimize=True,
            )
            best_data = jpeg_buf.getvalue()
            best_filter: RasterFilter = "/DCTDecode"

        if (
            not universal_jpeg
            and has_jpeg2000_support()
            and width >= 16
            and height >= 16
        ):
            # Guard low-variance smooth paper layers against OpenJPEG DC drift
            # at low dB targets (which can shift pure white 255 down to ~224).
            spatial_std = float(np.max(np.std(rgb.astype(np.float32), axis=(0, 1))))
            eff_jpx_db = max(38, jpx_db) if spatial_std < 10.0 else jpx_db
            try:
                with io.BytesIO() as jpx_buf:
                    pil_img.save(
                        jpx_buf,
                        format="JPEG2000",
                        quality_mode="dB",
                        quality_layers=[max(20, min(50, eff_jpx_db))],
                    )
                    jpx_data = jpx_buf.getvalue()
                if len(jpx_data) < len(best_data):
                    best_data = jpx_data
                    best_filter = "/JPXDecode"
            except Exception:  # noqa: BLE001
                pass

        # Tiny uniform backgrounds compress to ~30-150 bytes with zlib Flate.
        if width * height <= 64 * 64:
            flate_data = zlib.compress(raw_bytes, level=9)
            if len(flate_data) < len(best_data):
                best_data = flate_data
                best_filter = "/FlateDecode"
    finally:
        pil_img.close()

    return EncodedRasterLayer(
        data=best_data,
        pdf_filter=best_filter,
        width=width,
        height=height,
        is_grayscale=use_gray,
    )


def encode_mrc_page_layers(
    segmented: MrcSegmentResult,
    *,
    jpeg_quality: int,
    jpx_db: int,
    grayscale: bool = False,
    universal_jpeg: bool = False,
) -> EncodedMrcPage:
    """Encode a :class:`MrcSegmentResult` into PDF-ready MRC streams.

    Args:
        segmented: Output from :func:`segment_page_mrc`.
        jpeg_quality: JPEG quality for background/foreground layers.
        jpx_db: OpenJPEG target PSNR (dB) for background/foreground layers.
        grayscale: Whether grayscale output is requested.
        universal_jpeg: When ``True``, disallow JPEG2000 streams.

    Returns:
        :class:`EncodedMrcPage` containing all encoded streams and total bytes.
    """
    if segmented.is_photo_fallback:
        # Photo/cover pages deserve slightly higher quality than flat paper bg.
        bg_layer = encode_layer_smallest(
            segmented.bg_rgb,
            jpeg_quality=min(85, jpeg_quality + 12),
            jpx_db=min(38, jpx_db + 4),
            grayscale=grayscale,
            universal_jpeg=universal_jpeg,
        )
        return EncodedMrcPage(
            bg=bg_layer,
            fg=None,
            mask=None,
            solid_ink_rgb=segmented.solid_ink_rgb,
            is_photo_fallback=True,
            total_bytes=len(bg_layer.data),
        )

    bg_layer = encode_layer_smallest(
        segmented.bg_rgb,
        jpeg_quality=jpeg_quality,
        jpx_db=jpx_db,
        grayscale=grayscale,
        universal_jpeg=universal_jpeg,
    )
    mask_encoded = encode_1bit_mask(segmented.mask)
    fg_layer: EncodedRasterLayer | None = None
    total = len(bg_layer.data) + len(mask_encoded.data)

    if segmented.fg_rgb is not None:
        fg_layer = encode_layer_smallest(
            segmented.fg_rgb,
            jpeg_quality=min(85, jpeg_quality + 6),
            jpx_db=min(36, jpx_db + 2),
            grayscale=grayscale,
            universal_jpeg=universal_jpeg,
        )
        total += len(fg_layer.data)

    return EncodedMrcPage(
        bg=bg_layer,
        fg=fg_layer,
        mask=mask_encoded,
        solid_ink_rgb=segmented.solid_ink_rgb,
        is_photo_fallback=False,
        total_bytes=total,
    )


def _create_raster_xobject(
    doc: pymupdf.Document,
    layer: EncodedRasterLayer,
    *,
    mask_xref: int | None = None,
) -> int:
    """Create a PDF Image XObject for ``layer`` and return its xref."""
    xref = int(doc.get_new_xref())
    cs = "/DeviceGray" if layer.is_grayscale else "/DeviceRGB"
    mask_entry = f" /Mask {mask_xref} 0 R" if mask_xref is not None else ""
    obj_def = (
        "<< /Type /XObject /Subtype /Image"
        f" /Width {layer.width} /Height {layer.height}"
        f" /ColorSpace {cs} /BitsPerComponent 8{mask_entry} >>"
    )
    doc.update_object(xref, obj_def)
    doc.update_stream(xref, layer.data, compress=False)
    doc.xref_set_key(xref, "Filter", layer.pdf_filter)
    return xref


def _create_mask_xobject(doc: pymupdf.Document, mask: EncodedMask) -> int:
    """Create a 1-bit PDF ``/ImageMask true`` XObject and return its xref."""
    xref = int(doc.get_new_xref())
    obj_def = (
        "<< /Type /XObject /Subtype /Image /ImageMask true"
        f" /Width {mask.width} /Height {mask.height}"
        " /BitsPerComponent 1 /Decode [0 1] >>"
    )
    doc.update_object(xref, obj_def)
    doc.update_stream(xref, mask.data, compress=False)
    doc.xref_set_key(xref, "Filter", mask.pdf_filter)
    if mask.decode_parms:
        doc.xref_set_key(xref, "DecodeParms", mask.decode_parms)
    return xref


def write_mrc_page_to_pdf(
    out_doc: pymupdf.Document,
    encoded: EncodedMrcPage,
    *,
    mediabox_width: float,
    mediabox_height: float,
    rotation: int = 0,
) -> pymupdf.Page:
    """Append a new page to ``out_doc`` containing the encoded MRC XObject layers.

    Args:
        out_doc: Destination PyMuPDF document.
        encoded: Encoded MRC layers (in unrotated mediabox orientation).
        mediabox_width: Page mediabox width in PDF points.
        mediabox_height: Page mediabox height in PDF points.
        rotation: Original page rotation in degrees (``0``, ``90``, ``180``, ``270``).

    Returns:
        The newly created ``pymupdf.Page`` with rotation applied.
    """
    page = out_doc.new_page(width=mediabox_width, height=mediabox_height)
    bg_xref = _create_raster_xobject(out_doc, encoded.bg)
    xobj_entries: list[str] = [f"/ImBg {bg_xref} 0 R"]

    w_str = f"{mediabox_width:.4f}"
    h_str = f"{mediabox_height:.4f}"
    cmds: list[str] = [f"q {w_str} 0 0 {h_str} 0 0 cm /ImBg Do Q"]

    if not encoded.is_photo_fallback and encoded.mask is not None:
        mask_xref = _create_mask_xobject(out_doc, encoded.mask)
        if encoded.fg is not None:
            fg_xref = _create_raster_xobject(out_doc, encoded.fg, mask_xref=mask_xref)
            xobj_entries.append(f"/ImFg {fg_xref} 0 R")
            cmds.append(f"q {w_str} 0 0 {h_str} 0 0 cm /ImFg Do Q")
        else:
            xobj_entries.append(f"/ImMask {mask_xref} 0 R")
            r, g, b = encoded.solid_ink_rgb
            if r == g == b:
                color_cmd = f"{r / 255.0:.4f} g"
            else:
                color_cmd = f"{r / 255.0:.4f} {g / 255.0:.4f} {b / 255.0:.4f} rg"
            cmds.append(f"q {color_cmd} {w_str} 0 0 {h_str} 0 0 cm /ImMask Do Q")

    out_doc.xref_set_key(
        page.xref,
        "Resources",
        f"<< /XObject << {' '.join(xobj_entries)} >> >>",
    )
    content_xref = int(out_doc.get_new_xref())
    out_doc.update_object(content_xref, "<< >>")
    out_doc.update_stream(content_xref, ("\n".join(cmds) + "\n").encode("ascii"))
    out_doc.xref_set_key(page.xref, "Contents", f"{content_xref} 0 R")

    norm_rot = rotation % 360
    if norm_rot:
        page.set_rotation(norm_rot)
    return page


def render_mask_overlay(base_rgb: RGBImage, mask: NDArray[np.bool_]) -> RGBImage:
    """Blend a vivid semi-transparent crimson highlight over 1-bit MRC text pixels.

    Args:
        base_rgb: Base ``(H, W, 3)`` ``uint8`` preview image.
        mask: ``(Hm, Wm)`` boolean text mask (resized to match ``base_rgb`` if needed).

    Returns:
        Preview ``(H, W, 3)`` ``uint8`` RGB image highlighting foreground mask pixels.
    """
    h, w = base_rgb.shape[:2]
    if mask.shape != (h, w):
        resized = cv2.resize(
            mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
        mask_aligned = resized > 0
    else:
        mask_aligned = mask

    if not np.any(mask_aligned):
        return base_rgb.copy()

    out = base_rgb.copy()
    overlay_color = np.array([220, 30, 85], dtype=np.float32)
    alpha = np.float32(0.55)
    blended = (
        out[mask_aligned].astype(np.float32) * (np.float32(1.0) - alpha)
        + overlay_color * alpha
    )
    out[mask_aligned] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    return out
