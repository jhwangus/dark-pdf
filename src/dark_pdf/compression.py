"""Page image compression, monochrome detection, and quantization helpers."""

from __future__ import annotations

import io
import zlib
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, features

from dark_pdf.enhancer import RGBImage

CompressionMode = Literal["match", "high", "balanced", "compact", "gray4", "bw1"]

COMPRESSION_LABELS: dict[CompressionMode, str] = {
    "match": "Match Original Size",
    "high": "High Quality (JPEG 88)",
    "balanced": "Balanced (JPEG 75)",
    "compact": "Compact (JPEG 65)",
    "gray4": "Crisp Gray Text (4-level PNG)",
    "bw1": "Text / Book B&W (1-bit)",
}

_JPEG_QUALITY_BY_MODE: dict[str, int] = {
    "high": 88,
    "balanced": 75,
    "compact": 65,
}
_MATCH_MIN_QUALITY = 50
_MATCH_MAX_QUALITY = 88
_MATCH_FALLBACK_QUALITY = 75
_COLOR_FALLBACK_QUALITY = 75
_MONO_CHROMA_THRESHOLD = 12.0
_BW1_THRESHOLD = 175

_GRAY4_INDEX_LUT: NDArray[np.uint8] = np.empty(256, dtype=np.uint8)
_GRAY4_INDEX_LUT[:64] = 0
_GRAY4_INDEX_LUT[64:149] = 1
_GRAY4_INDEX_LUT[149:216] = 2
_GRAY4_INDEX_LUT[216:] = 3

_GRAY4_VALUE_LUT: NDArray[np.uint8] = np.empty(256, dtype=np.uint8)
_GRAY4_VALUE_LUT[:64] = 0
_GRAY4_VALUE_LUT[64:149] = 85
_GRAY4_VALUE_LUT[149:216] = 170
_GRAY4_VALUE_LUT[216:] = 255

_GRAY4_PALETTE: list[int] = [0, 0, 0, 85, 85, 85, 170, 170, 170, 255, 255, 255]


def is_monochrome_image(rgb: RGBImage) -> bool:
    """Return ``True`` if ``rgb`` contains negligible color saturation.

    Samples a strided grid and checks whether the 99.5th-percentile RGB channel
    spread (``max - min``) stays below ``12``, so black-and-white book scans
    register as monochrome while pages with even small colored highlights or
    figures register as color.

    Args:
        rgb: Input ``(H, W, 3)`` ``uint8`` RGB image.

    Returns:
        ``True`` if the image is effectively monochrome, ``False`` otherwise.
    """
    sample = rgb[::4, ::4] if rgb.shape[0] >= 16 and rgb.shape[1] >= 16 else rgb
    spread = np.max(sample, axis=2).astype(np.int16) - np.min(sample, axis=2).astype(
        np.int16
    )
    return float(np.percentile(spread, 99.5)) < _MONO_CHROMA_THRESHOLD


def _luminance_u8(rgb: RGBImage) -> NDArray[np.uint8]:
    """Convert an RGB ``uint8`` image to single-channel grayscale ``uint8``."""
    return np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)


def apply_quantization_preview(
    rgb: RGBImage,
    mode: CompressionMode,
    *,
    grayscale: bool = False,
) -> RGBImage:
    """Apply visible ``gray4`` or ``bw1`` quantization for interactive preview.

    When ``grayscale`` is ``False`` and the page genuinely contains color, the
    color image is preserved untouched (matching export behavior).

    Args:
        rgb: Enhanced ``(H, W, 3)`` ``uint8`` RGB image.
        mode: Active compression mode.
        grayscale: Whether manual Grayscale Mode is enabled.

    Returns:
        Preview ``(H, W, 3)`` ``uint8`` RGB image reflecting quantization.
    """
    if mode not in ("gray4", "bw1"):
        return rgb

    if not grayscale and not is_monochrome_image(rgb):
        return rgb

    gray = _luminance_u8(rgb)
    if mode == "bw1":
        quantized = np.where(gray >= _BW1_THRESHOLD, np.uint8(255), np.uint8(0))
    else:
        quantized = _GRAY4_VALUE_LUT[gray]

    return np.repeat(quantized[:, :, np.newaxis], 3, axis=2)


def _save_jpeg(image: Image.Image, quality: int) -> bytes:
    """Encode a Pillow image as optimized JPEG at ``quality``."""
    with io.BytesIO() as buf:
        image.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


def _save_png(image: Image.Image, *, optimize: bool = False) -> bytes:
    """Encode a Pillow image as PNG."""
    with io.BytesIO() as buf:
        image.save(buf, format="PNG", optimize=optimize)
        return buf.getvalue()


def _encode_jpeg_or_smaller_png(image: Image.Image, quality: int) -> bytes:
    """Return JPEG at ``quality``, falling back to lossless PNG only if smaller."""
    jpeg_bytes = _save_jpeg(image, quality)
    png_bytes = _save_png(image)
    return png_bytes if len(png_bytes) < len(jpeg_bytes) else jpeg_bytes


def _encode_match_jpeg_only(image: Image.Image, target_bytes: int) -> bytes:
    """Select the highest JPEG quality in ``[50, 88]`` fitting ``target_bytes``."""
    high_bytes = _save_jpeg(image, _MATCH_MAX_QUALITY)
    if len(high_bytes) <= target_bytes:
        return high_bytes

    low_bytes = _save_jpeg(image, _MATCH_MIN_QUALITY)
    if len(low_bytes) >= target_bytes:
        return low_bytes

    lo = _MATCH_MIN_QUALITY
    hi = _MATCH_MAX_QUALITY
    best_bytes = low_bytes
    for _ in range(4):
        if hi - lo <= 2:
            break
        mid = (lo + hi) // 2
        mid_bytes = _save_jpeg(image, mid)
        if len(mid_bytes) <= target_bytes:
            best_bytes = mid_bytes
            lo = mid
        else:
            hi = mid

    return best_bytes


def _encode_match_target(image: Image.Image, target_bytes: int) -> bytes:
    """Select the highest JPEG quality in ``[50, 88]`` fitting ``target_bytes``."""
    best_jpeg = _encode_match_jpeg_only(image, target_bytes)
    png_bytes = _save_png(image)
    return png_bytes if len(png_bytes) < len(best_jpeg) else best_jpeg


def encode_jpeg_layer(
    rgb: RGBImage,
    *,
    mode: CompressionMode = "match",
    grayscale: bool = False,
    auto_grayscale: bool = True,
    target_bytes: int | None = None,
) -> tuple[bytes, bool]:
    """Encode an MRC image layer strictly as JPEG for direct ``/DCTDecode`` update.

    Args:
        rgb: Enhanced ``(H, W, 3)`` ``uint8`` RGB layer pixels.
        mode: Compression strategy (``match``, ``high``, ``balanced``, or ``compact``).
        grayscale: Whether manual Grayscale Mode is enabled.
        auto_grayscale: When ``True``, encode monochrome layers as 1-channel gray.
        target_bytes: Optional original layer byte budget used by ``match`` mode.

    Returns:
        Tuple of ``(jpeg_bytes, is_grayscale)``.
    """
    is_mono = grayscale or is_monochrome_image(rgb)
    use_gray = grayscale or (auto_grayscale and is_mono)

    image = (
        Image.fromarray(_luminance_u8(rgb), mode="L")
        if use_gray
        else Image.fromarray(rgb, mode="RGB")
    )
    try:
        if mode == "match":
            if target_bytes is not None and target_bytes > 0:
                return _encode_match_jpeg_only(image, target_bytes), use_gray
            return _save_jpeg(image, _MATCH_FALLBACK_QUALITY), use_gray

        quality = _JPEG_QUALITY_BY_MODE.get(mode, _MATCH_FALLBACK_QUALITY)
        return _save_jpeg(image, quality), use_gray
    finally:
        image.close()


_JPX_SIZE_FACTOR_BY_MODE: dict[str, float] = {
    "match": 1.00,
    "high": 1.40,
    "balanced": 0.85,
    "compact": 0.60,
}
_JPX_DB_BY_MODE: dict[str, int] = {
    "match": 34,
    "high": 40,
    "balanced": 34,
    "compact": 30,
}
_JPX_MIN_TARGET_BYTES = 1536


def has_jpeg2000_support() -> bool:
    """Return ``True`` if Pillow was built with OpenJPEG (JPEG2000) support."""
    return bool(features.check("jpg_2000"))


def encode_jpx_layer(
    rgb: RGBImage,
    *,
    mode: CompressionMode = "match",
    grayscale: bool = False,
    auto_grayscale: bool = True,
    target_bytes: int | None = None,
) -> tuple[bytes, bool]:
    """Encode an MRC image layer as JPEG2000 (``/JPXDecode``) via OpenJPEG.

    Args:
        rgb: Enhanced ``(H, W, 3)`` ``uint8`` RGB layer pixels.
        mode: Compression strategy (``match``, ``high``, ``balanced``, or ``compact``).
        grayscale: Whether manual Grayscale Mode is enabled.
        auto_grayscale: When ``True``, encode monochrome layers as 1-channel gray.
        target_bytes: Optional original layer byte size used to compute target
            OpenJPEG compression ratio.

    Returns:
        Tuple of ``(jpx_bytes, is_grayscale)``.
    """
    is_mono = grayscale or is_monochrome_image(rgb)
    use_gray = grayscale or (auto_grayscale and is_mono)

    height, width = rgb.shape[:2]
    channels = 1 if use_gray else 3
    image = (
        Image.fromarray(_luminance_u8(rgb), mode="L")
        if use_gray
        else Image.fromarray(rgb, mode="RGB")
    )
    try:
        with io.BytesIO() as buf:
            if target_bytes is not None and target_bytes > 0:
                factor = _JPX_SIZE_FACTOR_BY_MODE.get(mode, 1.0)
                desired = max(_JPX_MIN_TARGET_BYTES, int(round(target_bytes * factor)))
                uncomp_bytes = width * height * channels
                rate = max(5, int(round(uncomp_bytes / float(desired))))
                image.save(
                    buf,
                    format="JPEG2000",
                    quality_mode="rates",
                    quality_layers=[rate],
                )
            else:
                db = _JPX_DB_BY_MODE.get(mode, 34)
                image.save(
                    buf,
                    format="JPEG2000",
                    quality_mode="dB",
                    quality_layers=[db],
                )
            return buf.getvalue(), use_gray
    finally:
        image.close()


def encode_mrc_layer(
    rgb: RGBImage,
    *,
    orig_filter: str = "",
    mode: CompressionMode = "match",
    grayscale: bool = False,
    auto_grayscale: bool = True,
    target_bytes: int | None = None,
) -> tuple[bytes, str, bool]:
    """Encode an MRC image layer while preserving its original PDF codec where best.

    - ``/JPXDecode`` layers re-encode as ``/JPXDecode`` when OpenJPEG is available.
    - ``/FlateDecode`` layers re-encode as zlib-compressed raw bytes when smaller
      than JPEG, otherwise ``/DCTDecode``.
    - All other layers encode as ``/DCTDecode`` (JPEG).

    Args:
        rgb: Enhanced ``(H, W, 3)`` ``uint8`` RGB layer pixels.
        orig_filter: Original PDF ``/Filter`` dictionary value string.
        mode: Compression strategy (``match``, ``high``, ``balanced``, or ``compact``).
        grayscale: Whether manual Grayscale Mode is enabled.
        auto_grayscale: When ``True``, encode monochrome layers as 1-channel gray.
        target_bytes: Optional original layer byte length.

    Returns:
        Tuple of ``(stream_bytes, pdf_filter_name, is_grayscale)``.
    """
    if "/JPXDecode" in orig_filter and has_jpeg2000_support():
        jpx_bytes, is_gray = encode_jpx_layer(
            rgb,
            mode=mode,
            grayscale=grayscale,
            auto_grayscale=auto_grayscale,
            target_bytes=target_bytes,
        )
        return jpx_bytes, "/JPXDecode", is_gray

    jpeg_bytes, is_gray = encode_jpeg_layer(
        rgb,
        mode=mode,
        grayscale=grayscale,
        auto_grayscale=auto_grayscale,
        target_bytes=target_bytes if mode == "match" else None,
    )

    if "/FlateDecode" in orig_filter:
        raw_pixels = (
            _luminance_u8(rgb).tobytes()
            if is_gray
            else np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
        )
        flate_bytes = zlib.compress(raw_pixels, level=6)
        if len(flate_bytes) < len(jpeg_bytes):
            return flate_bytes, "/FlateDecode", is_gray

    return jpeg_bytes, "/DCTDecode", is_gray


def encode_mrc_gray_layer(
    gray: NDArray[np.uint8],
    *,
    orig_filter: str = "",
    mode: CompressionMode = "match",
    target_bytes: int | None = None,
) -> tuple[bytes, str]:
    """Encode a 1-channel ``uint8`` grayscale MRC layer preserving its PDF codec.

    Avoids intermediate 3-channel RGB allocations on high-resolution MRC layers.

    Args:
        gray: Enhanced ``(H, W)`` ``uint8`` grayscale array.
        orig_filter: Original PDF ``/Filter`` dictionary value string.
        mode: Compression strategy (``match``, ``high``, ``balanced``, or ``compact``).
        target_bytes: Optional original layer byte length.

    Returns:
        Tuple of ``(stream_bytes, pdf_filter_name)``.
    """
    height, width = gray.shape
    image = Image.fromarray(gray, mode="L")
    try:
        if "/JPXDecode" in orig_filter and has_jpeg2000_support():
            with io.BytesIO() as buf:
                if target_bytes is not None and target_bytes > 0:
                    factor = _JPX_SIZE_FACTOR_BY_MODE.get(mode, 1.0)
                    desired = max(
                        _JPX_MIN_TARGET_BYTES, int(round(target_bytes * factor))
                    )
                    rate = max(5, int(round((width * height) / float(desired))))
                    image.save(
                        buf,
                        format="JPEG2000",
                        quality_mode="rates",
                        quality_layers=[rate],
                    )
                else:
                    db = _JPX_DB_BY_MODE.get(mode, 34)
                    image.save(
                        buf,
                        format="JPEG2000",
                        quality_mode="dB",
                        quality_layers=[db],
                    )
                return buf.getvalue(), "/JPXDecode"

        if mode == "match" and target_bytes is not None and target_bytes > 0:
            jpeg_bytes = _encode_match_jpeg_only(image, target_bytes)
        else:
            quality = _JPEG_QUALITY_BY_MODE.get(mode, _MATCH_FALLBACK_QUALITY)
            jpeg_bytes = _save_jpeg(image, quality)
    finally:
        image.close()

    if "/FlateDecode" in orig_filter:
        flate_bytes = zlib.compress(np.ascontiguousarray(gray).tobytes(), level=6)
        if len(flate_bytes) < len(jpeg_bytes):
            return flate_bytes, "/FlateDecode"

    return jpeg_bytes, "/DCTDecode"


def encode_page_image(
    rgb: RGBImage,
    *,
    mode: CompressionMode = "match",
    grayscale: bool = False,
    auto_grayscale: bool = True,
    target_bytes: int | None = None,
) -> bytes:
    """Encode an enhanced RGB page according to ``mode`` and grayscale rules.

    Args:
        rgb: Enhanced ``(H, W, 3)`` ``uint8`` RGB array.
        mode: Compression strategy (``match``, ``high``, ``balanced``,
            ``compact``, ``gray4``, or ``bw1``).
        grayscale: Whether manual Grayscale Mode is enabled.
        auto_grayscale: When ``True``, encode monochrome pages as 1-channel
            grayscale even when ``grayscale`` is ``False``.
        target_bytes: Optional source page byte budget used by ``match`` mode.

    Returns:
        Encoded image bytes ready for PDF embedding.
    """
    is_mono = grayscale or is_monochrome_image(rgb)
    use_gray = grayscale or (auto_grayscale and is_mono)

    if mode == "bw1" and is_mono:
        gray = _luminance_u8(rgb)
        mask = gray >= _BW1_THRESHOLD
        img_1bit = Image.fromarray(mask)
        try:
            return _save_png(img_1bit, optimize=True)
        finally:
            img_1bit.close()

    if mode == "gray4" and is_mono:
        gray = _luminance_u8(rgb)
        indices = _GRAY4_INDEX_LUT[gray]
        img_pal = Image.fromarray(indices, mode="P")
        try:
            img_pal.putpalette(_GRAY4_PALETTE)
            return _save_png(img_pal, optimize=True)
        finally:
            img_pal.close()

    image = (
        Image.fromarray(_luminance_u8(rgb), mode="L")
        if use_gray
        else Image.fromarray(rgb, mode="RGB")
    )
    try:
        if mode in ("bw1", "gray4"):
            # Truly colored page with Grayscale Mode OFF: preserve color at Q75.
            return _encode_jpeg_or_smaller_png(image, _COLOR_FALLBACK_QUALITY)

        if mode == "match":
            if target_bytes is not None and target_bytes > 0:
                return _encode_match_target(image, target_bytes)
            return _encode_jpeg_or_smaller_png(image, _MATCH_FALLBACK_QUALITY)

        quality = _JPEG_QUALITY_BY_MODE[mode]
        return _encode_jpeg_or_smaller_png(image, quality)
    finally:
        image.close()


def estimate_export_page_bytes(
    preview_rgb: RGBImage,
    *,
    preview_dpi: int,
    target_export_dpi: int,
    mode: CompressionMode,
    grayscale: bool,
    auto_grayscale: bool,
    original_page_bytes: int | None,
) -> tuple[int, bool]:
    """Estimate exported byte size for a page from its rendered preview.

    Args:
        preview_rgb: Enhanced preview image rendered at ``preview_dpi``.
        preview_dpi: Effective DPI of ``preview_rgb``.
        target_export_dpi: Concrete DPI that will be used on export.
        mode: Active compression mode.
        grayscale: Whether manual Grayscale Mode is enabled.
        auto_grayscale: Whether monochrome auto-grayscale is enabled.
        original_page_bytes: Source page's embedded raster byte size, if any.

    Returns:
        Tuple of ``(estimated_bytes, is_approximate)``.
    """
    ratio = max(1.0, float(target_export_dpi) / max(1.0, float(preview_dpi)))
    is_approximate = ratio > 1.01
    exponent = 1.35 if mode in ("bw1", "gray4") else 1.60
    scale_factor = ratio**exponent

    scaled_target: int | None = None
    if original_page_bytes is not None and original_page_bytes > 0:
        scaled_target = max(1024, int(round(original_page_bytes / scale_factor)))

    encoded = encode_page_image(
        preview_rgb,
        mode=mode,
        grayscale=grayscale,
        auto_grayscale=auto_grayscale,
        target_bytes=scaled_target,
    )
    estimated = int(round(len(encoded) * scale_factor))
    return estimated, is_approximate
