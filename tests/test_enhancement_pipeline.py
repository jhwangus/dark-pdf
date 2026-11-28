"""End-to-end tests for the core PDF enhancement pipeline and CLI."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from numpy.typing import NDArray
from PIL import Image

from dark_pdf.cli import main
from dark_pdf.enhancer import PRESET_LABELS, PRESETS, EnhancementConfig, get_preset
from dark_pdf.pipeline import ExportOptions, enhance_pdf


def _create_low_contrast_pdf(path: Path) -> Path:
    """Generate a synthetic low-contrast PDF with gray paper, faint ink, and color.

    Layout on a 400x400 pt page:
    - Entire background: dull gray RGB(200, 200, 200)
    - Top band (y=40..120): dark-gray ink block RGB(110, 110, 110) simulating faint text
    - Middle band (y=160..240): pure gray background region for measurement
    - Bottom band (y=280..360): saturated blue rectangle RGB(30, 80, 220)
    """
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)

    gray_bg = (200 / 255, 200 / 255, 200 / 255)
    faint_ink = (110 / 255, 110 / 255, 110 / 255)
    blue_accent = (30 / 255, 80 / 255, 220 / 255)

    page.draw_rect(pymupdf.Rect(0, 0, 400, 400), color=gray_bg, fill=gray_bg)
    page.draw_rect(pymupdf.Rect(40, 40, 360, 120), color=faint_ink, fill=faint_ink)
    page.draw_rect(pymupdf.Rect(40, 280, 360, 360), color=blue_accent, fill=blue_accent)

    doc.save(path)
    doc.close()
    return path


def _render_pdf_page(
    path: Path, page_index: int = 0, dpi: int = 100
) -> NDArray[np.uint8]:
    """Render a PDF page to an RGB uint8 numpy array."""
    with pymupdf.open(path) as doc:
        pix = doc[page_index].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )


def _mean_luminance(rgb_patch: NDArray[np.uint8]) -> float:
    """Compute mean perceptual luminance (Rec. 709) of an RGB patch."""
    arr = rgb_patch.astype(np.float64)
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return float(np.mean(lum))


def _mean_chroma(rgb_patch: NDArray[np.uint8]) -> float:
    """Compute mean RGB channel spread (max - min) as a color-saturation proxy."""
    arr = rgb_patch.astype(np.float64)
    return float(np.mean(np.max(arr, axis=2) - np.min(arr, axis=2)))


def _crop_region(
    img: NDArray[np.uint8],
    x0_frac: float,
    y0_frac: float,
    x1_frac: float,
    y1_frac: float,
) -> NDArray[np.uint8]:
    """Crop a fractional bounding box from an image."""
    h, w, _ = img.shape
    return img[int(h * y0_frac) : int(h * y1_frac), int(w * x0_frac) : int(w * x1_frac)]


def test_enhance_pdf_lightens_background_darkens_text_preserves_color(
    tmp_path: Path,
) -> None:
    src = _create_low_contrast_pdf(tmp_path / "scan.pdf")
    dst = tmp_path / "scan_enhanced.pdf"

    options = ExportOptions(
        dpi=150,
        enhancement=EnhancementConfig(page_lightness=0.5, text_darkness=0.5),
    )
    saved = enhance_pdf(src, dst, options)

    assert saved == dst.resolve()
    assert dst.is_file()

    orig = _render_pdf_page(src)
    enhanced = _render_pdf_page(dst)

    orig_bg = _crop_region(orig, 0.2, 0.45, 0.8, 0.55)
    enh_bg = _crop_region(enhanced, 0.2, 0.45, 0.8, 0.55)

    orig_ink = _crop_region(orig, 0.2, 0.15, 0.8, 0.25)
    enh_ink = _crop_region(enhanced, 0.2, 0.15, 0.8, 0.25)

    orig_color = _crop_region(orig, 0.2, 0.75, 0.8, 0.85)
    enh_color = _crop_region(enhanced, 0.2, 0.75, 0.8, 0.85)

    assert _mean_luminance(enh_bg) > _mean_luminance(orig_bg) + 30.0
    assert _mean_luminance(enh_ink) < _mean_luminance(orig_ink) - 20.0
    assert _mean_chroma(enh_color) > 100.0
    assert _mean_chroma(orig_color) > 100.0


def test_enhance_pdf_identity_config_preserves_appearance(tmp_path: Path) -> None:
    src = _create_low_contrast_pdf(tmp_path / "identity.pdf")
    dst = tmp_path / "identity_out.pdf"

    options = ExportOptions(
        dpi=100,
        enhancement=EnhancementConfig(page_lightness=0.0, text_darkness=0.0),
    )
    enhance_pdf(src, dst, options)

    orig = _render_pdf_page(src, dpi=100)
    enhanced = _render_pdf_page(dst, dpi=100)

    mean_abs_diff = float(
        np.mean(np.abs(orig.astype(np.float64) - enhanced.astype(np.float64)))
    )
    assert mean_abs_diff < 2.0


def test_enhance_pdf_never_modifies_original_and_rejects_in_place(
    tmp_path: Path,
) -> None:
    src = _create_low_contrast_pdf(tmp_path / "original.pdf")
    before_hash = hashlib.sha256(src.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="different from input path"):
        enhance_pdf(src, src)

    dst = tmp_path / "out.pdf"
    enhance_pdf(src, dst)
    after_hash = hashlib.sha256(src.read_bytes()).hexdigest()
    assert before_hash == after_hash


def test_enhance_pdf_cleans_up_temp_file_on_corrupt_input(tmp_path: Path) -> None:
    corrupt = tmp_path / "broken.pdf"
    corrupt.write_bytes(b"not a valid pdf file")
    out_dir = tmp_path / "out"
    dst = out_dir / "broken_enhanced.pdf"

    with pytest.raises(pymupdf.FileDataError):
        enhance_pdf(corrupt, dst)

    assert not dst.exists()
    leftovers = list(out_dir.glob("*.tmp.pdf"))
    assert leftovers == []


def test_cli_enhances_pdf_with_custom_options(tmp_path: Path) -> None:
    src = _create_low_contrast_pdf(tmp_path / "cli_input.pdf")
    dst = tmp_path / "cli_output.pdf"

    exit_code = main(
        [
            str(src),
            "-o",
            str(dst),
            "--lightness",
            "0.5",
            "--darkness",
            "0.5",
            "--dpi",
            "150",
        ]
    )

    assert exit_code == 0
    assert dst.is_file()

    orig_bg = _crop_region(_render_pdf_page(src), 0.2, 0.45, 0.8, 0.55)
    enh_bg = _crop_region(_render_pdf_page(dst), 0.2, 0.45, 0.8, 0.55)
    assert _mean_luminance(enh_bg) > _mean_luminance(orig_bg) + 30.0


def test_cli_default_output_and_error_handling(tmp_path: Path) -> None:
    src = _create_low_contrast_pdf(tmp_path / "doc.pdf")
    expected_default = tmp_path / "doc_enhanced.pdf"

    assert main([str(src)]) == 0
    assert expected_default.is_file()

    missing = tmp_path / "missing.pdf"
    assert main([str(missing)]) != 0


def test_validation_rejects_out_of_range_parameters() -> None:
    with pytest.raises(ValueError, match="page_lightness"):
        EnhancementConfig(page_lightness=1.5)
    with pytest.raises(ValueError, match="text_darkness"):
        EnhancementConfig(text_darkness=-0.1)
    with pytest.raises(ValueError, match="shadow_strength"):
        EnhancementConfig(shadow_strength=1.2)
    with pytest.raises(ValueError, match="dpi"):
        ExportOptions(dpi=0)
    with pytest.raises(ValueError, match="Unknown preset"):
        get_preset("nonexistent-preset")


def _create_shadowed_pdf(path: Path) -> Path:
    """Generate a synthetic PDF with an uneven left-to-right gutter shadow.

    Left side background is dark (~120) and smoothly brightens to ~235 on the right.
    Thin dark ink bars (height 6 px) are placed on both the shadowed left and bright
    right sides to simulate real printed text strokes.
    """
    size = 400
    gradient = np.linspace(120, 235, size, dtype=np.float32)
    bg = np.tile(gradient[np.newaxis, :], (size, 1))
    img = np.repeat(bg[:, :, np.newaxis], 3, axis=2)

    # Thin ink strokes (~40% of local paper brightness) in top and bottom regions.
    for row_start in (70, 86, 102):
        img[row_start : row_start + 5, 30:130, :] *= 0.35
        img[row_start : row_start + 5, 270:370, :] *= 0.35

    rgb = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")

    doc = pymupdf.open()
    page = doc.new_page(width=400, height=400)
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(path)
    doc.close()
    return path


def test_shadow_flattening_reduces_background_variance_and_keeps_text_dark(
    tmp_path: Path,
) -> None:
    src = _create_shadowed_pdf(tmp_path / "shadowed.pdf")
    dst_global = tmp_path / "global_only.pdf"
    dst_flat = tmp_path / "flattened.pdf"

    enhance_pdf(
        src,
        dst_global,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.35,
                text_darkness=0.35,
                flatten_shadows=False,
            ),
        ),
    )
    enhance_pdf(
        src,
        dst_flat,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.35,
                text_darkness=0.35,
                flatten_shadows=True,
                shadow_strength=0.90,
            ),
        ),
    )

    global_img = _render_pdf_page(dst_global, dpi=100)
    flat_img = _render_pdf_page(dst_flat, dpi=100)

    # Open paper band across the full width (y=50%..85%).
    global_bg = _crop_region(global_img, 0.05, 0.50, 0.95, 0.85).astype(np.float64)
    flat_bg = _crop_region(flat_img, 0.05, 0.50, 0.95, 0.85).astype(np.float64)

    assert float(np.std(flat_bg)) < float(np.std(global_bg)) * 0.4

    # Both left (previously shadowed) and right ink strokes stay clearly darker than bg.
    flat_bg_lum = _mean_luminance(_crop_region(flat_img, 0.05, 0.50, 0.95, 0.85))
    left_ink_patch = _crop_region(flat_img, 0.08, 0.17, 0.32, 0.27)
    right_ink_patch = _crop_region(flat_img, 0.68, 0.17, 0.92, 0.27)

    assert float(np.min(left_ink_patch)) < flat_bg_lum - 100.0
    assert float(np.min(right_ink_patch)) < flat_bg_lum - 100.0


def test_shadow_strength_scales_smoothly_and_disabled_toggle_is_noop(
    tmp_path: Path,
) -> None:
    src = _create_shadowed_pdf(tmp_path / "shadow_scale.pdf")
    dst_weak = tmp_path / "weak.pdf"
    dst_strong = tmp_path / "strong.pdf"
    dst_off_a = tmp_path / "off_a.pdf"
    dst_off_b = tmp_path / "off_b.pdf"

    enhance_pdf(
        src,
        dst_weak,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.2,
                text_darkness=0.2,
                flatten_shadows=True,
                shadow_strength=0.25,
            ),
        ),
    )
    enhance_pdf(
        src,
        dst_strong,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.2,
                text_darkness=0.2,
                flatten_shadows=True,
                shadow_strength=0.90,
            ),
        ),
    )

    weak_img = _render_pdf_page(dst_weak, dpi=100)
    strong_img = _render_pdf_page(dst_strong, dpi=100)

    weak_gap = _mean_luminance(
        _crop_region(weak_img, 0.80, 0.55, 0.95, 0.85)
    ) - _mean_luminance(_crop_region(weak_img, 0.05, 0.55, 0.20, 0.85))
    strong_gap = _mean_luminance(
        _crop_region(strong_img, 0.80, 0.55, 0.95, 0.85)
    ) - _mean_luminance(_crop_region(strong_img, 0.05, 0.55, 0.20, 0.85))

    assert strong_gap < weak_gap * 0.5

    # Disabled toggle ignores shadow_strength completely.
    enhance_pdf(
        src,
        dst_off_a,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.35,
                text_darkness=0.35,
                flatten_shadows=False,
                shadow_strength=0.0,
            ),
        ),
    )
    enhance_pdf(
        src,
        dst_off_b,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.35,
                text_darkness=0.35,
                flatten_shadows=False,
                shadow_strength=1.0,
            ),
        ),
    )
    assert np.array_equal(
        _render_pdf_page(dst_off_a, dpi=100),
        _render_pdf_page(dst_off_b, dpi=100),
    )


def test_grayscale_mode_desaturates_while_color_mode_preserves_chroma(
    tmp_path: Path,
) -> None:
    src = _create_low_contrast_pdf(tmp_path / "colored.pdf")
    dst_color = tmp_path / "out_color.pdf"
    dst_gray = tmp_path / "out_gray.pdf"
    dst_gray_noop = tmp_path / "out_gray_noop.pdf"

    enhance_pdf(
        src,
        dst_color,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.4, text_darkness=0.4, grayscale=False
            ),
        ),
    )
    enhance_pdf(
        src,
        dst_gray,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.4, text_darkness=0.4, grayscale=True
            ),
        ),
    )
    enhance_pdf(
        src,
        dst_gray_noop,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(
                page_lightness=0.0, text_darkness=0.0, grayscale=True
            ),
        ),
    )

    color_patch = _crop_region(_render_pdf_page(dst_color), 0.2, 0.75, 0.8, 0.85)
    gray_patch = _crop_region(_render_pdf_page(dst_gray), 0.2, 0.75, 0.8, 0.85)
    gray_noop_patch = _crop_region(
        _render_pdf_page(dst_gray_noop), 0.2, 0.75, 0.8, 0.85
    )

    assert _mean_chroma(color_patch) > 100.0
    assert _mean_chroma(gray_patch) == 0.0
    assert _mean_chroma(gray_noop_patch) == 0.0


def test_presets_are_distinct_and_cli_supports_presets_and_overrides(
    tmp_path: Path,
) -> None:
    assert set(PRESETS.keys()) == {"gentle", "standard-scan", "high-contrast"}
    assert set(PRESET_LABELS.keys()) == set(PRESETS.keys())

    gentle = get_preset("Gentle")
    standard = get_preset("Standard Scan")
    high = get_preset("high_contrast")

    assert len({gentle, standard, high}) == 3
    assert gentle.page_lightness < standard.page_lightness < high.page_lightness
    assert gentle.text_darkness < standard.text_darkness < high.text_darkness

    src = _create_low_contrast_pdf(tmp_path / "preset_in.pdf")
    dst = tmp_path / "preset_out.pdf"

    exit_code = main(
        [
            str(src),
            "-o",
            str(dst),
            "--preset",
            "standard-scan",
            "--grayscale",
            "--darkness",
            "0.6",
            "--dpi",
            "100",
        ]
    )
    assert exit_code == 0
    assert dst.is_file()

    out_img = _render_pdf_page(dst, dpi=100)
    color_patch = _crop_region(out_img, 0.2, 0.75, 0.8, 0.85)
    ink_patch = _crop_region(out_img, 0.2, 0.15, 0.8, 0.25)
    orig_ink = _crop_region(_render_pdf_page(src, dpi=100), 0.2, 0.15, 0.8, 0.25)

    assert _mean_chroma(color_patch) == 0.0
    assert _mean_luminance(ink_patch) < _mean_luminance(orig_ink) - 20.0
