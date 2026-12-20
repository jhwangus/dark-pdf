"""End-to-end tests for Ticket 03: text layer, fidelity, compression, ranges, auth."""

from __future__ import annotations

import ctypes
import io
import os
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from numpy.typing import NDArray
from PIL import Image

from dark_pdf.cli import main
from dark_pdf.enhancer import EnhancementConfig
from dark_pdf.pipeline import (
    DEFAULT_VECTOR_DPI,
    ExportCancelledError,
    ExportOptions,
    PdfAuthenticationError,
    detect_page_original_dpi,
    enhance_pdf,
    parse_page_range,
    resolve_selected_pages,
)


def _render_rgb(path: Path, page_index: int = 0, dpi: int = 100) -> NDArray[np.uint8]:
    """Render a PDF page to an RGB uint8 numpy array."""
    with pymupdf.open(path) as doc:
        pix = doc[page_index].get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
        return (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )


def _mean_luminance(rgb: NDArray[np.uint8]) -> float:
    """Compute Rec. 709 mean luminance of an RGB array."""
    arr = rgb.astype(np.float64)
    return float(
        np.mean(0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2])
    )


def _create_rich_document_pdf(path: Path) -> Path:
    """Create a multi-page PDF with text, TOC, links, metadata, sizes, and rotations."""
    doc = pymupdf.open()

    # Page 1 (index 0): gray background, selectable text, external + internal link.
    p1 = doc.new_page(width=400, height=500)
    gray = (205 / 255, 205 / 255, 205 / 255)
    p1.draw_rect(p1.rect, color=gray, fill=gray)
    p1.insert_text(
        pymupdf.Point(50, 100),
        "Searchable Headline",
        fontsize=18,
        fontname="helv",
        color=(0.35, 0.35, 0.35),
    )
    p1.insert_text(
        pymupdf.Point(50, 150),
        "Second paragraph token AlphaBeta",
        fontsize=12,
        fontname="helv",
        color=(0.35, 0.35, 0.35),
    )
    p1.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(50, 180, 220, 210),
            "uri": "https://example.com/docs",
        }
    )

    # Page 2 (index 1): landscape page (600x350) with text and internal link to page 1.
    p2 = doc.new_page(width=600, height=350)
    p2.draw_rect(p2.rect, color=gray, fill=gray)
    p2.insert_text(
        pymupdf.Point(60, 90),
        "Landscape Page Two",
        fontsize=16,
        fontname="helv",
        color=(0.3, 0.3, 0.3),
    )
    p2.insert_link(
        {
            "kind": pymupdf.LINK_GOTO,
            "from": pymupdf.Rect(60, 120, 200, 150),
            "page": 0,
            "to": pymupdf.Point(0, 0),
        }
    )

    # Page 3 (index 2): dark cover page for page-range exclusion tests.
    p3 = doc.new_page(width=400, height=500)
    dark_cover = (60 / 255, 60 / 255, 80 / 255)
    p3.draw_rect(p3.rect, color=dark_cover, fill=dark_cover)
    p3.insert_text(
        pymupdf.Point(50, 100),
        "Untouched Back Cover",
        fontsize=16,
        fontname="helv",
        color=(1.0, 1.0, 1.0),
    )

    doc.set_metadata(
        {
            "title": "Fidelity Test Book",
            "author": "Dark PDF Suite",
            "subject": "Document Fidelity",
        }
    )
    doc.set_toc(
        [
            [1, "Chapter 1", 1],
            [2, "Landscape Section", 2],
            [1, "Back Cover", 3],
        ]
    )
    doc.save(path)
    doc.close()
    return path


def test_preserves_selectable_text_without_visible_double_render(
    tmp_path: Path,
) -> None:
    src = _create_rich_document_pdf(tmp_path / "rich.pdf")
    dst = tmp_path / "rich_enhanced.pdf"

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=150,
            enhancement=EnhancementConfig(page_lightness=0.45, text_darkness=0.45),
        ),
    )

    with pymupdf.open(src) as src_doc, pymupdf.open(dst) as dst_doc:
        src_page = src_doc[0]
        dst_page = dst_doc[0]

        extracted = dst_page.get_text("text")
        assert "Searchable Headline" in extracted
        assert "AlphaBeta" in extracted

        src_hits = src_page.search_for("AlphaBeta")
        dst_hits = dst_page.search_for("AlphaBeta")
        assert len(src_hits) == 1
        assert len(dst_hits) == 1
        # Bounding box position stays tightly aligned with the source text.
        assert abs(dst_hits[0].x0 - src_hits[0].x0) < 6.0
        assert abs(dst_hits[0].y0 - src_hits[0].y0) < 6.0

        # Verify PDF text rendering mode 3 (invisible) is used in page content stream.
        content = dst_page.read_contents().decode("latin-1", errors="ignore")
        assert "3 Tr" in content


def test_preserves_toc_links_metadata_and_mixed_page_sizes(tmp_path: Path) -> None:
    src = _create_rich_document_pdf(tmp_path / "fidelity.pdf")
    dst = tmp_path / "fidelity_out.pdf"

    enhance_pdf(src, dst, ExportOptions(dpi=120))

    with pymupdf.open(src) as src_doc, pymupdf.open(dst) as dst_doc:
        assert len(dst_doc) == len(src_doc) == 3

        # Metadata
        assert dst_doc.metadata["title"] == "Fidelity Test Book"
        assert dst_doc.metadata["author"] == "Dark PDF Suite"
        assert dst_doc.metadata["subject"] == "Document Fidelity"

        # Bookmarks / TOC
        src_toc = [(lvl, title, page) for lvl, title, page in src_doc.get_toc()]
        dst_toc = [(lvl, title, page) for lvl, title, page in dst_doc.get_toc()]
        assert dst_toc == src_toc

        # Mixed page sizes
        assert dst_doc[0].rect == src_doc[0].rect
        assert dst_doc[1].rect == src_doc[1].rect
        assert dst_doc[1].rect.width > dst_doc[1].rect.height

        # External URI link on page 1
        p1_links = dst_doc[0].get_links()
        assert any(
            link.get("kind") == pymupdf.LINK_URI
            and link.get("uri") == "https://example.com/docs"
            for link in p1_links
        )

        # Internal GOTO link on page 2
        p2_links = dst_doc[1].get_links()
        assert any(
            link.get("kind") == pymupdf.LINK_GOTO and link.get("page") == 0
            for link in p2_links
        )


def test_preserves_all_page_rotations_and_visual_orientation(tmp_path: Path) -> None:
    """Verify 0/90/180/270 rotations keep exact visual orientation and text."""
    src = tmp_path / "rotated.pdf"
    dst = tmp_path / "rotated_out.pdf"

    doc = pymupdf.open()
    for rot in (0, 90, 180, 270):
        page = doc.new_page(width=300, height=450)
        # Draw content in mediabox coords, then rotate page (standard PDF rotation).
        page.draw_rect(page.rect, color=(0.8, 0.8, 0.8), fill=(0.8, 0.8, 0.8))
        page.draw_rect(
            pymupdf.Rect(10, 10, 90, 90),
            color=(0.9, 0.1, 0.1),
            fill=(0.9, 0.1, 0.1),
        )
        page.insert_text(
            pymupdf.Point(40, 150),
            f"Rotation {rot}",
            fontsize=14,
            fontname="helv",
            color=(0.25, 0.25, 0.25),
        )
        page.set_rotation(rot)
    doc.save(src)
    doc.close()

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(page_lightness=0.0, text_darkness=0.0),
        ),
    )

    with pymupdf.open(src) as src_doc, pymupdf.open(dst) as dst_doc:
        for idx, expected_rot in enumerate((0, 90, 180, 270)):
            assert dst_doc[idx].rotation == expected_rot
            assert dst_doc[idx].rect == src_doc[idx].rect
            assert f"Rotation {expected_rot}" in dst_doc[idx].get_text("text")

            src_hits = src_doc[idx].search_for(f"Rotation {expected_rot}")
            dst_hits = dst_doc[idx].search_for(f"Rotation {expected_rot}")
            assert len(dst_hits) == 1
            assert abs(dst_hits[0].x0 - src_hits[0].x0) < 6.0
            assert abs(dst_hits[0].y0 - src_hits[0].y0) < 6.0

            # Visual pixels match source orientation closely at every rotation.
            src_rgb = _render_rgb(src, page_index=idx, dpi=72)
            out_rgb = _render_rgb(dst, page_index=idx, dpi=72)
            assert src_rgb.shape == out_rgb.shape
            mean_diff = float(
                np.mean(np.abs(src_rgb.astype(np.float64) - out_rgb.astype(np.float64)))
            )
            assert mean_diff < 5.0


def test_compression_uses_jpeg_for_textured_page_and_lossless_when_smaller(
    tmp_path: Path,
) -> None:
    src = tmp_path / "compression.pdf"
    dst = tmp_path / "compression_out.pdf"

    # Page 1: noisy photographic texture (JPEG quality 88 is much smaller than PNG).
    rng = np.random.default_rng(42)
    noisy = rng.integers(80, 220, size=(300, 300, 3), dtype=np.uint8)
    noisy_buf = io.BytesIO()
    Image.fromarray(noisy, mode="RGB").save(noisy_buf, format="PNG")

    # Page 2: crisp high-frequency B&W stripes (lossless PNG is far smaller than JPEG).
    stripes = np.full((300, 300, 3), 245, dtype=np.uint8)
    stripes[::4, :, :] = 20
    stripes_buf = io.BytesIO()
    Image.fromarray(stripes, mode="RGB").save(stripes_buf, format="PNG")

    doc = pymupdf.open()
    p_photo = doc.new_page(width=300, height=300)
    p_photo.insert_image(p_photo.rect, stream=noisy_buf.getvalue())

    p_crisp = doc.new_page(width=300, height=300)
    p_crisp.insert_image(p_crisp.rect, stream=stripes_buf.getvalue())
    doc.save(src)
    doc.close()

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=120,
            enhancement=EnhancementConfig(page_lightness=0.2, text_darkness=0.2),
        ),
    )

    with pymupdf.open(dst) as out_doc:
        photo_xref = out_doc[0].get_images()[0][0]
        crisp_xref = out_doc[1].get_images()[0][0]

        photo_meta = out_doc.extract_image(photo_xref)
        crisp_meta = out_doc.extract_image(crisp_xref)

        assert photo_meta["ext"] == "jpeg"
        assert crisp_meta["ext"] == "png"


def test_page_range_enhances_selected_pages_and_keeps_excluded_untouched(
    tmp_path: Path,
) -> None:
    src = _create_rich_document_pdf(tmp_path / "ranged.pdf")
    dst = tmp_path / "ranged_out.pdf"

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=120,
            enhancement=EnhancementConfig(page_lightness=0.6, text_darkness=0.5),
            page_range="1",
        ),
    )

    with pymupdf.open(dst) as out_doc:
        assert len(out_doc) == 3

    # Page 1 was enhanced: gray background became substantially lighter.
    p1_orig_lum = _mean_luminance(_render_rgb(src, 0))
    p1_out_lum = _mean_luminance(_render_rgb(dst, 0))
    assert p1_out_lum > p1_orig_lum + 30.0

    # Pages 2 and 3 were excluded: copied verbatim, visually pixel-identical.
    assert np.array_equal(_render_rgb(src, 1), _render_rgb(dst, 1))
    assert np.array_equal(_render_rgb(src, 2), _render_rgb(dst, 2))


def test_parse_page_range_validation() -> None:
    assert parse_page_range(None, 5) == frozenset({0, 1, 2, 3, 4})
    assert parse_page_range("  ", 5) == frozenset({0, 1, 2, 3, 4})
    assert parse_page_range("2-4, 1", 5) == frozenset({0, 1, 2, 3})

    # Multiple ranges, single pages, arbitrary spaces, and Unicode dashes.
    expected_multi = frozenset(range(1, 49)) | {109} | frozenset(range(114, 399))
    assert parse_page_range("2-49, 110, 115-399", 400) == expected_multi
    assert parse_page_range(" 2 - 49 ,  110 , 115 \u2013 399 ", 400) == expected_multi

    # Open-beginning ("-3") and open-ended ("2-") ranges.
    assert parse_page_range("-3", 5) == frozenset({0, 1, 2})
    assert parse_page_range("2-", 5) == frozenset({1, 2, 3, 4})
    assert parse_page_range(" -2 , 4- ", 5) == frozenset({0, 1, 3, 4})

    for bad_spec in (
        "0",
        "6",
        "4-2",
        "1,,3",
        "abc",
        "1-3-5",
        "-",
        "0-",
        "-0",
        "6-",
        "-6",
    ):
        with pytest.raises(ValueError):
            parse_page_range(bad_spec, 5)

    # resolve_selected_pages combines include, skip, and preserve_first_page.
    assert resolve_selected_pages(None, "2-3, 5", 5) == frozenset({0, 3})
    assert resolve_selected_pages("2-", "4-", 5) == frozenset({1, 2})
    assert resolve_selected_pages(None, "3", 5, preserve_first_page=True) == frozenset(
        {1, 3, 4}
    )


def test_encrypted_pdf_authentication_and_unlocked_export(tmp_path: Path) -> None:
    src_plain = _create_rich_document_pdf(tmp_path / "plain.pdf")
    src_enc = tmp_path / "secret.pdf"
    dst = tmp_path / "secret_enhanced.pdf"

    with pymupdf.open(src_plain) as doc:
        doc.save(
            src_enc,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="open-sesame",
            owner_pw="owner-secret",
        )

    # Missing password raises PdfAuthenticationError with password_provided=False.
    with pytest.raises(PdfAuthenticationError) as missing_exc:
        enhance_pdf(src_enc, dst)
    assert missing_exc.value.password_provided is False
    assert not dst.exists()

    # Wrong password raises PdfAuthenticationError with password_provided=True.
    with pytest.raises(PdfAuthenticationError) as wrong_exc:
        enhance_pdf(src_enc, dst, password="wrong-password")
    assert wrong_exc.value.password_provided is True
    assert not dst.exists()

    # Correct password succeeds and writes an unlocked PDF.
    enhance_pdf(src_enc, dst, ExportOptions(dpi=100), password="open-sesame")
    assert dst.is_file()
    with pymupdf.open(dst) as unlocked:
        assert not unlocked.needs_pass
        assert len(unlocked) == 3
        assert "Searchable Headline" in unlocked[0].get_text("text")


def test_progress_callback_and_cancellation_cleanup(tmp_path: Path) -> None:
    src = _create_rich_document_pdf(tmp_path / "progress.pdf")
    dst_ok = tmp_path / "progress_ok.pdf"

    events: list[tuple[int, int]] = []
    enhance_pdf(
        src,
        dst_ok,
        ExportOptions(dpi=100),
        progress_callback=lambda done, total: events.append((done, total)),
    )
    assert events == [(1, 3), (2, 3), (3, 3)]

    # Cancel after page 1 completes: aborts cleanly with no destination or temp files.
    cancel_dir = tmp_path / "cancel_out"
    dst_cancel = cancel_dir / "aborted.pdf"
    seen_pages = 0

    def on_progress(done: int, _total: int) -> None:
        nonlocal seen_pages
        seen_pages = done

    with pytest.raises(ExportCancelledError):
        enhance_pdf(
            src,
            dst_cancel,
            ExportOptions(dpi=100),
            progress_callback=on_progress,
            is_cancelled=lambda: seen_pages >= 1,
        )

    assert seen_pages == 1
    assert not dst_cancel.exists()
    assert list(cancel_dir.glob("*.tmp.pdf")) == []


def test_cli_pages_and_password_flags(tmp_path: Path) -> None:
    src_plain = _create_rich_document_pdf(tmp_path / "cli_plain.pdf")
    src_enc = tmp_path / "cli_enc.pdf"
    dst = tmp_path / "cli_enc_out.pdf"

    with pymupdf.open(src_plain) as doc:
        doc.save(
            src_enc,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="pw123",
            owner_pw="owner123",
        )

    assert main([str(src_enc), "-o", str(dst)]) != 0
    assert (
        main(
            [
                str(src_enc),
                "-o",
                str(dst),
                "--password",
                "pw123",
                "--pages",
                "1",
                "--dpi",
                "100",
            ]
        )
        == 0
    )
    assert dst.is_file()
    assert np.array_equal(_render_rgb(src_plain, 2), _render_rgb(dst, 2))


def test_many_text_spans_batched_without_xref_explosion(tmp_path: Path) -> None:
    """Dense OCR-like text layers stay compact (no per-span XRef explosion)."""
    src = tmp_path / "dense_ocr.pdf"
    dst = tmp_path / "dense_ocr_enhanced.pdf"

    doc = pymupdf.open()
    for page_idx in range(10):
        page = doc.new_page(width=595, height=842)
        for row in range(20):
            for col in range(8):
                page.insert_text(
                    pymupdf.Point(36 + col * 65, 40 + row * 36),
                    f"tok_{page_idx}_{row}_{col}",
                    fontsize=10,
                    fontname="helv",
                )
    doc.save(src)
    doc.close()

    enhance_pdf(
        src,
        dst,
        ExportOptions(
            dpi=100,
            enhancement=EnhancementConfig(page_lightness=0.3, text_darkness=0.3),
        ),
    )

    with pymupdf.open(dst) as out_doc:
        # 10 pages * 160 spans = 1,600 spans; batched TextWriter uses < 100 XRefs total.
        assert out_doc.xref_length() < 150
        assert "tok_0_0_0" in out_doc[0].get_text("text")
        assert "tok_9_19_7" in out_doc[9].get_text("text")


def _process_rss_mb() -> float:
    """Return current process resident memory in MiB on Windows via Win32 API."""
    if os.name == "nt":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def test_consecutive_exports_release_mupdf_store_memory(tmp_path: Path) -> None:
    """Repeated exports in one process do not accumulate unbounded MuPDF store RAM."""
    src = tmp_path / "multi_page.pdf"
    rng = np.random.default_rng(11)
    base = rng.integers(180, 220, size=(360, 280, 3), dtype=np.uint8)

    doc = pymupdf.open()
    for idx in range(24):
        arr = base.copy()
        arr[10:25, 10:90] = (idx * 17) % 150
        with io.BytesIO() as buf:
            Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
            page = doc.new_page(width=595, height=842)
            page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(src)
    doc.close()

    opts = ExportOptions(
        dpi=150,
        enhancement=EnhancementConfig(
            page_lightness=0.4, text_darkness=0.4, flatten_shadows=True
        ),
    )
    enhance_pdf(src, tmp_path / "run1.pdf", opts)
    rss_after_run1 = _process_rss_mb()

    enhance_pdf(src, tmp_path / "run2.pdf", opts)
    rss_after_run2 = _process_rss_mb()

    # Before the store_shrink fix, a 2nd 24-page export retained +30-45 MB RSS.
    assert (rss_after_run2 - rss_after_run1) < 15.0


def test_detect_original_dpi_mixed_rotated_vector_and_clamped(tmp_path: Path) -> None:
    """Verify per-page Original DPI detection and Original-DPI export behavior."""
    src = tmp_path / "mixed_dpi.pdf"
    dst = tmp_path / "mixed_dpi_original.pdf"
    dst_96 = tmp_path / "mixed_dpi_96.pdf"

    # Page 1: 4x5 inch page (288x360 pt) with 1200x1500 px image -> exactly 300 DPI.
    # Page 2: 4x5 inch page rotated 90 deg with 480x600 px image -> 120 DPI.
    # Page 3: pure vector page (no raster image) -> None (exports at 200 DPI).
    # Page 4: 2x2 inch page with 2000x2000 px image (1000 DPI) -> clamped to 600 DPI.
    doc = pymupdf.open()

    def _png_bytes(w: int, h: int) -> bytes:
        arr = np.full((h, w, 3), 205, dtype=np.uint8)
        with io.BytesIO() as buf:
            Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
            return buf.getvalue()

    p1 = doc.new_page(width=288, height=360)
    p1.insert_image(p1.rect, stream=_png_bytes(1200, 1500))

    p2 = doc.new_page(width=288, height=360)
    p2.insert_image(p2.rect, stream=_png_bytes(480, 600))
    p2.set_rotation(90)

    p3 = doc.new_page(width=288, height=360)
    p3.insert_text(pymupdf.Point(30, 80), "Pure vector page", fontsize=14)

    p4 = doc.new_page(width=144, height=144)
    p4.insert_image(p4.rect, stream=_png_bytes(2000, 2000))

    doc.save(src)
    doc.close()

    with pymupdf.open(src) as sdoc:
        assert detect_page_original_dpi(sdoc[0]) == 300
        assert detect_page_original_dpi(sdoc[1]) == 120
        assert detect_page_original_dpi(sdoc[2]) is None
        assert detect_page_original_dpi(sdoc[3]) == 600

    # Default ExportOptions() has dpi=None (Original DPI per page).
    assert ExportOptions().dpi is None
    enhance_pdf(src, dst, ExportOptions())

    with pymupdf.open(dst) as odoc:
        w0 = odoc.extract_image(odoc[0].get_images()[0][0])["width"]
        w1 = odoc.extract_image(odoc[1].get_images()[0][0])["width"]
        w2 = odoc.extract_image(odoc[2].get_images()[0][0])["width"]
        w3 = odoc.extract_image(odoc[3].get_images()[0][0])["width"]

        assert abs(w0 - 1200) <= 2  # 300 DPI * 4 in
        assert abs(w1 - 480) <= 2  # 120 DPI * 4 in (unrotated mediabox width)
        assert abs(w2 - int(round(4 * DEFAULT_VECTOR_DPI))) <= 2  # 200 DPI * 4 in
        assert abs(w3 - 1200) <= 2  # 600 DPI * 2 in

    # CLI accepts both explicit low DPI (--dpi 96) and --dpi original.
    assert main([str(src), "-o", str(dst_96), "--dpi", "96"]) == 0
    with pymupdf.open(dst_96) as odoc96:
        w0_96 = odoc96.extract_image(odoc96[0].get_images()[0][0])["width"]
        assert abs(w0_96 - int(round(4 * 96))) <= 2

    dst_orig_cli = tmp_path / "mixed_dpi_cli_orig.pdf"
    assert main([str(src), "-o", str(dst_orig_cli), "--dpi", "original"]) == 0
    with pymupdf.open(dst_orig_cli) as odoc_orig:
        w0_orig = odoc_orig.extract_image(odoc_orig[0].get_images()[0][0])["width"]
        assert abs(w0_orig - 1200) <= 2
