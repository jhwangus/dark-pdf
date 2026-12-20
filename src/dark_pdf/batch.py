"""PDF structural classification and directory inspection helpers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from dark_pdf.compressor import (
    PageKind,
    classify_page,
    format_bytes_human,
)
from dark_pdf.pipeline import open_pdf, render_page_rgb

RecommendedAction = Literal["skip", "mrc", "compress"]

GENERATED_SUFFIXES: tuple[str, ...] = ("_mrc", "_compressed", "_enhanced")
DEFAULT_SAMPLE_PAGES = 10
DEFAULT_LUMA_THRESHOLD = 235.0
DEFAULT_MIN_VECTOR_BYTES = 2 * 1024 * 1024
_INSPECT_DPI = 72


@dataclass(frozen=True, slots=True)
class PdfInspection:
    """Structural classification and processing recommendation for a PDF.

    Attributes:
        path: Resolved source PDF path.
        file_bytes: Input file size in bytes.
        page_count: Total number of pages in the PDF.
        sampled_pages: Number of pages inspected.
        mrc_pages: Count of sampled pages already in MRC format.
        flat_raster_pages: Count of sampled non-MRC scanned raster pages.
        vector_pages: Count of sampled born-digital vector pages.
        dominant_kind: Most frequent :data:`PageKind` among sampled pages.
        median_paper_luma: Median 90th-percentile luminance (0-255) across
            sampled non-vector pages, or ``None`` if all sampled pages are vector.
        needs_enhancement: ``True`` when sampled non-vector paper luminance is
            below the configured brightness threshold.
        recommended_action: Suggested operation (``"mrc"``, ``"compress"``,
            or ``"skip"``).
        reason: Concise human-readable explanation of the recommendation.
    """

    path: Path
    file_bytes: int
    page_count: int
    sampled_pages: int
    mrc_pages: int
    flat_raster_pages: int
    vector_pages: int
    dominant_kind: PageKind
    median_paper_luma: float | None
    needs_enhancement: bool
    recommended_action: RecommendedAction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize inspection metrics to a JSON-friendly dictionary."""
        return {
            "path": str(self.path),
            "file_bytes": self.file_bytes,
            "page_count": self.page_count,
            "sampled_pages": self.sampled_pages,
            "mrc_pages": self.mrc_pages,
            "flat_raster_pages": self.flat_raster_pages,
            "vector_pages": self.vector_pages,
            "dominant_kind": self.dominant_kind,
            "median_paper_luma": (
                round(self.median_paper_luma, 1)
                if self.median_paper_luma is not None
                else None
            ),
            "needs_enhancement": self.needs_enhancement,
            "recommended_action": self.recommended_action,
            "reason": self.reason,
        }

    def format_line(self) -> str:
        """Format a single-line human-readable inspection summary."""
        size_str = format_bytes_human(self.file_bytes)
        luma_str = (
            f"luma={self.median_paper_luma:.0f}"
            if self.median_paper_luma is not None
            else "luma=n/a"
        )
        enh_tag = " +enhance" if self.needs_enhancement else ""
        action_str = f"{self.recommended_action.upper()}{enh_tag}"
        return (
            f"{self.path.name} | {size_str} | {self.page_count}p | "
            f"{self.dominant_kind} ({self.flat_raster_pages} flat, "
            f"{self.mrc_pages} mrc, {self.vector_pages} vec) | "
            f"{luma_str} -> {action_str} ({self.reason})"
        )


def is_generated_output_pdf(path: Path) -> bool:
    """Return ``True`` if ``path`` ends with a generated Dark PDF suffix."""
    lowered = path.stem.lower()
    return any(lowered.endswith(suffix) for suffix in GENERATED_SUFFIXES)


def discover_pdfs(
    target: Path | str,
    *,
    recursive: bool = False,
    skip_generated: bool = True,
) -> list[Path]:
    """Discover PDF files from a single file path or directory.

    Args:
        target: Path to a PDF file or directory to scan.
        recursive: When ``True`` and ``target`` is a directory, scan
            subdirectories recursively.
        skip_generated: When ``True`` and ``target`` is a directory, omit
            files ending in ``_mrc``, ``_compressed``, or ``_enhanced``.

    Returns:
        Sorted list of matching PDF paths.

    Raises:
        FileNotFoundError: If ``target`` does not exist.
    """
    root = Path(target)
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")
    if root.is_file():
        return [root]

    iterator = root.rglob("*") if recursive else root.iterdir()
    pdfs = [
        item
        for item in iterator
        if item.is_file()
        and item.suffix.lower() == ".pdf"
        and (not skip_generated or not is_generated_output_pdf(item))
    ]
    return sorted(pdfs)


def _sample_indices(
    page_count: int,
    sample_pages: int,
    *,
    skip_first_page: bool = False,
) -> list[int]:
    """Return evenly spaced 0-based page indices to inspect."""
    if page_count <= 0:
        return []
    start = 1 if (skip_first_page and page_count > 1) else 0
    span = page_count - start
    if sample_pages <= 0 or span <= sample_pages:
        return list(range(start, page_count))
    step = span / float(sample_pages)
    indices: list[int] = []
    for i in range(sample_pages):
        idx = min(page_count - 1, start + int(i * step))
        if not indices or idx != indices[-1]:
            indices.append(idx)
    return indices


def inspect_pdf(
    pdf_path: Path | str,
    *,
    sample_pages: int = DEFAULT_SAMPLE_PAGES,
    luma_threshold: float = DEFAULT_LUMA_THRESHOLD,
    min_vector_bytes: int = DEFAULT_MIN_VECTOR_BYTES,
    skip_first_page: bool = False,
    password: str | None = None,
) -> PdfInspection:
    """Inspect a PDF's page structure and recommend an optimal Dark PDF action.

    Args:
        pdf_path: Path to the input PDF file.
        sample_pages: Maximum evenly spaced pages to inspect (``<= 0`` checks all).
        luma_threshold: Paper luminance cutoff below which enhancement is advised.
        min_vector_bytes: Minimum byte size before recommending embedded-image
            compression on born-digital vector PDFs.
        skip_first_page: When ``True`` and the PDF has more than one page, skip
            page 1 (book cover) during sampling.
        password: Optional password for encrypted PDFs.

    Returns:
        :class:`PdfInspection` with counts, brightness, and recommendation.
    """
    src = Path(pdf_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input PDF not found: {src}")

    file_bytes = src.stat().st_size
    doc = open_pdf(src, password=password)
    try:
        total_pages = len(doc)
        indices = _sample_indices(
            total_pages, sample_pages, skip_first_page=skip_first_page
        )

        counts: Counter[PageKind] = Counter()
        paper_lumas: list[float] = []

        for idx in indices:
            page = doc[idx]
            kind = classify_page(doc, page)
            counts[kind] += 1
            if kind != "vector":
                rgb = render_page_rgb(page, dpi=_INSPECT_DPI)
                luma = (
                    0.299 * rgb[..., 0].astype(np.float32)
                    + 0.587 * rgb[..., 1].astype(np.float32)
                    + 0.114 * rgb[..., 2].astype(np.float32)
                )
                paper_lumas.append(float(np.percentile(luma, 90.0)))
    finally:
        doc.close()

    mrc_count = counts["mrc"]
    flat_count = counts["flat_raster"]
    vec_count = counts["vector"]

    if not counts:
        dominant: PageKind = "vector"
    else:
        dominant = counts.most_common(1)[0][0]

    median_luma: float | None = float(np.median(paper_lumas)) if paper_lumas else None
    needs_enhancement = median_luma is not None and median_luma < luma_threshold

    if dominant == "vector":
        if file_bytes < min_vector_bytes:
            action: RecommendedAction = "skip"
            reason = "born-digital vector PDF"
        else:
            action = "compress"
            reason = "large vector PDF (optimize embedded images)"
    elif dominant == "flat_raster":
        action = "mrc"
        reason = "non-MRC raster scan"
    else:
        action = "compress"
        reason = "already MRC (recompress layers in place)"

    return PdfInspection(
        path=src.resolve(),
        file_bytes=file_bytes,
        page_count=total_pages,
        sampled_pages=len(indices),
        mrc_pages=mrc_count,
        flat_raster_pages=flat_count,
        vector_pages=vec_count,
        dominant_kind=dominant,
        median_paper_luma=median_luma,
        needs_enhancement=needs_enhancement,
        recommended_action=action,
        reason=reason,
    )
