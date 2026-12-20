"""PDF classification, inspection, and directory batch processing."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from dark_pdf.compressor import (
    CompressionOptions,
    CompressionPreset,
    PageKind,
    classify_page,
    compress_pdf,
    format_bytes_human,
)
from dark_pdf.enhancer import EnhancementConfig, PresetName, get_preset
from dark_pdf.pipeline import open_pdf, render_page_rgb

RecommendedAction = Literal["skip", "mrc", "compress"]
BatchEnhanceMode = Literal["auto", "always", "never"]
BatchOutcomeStatus = Literal["kept", "discarded", "skipped", "dry_run", "failed"]

GENERATED_SUFFIXES: tuple[str, ...] = ("_mrc", "_compressed", "_enhanced")
DEFAULT_SAMPLE_PAGES = 10
DEFAULT_LUMA_THRESHOLD = 235.0
DEFAULT_MIN_VECTOR_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_SIZE_PERCENT = 80.0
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


@dataclass(frozen=True, slots=True)
class BatchOptions:
    """Configuration options for :func:`batch_process_directory`."""

    recursive: bool = False
    dry_run: bool = False
    output_dir: Path | None = None
    preset: CompressionPreset = "balanced"
    enhance_mode: BatchEnhanceMode = "auto"
    enhance_preset: PresetName = "standard-scan"
    luma_threshold: float = DEFAULT_LUMA_THRESHOLD
    min_vector_bytes: int = DEFAULT_MIN_VECTOR_BYTES
    min_file_bytes: int = 0
    grayscale: bool = False
    universal_jpeg: bool = False
    force_mrc: bool = False
    discard_if_larger: bool = True
    max_size_percent: float = DEFAULT_MAX_SIZE_PERCENT
    preserve_first_page: bool = True
    preserve_photo_pages: bool = False
    sample_pages: int = DEFAULT_SAMPLE_PAGES
    password: str | None = None

    def __post_init__(self) -> None:
        """Validate batch option values."""
        if self.max_size_percent <= 0.0:
            raise ValueError(
                f"max_size_percent must be positive, got {self.max_size_percent}"
            )


@dataclass(frozen=True, slots=True)
class BatchFileOutcome:
    """Per-file result emitted by :func:`batch_process_directory`."""

    input_path: Path
    output_path: Path | None
    status: BatchOutcomeStatus
    action: RecommendedAction
    enhanced: bool
    input_bytes: int
    output_bytes: int | None
    detail: str
    inspection: PdfInspection | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-file outcome to a JSON-friendly dictionary."""
        return {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path) if self.output_path else None,
            "status": self.status,
            "action": self.action,
            "enhanced": self.enhanced,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
            "detail": self.detail,
        }

    def format_line(self) -> str:
        """Format a concise status line for CLI output."""
        tag = self.status.upper().replace("_", "-")
        enh_tag = "+enh" if self.enhanced else ""
        act = f"{self.action}{enh_tag}"
        return f"[{tag}] ({act}) {self.input_path.name}: {self.detail}"


@dataclass(frozen=True, slots=True)
class BatchSummary:
    """Aggregated summary returned by :func:`batch_process_directory`."""

    directory: Path
    outcomes: tuple[BatchFileOutcome, ...]

    @property
    def total_files(self) -> int:
        """Return total candidate PDF files processed."""
        return len(self.outcomes)

    @property
    def kept(self) -> int:
        """Return count of files whose new output was kept."""
        return sum(1 for item in self.outcomes if item.status == "kept")

    @property
    def discarded(self) -> int:
        """Return count of files discarded for not shrinking."""
        return sum(1 for item in self.outcomes if item.status == "discarded")

    @property
    def skipped(self) -> int:
        """Return count of files skipped based on classification."""
        return sum(1 for item in self.outcomes if item.status == "skipped")

    @property
    def dry_run_count(self) -> int:
        """Return count of files reported in dry-run mode."""
        return sum(1 for item in self.outcomes if item.status == "dry_run")

    @property
    def failed(self) -> int:
        """Return count of files that raised an error."""
        return sum(1 for item in self.outcomes if item.status == "failed")

    @property
    def total_saved_bytes(self) -> int:
        """Return net byte reduction across all kept outputs."""
        saved = 0
        for item in self.outcomes:
            if item.status == "kept" and item.output_bytes is not None:
                saved += item.input_bytes - item.output_bytes
        return saved

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch summary and outcomes to a JSON-friendly dictionary."""
        return {
            "directory": str(self.directory),
            "total_files": self.total_files,
            "kept": self.kept,
            "discarded": self.discarded,
            "skipped": self.skipped,
            "dry_run": self.dry_run_count,
            "failed": self.failed,
            "total_saved_bytes": self.total_saved_bytes,
            "outcomes": [item.to_dict() for item in self.outcomes],
        }

    def format_summary(self) -> str:
        """Format a human-readable batch totals line."""
        parts = [f"{self.total_files} PDF(s)"]
        if self.kept:
            parts.append(f"{self.kept} kept")
        if self.discarded:
            parts.append(f"{self.discarded} discarded")
        if self.skipped:
            parts.append(f"{self.skipped} skipped")
        if self.dry_run_count:
            parts.append(f"{self.dry_run_count} planned")
        if self.failed:
            parts.append(f"{self.failed} failed")
        saved_str = (
            f" | saved {format_bytes_human(self.total_saved_bytes)}"
            if self.total_saved_bytes > 0
            else ""
        )
        return ", ".join(parts) + saved_str


BatchOutcomeCallback = Callable[[BatchFileOutcome], None]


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


def _resolve_batch_output_path(
    pdf_path: Path,
    action: RecommendedAction,
    *,
    root_dir: Path,
    output_dir: Path | None,
) -> Path:
    """Compute the destination PDF path for a batch item."""
    suffix = "_mrc.pdf" if action == "mrc" else "_compressed.pdf"
    filename = f"{pdf_path.stem}{suffix}"
    if output_dir is None:
        return pdf_path.with_name(filename)
    try:
        rel_parent = pdf_path.resolve().parent.relative_to(root_dir.resolve())
    except ValueError:
        rel_parent = Path()
    return output_dir / rel_parent / filename


def _resolve_batch_enhancement(
    inspection: PdfInspection,
    options: BatchOptions,
) -> EnhancementConfig | None:
    """Choose whether to apply enhancement based on ``options.enhance_mode``."""
    if inspection.dominant_kind == "vector":
        return None
    if options.enhance_mode == "never":
        return None
    if options.enhance_mode == "auto" and not inspection.needs_enhancement:
        return None
    base = get_preset(options.enhance_preset)
    if options.grayscale and not base.grayscale:
        return EnhancementConfig(
            page_lightness=base.page_lightness,
            text_darkness=base.text_darkness,
            flatten_shadows=base.flatten_shadows,
            shadow_strength=base.shadow_strength,
            grayscale=True,
        )
    return base


def batch_process_directory(
    directory: Path | str,
    options: BatchOptions | None = None,
    *,
    on_outcome: BatchOutcomeCallback | None = None,
) -> BatchSummary:
    """Inspect and batch-process all eligible PDFs in ``directory``.

    Args:
        directory: Folder containing PDF files to process.
        options: Optional :class:`BatchOptions` configuration.
        on_outcome: Optional callback invoked after each PDF is handled.

    Returns:
        :class:`BatchSummary` containing per-file outcomes and total savings.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
        NotADirectoryError: If ``directory`` is not a directory.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got file: {root}")

    opts = options if options is not None else BatchOptions()
    pdfs = discover_pdfs(root, recursive=opts.recursive, skip_generated=True)
    outcomes: list[BatchFileOutcome] = []

    for pdf in pdfs:
        input_bytes = pdf.stat().st_size
        if opts.min_file_bytes > 0 and input_bytes < opts.min_file_bytes:
            outcome = BatchFileOutcome(
                input_path=pdf.resolve(),
                output_path=None,
                status="skipped",
                action="skip",
                enhanced=False,
                input_bytes=input_bytes,
                output_bytes=None,
                detail=(
                    f"smaller than {format_bytes_human(opts.min_file_bytes)} "
                    f"({format_bytes_human(input_bytes)})"
                ),
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        try:
            inspection = inspect_pdf(
                pdf,
                sample_pages=opts.sample_pages,
                luma_threshold=opts.luma_threshold,
                min_vector_bytes=opts.min_vector_bytes,
                skip_first_page=opts.preserve_first_page,
                password=opts.password,
            )
        except Exception as exc:  # noqa: BLE001
            outcome = BatchFileOutcome(
                input_path=pdf.resolve(),
                output_path=None,
                status="failed",
                action="skip",
                enhanced=False,
                input_bytes=input_bytes,
                output_bytes=None,
                detail=f"inspection failed: {exc}",
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        if inspection.recommended_action == "skip":
            outcome = BatchFileOutcome(
                input_path=inspection.path,
                output_path=None,
                status="skipped",
                action="skip",
                enhanced=False,
                input_bytes=input_bytes,
                output_bytes=None,
                detail=inspection.reason,
                inspection=inspection,
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        enh = _resolve_batch_enhancement(inspection, opts)
        dst = _resolve_batch_output_path(
            pdf,
            inspection.recommended_action,
            root_dir=root,
            output_dir=opts.output_dir,
        )

        if opts.dry_run:
            outcome = BatchFileOutcome(
                input_path=inspection.path,
                output_path=dst.resolve(),
                status="dry_run",
                action=inspection.recommended_action,
                enhanced=enh is not None,
                input_bytes=input_bytes,
                output_bytes=None,
                detail=f"would write {dst.name} ({inspection.reason})",
                inspection=inspection,
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        comp_opts = CompressionOptions(
            strategy="mrc",
            preset=opts.preset,
            grayscale=opts.grayscale,
            universal_jpeg=opts.universal_jpeg,
            never_inflate=not opts.force_mrc,
            discard_if_larger=opts.discard_if_larger,
            max_output_ratio=opts.max_size_percent / 100.0,
            preserve_first_page=opts.preserve_first_page,
            preserve_photo_pages=opts.preserve_photo_pages,
            enhancement=enh,
        )
        try:
            stats = compress_pdf(
                pdf,
                dst,
                comp_opts,
                password=opts.password,
            )
        except Exception as exc:  # noqa: BLE001
            outcome = BatchFileOutcome(
                input_path=inspection.path,
                output_path=dst.resolve(),
                status="failed",
                action=inspection.recommended_action,
                enhanced=enh is not None,
                input_bytes=input_bytes,
                output_bytes=None,
                detail=str(exc),
                inspection=inspection,
            )
            outcomes.append(outcome)
            if on_outcome is not None:
                on_outcome(outcome)
            continue

        if stats.discarded:
            in_str = format_bytes_human(stats.input_bytes)
            out_str = format_bytes_human(stats.output_bytes)
            pct = (
                (float(stats.output_bytes) / float(stats.input_bytes)) * 100.0
                if stats.input_bytes > 0
                else 100.0
            )
            outcome = BatchFileOutcome(
                input_path=inspection.path,
                output_path=stats.output_path,
                status="discarded",
                action=inspection.recommended_action,
                enhanced=enh is not None,
                input_bytes=stats.input_bytes,
                output_bytes=stats.output_bytes,
                detail=(
                    f"output {out_str} ({pct:.1f}%) > "
                    f"{opts.max_size_percent:g}% of {in_str}"
                ),
                inspection=inspection,
            )
        else:
            outcome = BatchFileOutcome(
                input_path=inspection.path,
                output_path=stats.output_path,
                status="kept",
                action=inspection.recommended_action,
                enhanced=enh is not None,
                input_bytes=stats.input_bytes,
                output_bytes=stats.output_bytes,
                detail=f"{stats.output_path.name}: {stats.format_summary()}",
                inspection=inspection,
            )

        outcomes.append(outcome)
        if on_outcome is not None:
            on_outcome(outcome)

    return BatchSummary(directory=root.resolve(), outcomes=tuple(outcomes))
