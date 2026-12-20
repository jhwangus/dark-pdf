"""Data model and JSON persistence for the GUI batch processing queue."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from dark_pdf.compression import CompressionMode
from dark_pdf.compressor import (
    COMPRESS_PRESET_LABELS,
    CompressionOptions,
    CompressionPreset,
    CompressionStrategy,
    ResolutionCodec,
)
from dark_pdf.enhancer import EnhancementConfig
from dark_pdf.pipeline import ExportOptions

QueueJobMode = Literal["enhance", "compress"]
QueueJobStatus = Literal[
    "pending",
    "running",
    "done",
    "discarded",
    "failed",
    "canceled",
]

_QUEUE_SCHEMA_VERSION = 1

STATUS_BADGES: dict[QueueJobStatus, str] = {
    "pending": "Pending",
    "running": "Running…",
    "done": "Done",
    "discarded": "Discarded",
    "failed": "Failed",
    "canceled": "Canceled",
}


@dataclass(slots=True)
class QueueJob:
    """Single queued PDF job with its mode, options, and execution state.

    Attributes:
        input_path: Source PDF file path.
        output_path: Destination PDF file path.
        mode: Processing mode (``"enhance"`` or ``"compress"``).
        export_options: Enhance-mode options when ``mode == "enhance"``.
        compression_options: Compress-mode options when ``mode == "compress"``.
        status: Current lifecycle state in the queue.
        detail: Optional status detail (size savings, discard reason, or error).
        password: Optional in-memory password for encrypted PDFs. Never written
            to disk when saving a queue to JSON.
    """

    input_path: Path
    output_path: Path
    mode: QueueJobMode
    export_options: ExportOptions | None = None
    compression_options: CompressionOptions | None = None
    status: QueueJobStatus = "pending"
    detail: str = ""
    password: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Validate that the job carries matching options for its mode.

        Raises:
            ValueError: If mode is unknown or matching options are missing.
        """
        if self.mode == "enhance" and self.export_options is None:
            raise ValueError("Enhance queue job requires export_options")
        if self.mode == "compress" and self.compression_options is None:
            raise ValueError("Compress queue job requires compression_options")

    @property
    def is_runnable(self) -> bool:
        """Return ``True`` if this job should execute on the next Run Queue."""
        return self.status in ("pending", "failed", "canceled")

    def summary_line(self) -> str:
        """Return a concise single-line summary of the job's options."""
        parts: list[str] = []
        if self.mode == "enhance" and self.export_options is not None:
            opts = self.export_options
            parts.append("Enhance")
            dpi_str = f"{opts.dpi} DPI" if opts.dpi is not None else "Orig DPI"
            parts.append(dpi_str)
            if opts.enhancement.grayscale:
                parts.append("Gray")
            if opts.page_range:
                parts.append(f"Pages {opts.page_range}")
            if opts.skip_page_range:
                parts.append(f"Skip {opts.skip_page_range}")
        elif self.mode == "compress" and self.compression_options is not None:
            copts = self.compression_options
            strat = "MRC" if copts.strategy == "mrc" else "Res"
            preset_lbl = COMPRESS_PRESET_LABELS.get(copts.preset, copts.preset)
            parts.append(f"{strat} ({preset_lbl})")
            if copts.enhancement is not None:
                parts.append("+Enh")
            if copts.grayscale:
                parts.append("Gray")
            if copts.page_range:
                parts.append(f"Pages {copts.page_range}")
            if copts.skip_page_range:
                parts.append(f"Skip {copts.skip_page_range}")
        return " · ".join(parts)

    def tooltip_text(self) -> str:
        """Return a multi-line tooltip describing input, output, and status."""
        lines = [
            f"Input:  {self.input_path}",
            f"Output: {self.output_path}",
            f"Mode:   {self.summary_line()}",
            f"Status: {STATUS_BADGES.get(self.status, self.status)}",
        ]
        if self.detail:
            lines.append(f"Detail: {self.detail}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize job configuration to a JSON-safe dict (omitting password)."""
        payload: dict[str, Any] = {
            "input_path": str(self.input_path),
            "output_path": str(self.output_path),
            "mode": self.mode,
        }
        if self.mode == "enhance" and self.export_options is not None:
            payload["export_options"] = _export_options_to_dict(self.export_options)
        elif self.mode == "compress" and self.compression_options is not None:
            payload["compression_options"] = _compression_options_to_dict(
                self.compression_options
            )
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QueueJob:
        """Deserialize a :class:`QueueJob` from a JSON dictionary.

        Raises:
            ValueError: If required fields are missing or invalid.
        """
        raw_input = data.get("input_path")
        raw_output = data.get("output_path")
        raw_mode = data.get("mode")
        if not isinstance(raw_input, str) or not raw_input:
            raise ValueError("Queue job missing valid 'input_path'")
        if not isinstance(raw_output, str) or not raw_output:
            raise ValueError("Queue job missing valid 'output_path'")
        if raw_mode not in ("enhance", "compress"):
            raise ValueError(f"Invalid queue job mode: {raw_mode!r}")

        mode = cast(QueueJobMode, raw_mode)
        if mode == "enhance":
            raw_opts = data.get("export_options")
            if not isinstance(raw_opts, dict):
                raise ValueError("Enhance queue job missing 'export_options'")
            return cls(
                input_path=Path(raw_input),
                output_path=Path(raw_output),
                mode="enhance",
                export_options=_export_options_from_dict(raw_opts),
            )

        raw_copts = data.get("compression_options")
        if not isinstance(raw_copts, dict):
            raise ValueError("Compress queue job missing 'compression_options'")
        return cls(
            input_path=Path(raw_input),
            output_path=Path(raw_output),
            mode="compress",
            compression_options=_compression_options_from_dict(raw_copts),
        )


def _enhancement_to_dict(cfg: EnhancementConfig) -> dict[str, Any]:
    return {
        "page_lightness": cfg.page_lightness,
        "text_darkness": cfg.text_darkness,
        "flatten_shadows": cfg.flatten_shadows,
        "shadow_strength": cfg.shadow_strength,
        "grayscale": cfg.grayscale,
    }


def _enhancement_from_dict(data: dict[str, Any]) -> EnhancementConfig:
    return EnhancementConfig(
        page_lightness=float(data.get("page_lightness", 0.35)),
        text_darkness=float(data.get("text_darkness", 0.35)),
        flatten_shadows=bool(data.get("flatten_shadows", False)),
        shadow_strength=float(data.get("shadow_strength", 0.60)),
        grayscale=bool(data.get("grayscale", False)),
    )


def _export_options_to_dict(opts: ExportOptions) -> dict[str, Any]:
    return {
        "dpi": opts.dpi,
        "enhancement": _enhancement_to_dict(opts.enhancement),
        "page_range": opts.page_range,
        "skip_page_range": opts.skip_page_range,
        "compression": opts.compression,
        "auto_grayscale": opts.auto_grayscale,
        "discard_if_larger": opts.discard_if_larger,
        "max_output_ratio": opts.max_output_ratio,
        "preserve_first_page": opts.preserve_first_page,
    }


def _export_options_from_dict(data: dict[str, Any]) -> ExportOptions:
    raw_enh = data.get("enhancement")
    enh = (
        _enhancement_from_dict(raw_enh)
        if isinstance(raw_enh, dict)
        else EnhancementConfig()
    )
    raw_dpi = data.get("dpi")
    dpi = int(raw_dpi) if raw_dpi is not None else None
    raw_pr = data.get("page_range")
    raw_skip = data.get("skip_page_range")
    raw_ratio = data.get("max_output_ratio")
    return ExportOptions(
        dpi=dpi,
        enhancement=enh,
        page_range=str(raw_pr) if raw_pr else None,
        skip_page_range=str(raw_skip) if raw_skip else None,
        compression=cast(CompressionMode, str(data.get("compression", "match"))),
        auto_grayscale=bool(data.get("auto_grayscale", True)),
        discard_if_larger=bool(data.get("discard_if_larger", False)),
        max_output_ratio=float(raw_ratio) if raw_ratio is not None else None,
        preserve_first_page=bool(data.get("preserve_first_page", False)),
    )


def _compression_options_to_dict(opts: CompressionOptions) -> dict[str, Any]:
    return {
        "strategy": opts.strategy,
        "preset": opts.preset,
        "mask_dpi": opts.mask_dpi,
        "keep_original_mask_dpi": opts.keep_original_mask_dpi,
        "layer_dpi": opts.layer_dpi,
        "keep_original_layer_dpi": opts.keep_original_layer_dpi,
        "target_dpi": opts.target_dpi,
        "keep_original_dpi": opts.keep_original_dpi,
        "resolution_codec": opts.resolution_codec,
        "grayscale": opts.grayscale,
        "universal_jpeg": opts.universal_jpeg,
        "page_range": opts.page_range,
        "skip_page_range": opts.skip_page_range,
        "never_inflate": opts.never_inflate,
        "discard_if_larger": opts.discard_if_larger,
        "max_output_ratio": opts.max_output_ratio,
        "preserve_first_page": opts.preserve_first_page,
        "preserve_photo_pages": opts.preserve_photo_pages,
        "enhancement": (
            _enhancement_to_dict(opts.enhancement)
            if opts.enhancement is not None
            else None
        ),
    }


def _compression_options_from_dict(data: dict[str, Any]) -> CompressionOptions:
    raw_enh = data.get("enhancement")
    enh = _enhancement_from_dict(raw_enh) if isinstance(raw_enh, dict) else None
    raw_mask_dpi = data.get("mask_dpi")
    raw_layer_dpi = data.get("layer_dpi")
    raw_target_dpi = data.get("target_dpi")
    raw_ratio = data.get("max_output_ratio")
    raw_pr = data.get("page_range")
    raw_skip = data.get("skip_page_range")
    return CompressionOptions(
        strategy=cast(CompressionStrategy, str(data.get("strategy", "mrc"))),
        preset=cast(CompressionPreset, str(data.get("preset", "balanced"))),
        mask_dpi=int(raw_mask_dpi) if raw_mask_dpi is not None else None,
        keep_original_mask_dpi=bool(data.get("keep_original_mask_dpi", False)),
        layer_dpi=int(raw_layer_dpi) if raw_layer_dpi is not None else None,
        keep_original_layer_dpi=bool(data.get("keep_original_layer_dpi", False)),
        target_dpi=int(raw_target_dpi) if raw_target_dpi is not None else None,
        keep_original_dpi=bool(data.get("keep_original_dpi", False)),
        resolution_codec=cast(
            ResolutionCodec, str(data.get("resolution_codec", "auto"))
        ),
        grayscale=bool(data.get("grayscale", False)),
        universal_jpeg=bool(data.get("universal_jpeg", False)),
        page_range=str(raw_pr) if raw_pr else None,
        skip_page_range=str(raw_skip) if raw_skip else None,
        never_inflate=bool(data.get("never_inflate", True)),
        discard_if_larger=bool(data.get("discard_if_larger", False)),
        max_output_ratio=float(raw_ratio) if raw_ratio is not None else None,
        preserve_first_page=bool(data.get("preserve_first_page", False)),
        preserve_photo_pages=bool(data.get("preserve_photo_pages", False)),
        enhancement=enh,
    )


def save_queue_json(jobs: Sequence[QueueJob], path: Path) -> None:
    """Write a sequence of queued jobs to a JSON file (omitting passwords).

    Args:
        jobs: Queue jobs to persist.
        path: Destination JSON file path.
    """
    payload: dict[str, Any] = {
        "version": _QUEUE_SCHEMA_VERSION,
        "jobs": [job.to_dict() for job in jobs],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_queue_json(path: Path) -> list[QueueJob]:
    """Load queued jobs from a JSON file created by :func:`save_queue_json`.

    Args:
        path: Source JSON file path.

    Returns:
        List of :class:`QueueJob` objects initialized in ``"pending"`` status.

    Raises:
        ValueError: If the JSON structure or any job entry is invalid.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Queue file must contain a JSON object")
    raw_jobs = raw.get("jobs")
    if not isinstance(raw_jobs, list):
        raise ValueError("Queue file missing 'jobs' list")
    jobs: list[QueueJob] = []
    for item in raw_jobs:
        if not isinstance(item, dict):
            raise ValueError("Each queue job entry must be a JSON object")
        jobs.append(QueueJob.from_dict(item))
    return jobs
