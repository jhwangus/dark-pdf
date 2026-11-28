"""Command-line interface for Dark PDF."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from dark_pdf.compression import COMPRESSION_LABELS, CompressionMode
from dark_pdf.compressor import (
    COMPRESS_PRESET_LABELS,
    COMPRESS_STRATEGY_LABELS,
    RESOLUTION_CODEC_LABELS,
    CompressionOptions,
    CompressionPreset,
    CompressionStrategy,
    ResolutionCodec,
    compress_pdf,
)
from dark_pdf.enhancer import PRESETS, EnhancementConfig, get_preset
from dark_pdf.pipeline import ExportOptions, enhance_pdf


def default_output_path(input_path: Path) -> Path:
    """Compute the default output path beside the source PDF.

    Args:
        input_path: Source PDF file path.

    Returns:
        Path with ``_enhanced.pdf`` appended to the source stem in the same directory.
    """
    return input_path.with_name(f"{input_path.stem}_enhanced.pdf")


def default_compressed_output_path(input_path: Path) -> Path:
    """Compute the default compressed output path beside the source PDF.

    Args:
        input_path: Source PDF file path.

    Returns:
        Path with ``_compressed.pdf`` appended to the source stem in the same folder.
    """
    return input_path.with_name(f"{input_path.stem}_compressed.pdf")


def _parse_compress_preset(raw: str) -> CompressionPreset:
    """Parse ``--preset`` for compress, accepting ``'sharpest'`` as an alias."""
    token = raw.strip().lower().replace("_", "-")
    if token == "sharpest":
        return "sharp-text"
    for key in COMPRESS_PRESET_LABELS:
        if token == key:
            return key
    valid = ", ".join((*COMPRESS_PRESET_LABELS.keys(), "sharpest"))
    raise argparse.ArgumentTypeError(
        f"Invalid preset {raw!r}: expected one of {valid}."
    )


def _flag_is_original(argv: Sequence[str], flag: str) -> bool:
    """Return ``True`` if ``flag`` was explicitly set to ``'original'`` in ``argv``."""
    for idx, token in enumerate(argv):
        lowered = token.strip().lower()
        if lowered == f"{flag}=original":
            return True
        if (
            lowered == flag
            and idx + 1 < len(argv)
            and argv[idx + 1].strip().lower() == "original"
        ):
            return True
    return False


def _parse_dpi(raw: str) -> int | None:
    """Parse CLI ``--dpi`` as ``'original'`` (``None``) or a positive integer."""
    token = raw.strip().lower()
    if token == "original":
        return None
    try:
        value = int(token)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid DPI {raw!r}: expected 'original' or a positive integer."
        ) from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"Invalid DPI {raw!r}: DPI must be a positive integer."
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Returns:
        Configured ``ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        prog="dark-pdf",
        description="Lighten PDF page backgrounds and darken text.",
        epilog="Tip: Run 'dark-pdf compress <input> [options]' to compress a PDF.",
    )
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=None,
        help="Path to the input PDF file (omit to launch the desktop GUI).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to save the enhanced PDF (defaults to <input>_enhanced.pdf).",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default=None,
        help="Start from a named preset before applying individual overrides.",
    )
    parser.add_argument(
        "--lightness",
        type=float,
        default=None,
        help="Page background lightness strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--darkness",
        type=float,
        default=None,
        help="Text darkness strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--flatten-shadows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable local uneven-lighting / shadow flattening.",
    )
    parser.add_argument(
        "--shadow-strength",
        type=float,
        default=None,
        help="Shadow-flattening strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--grayscale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Convert output pages to grayscale (default: preserve color).",
    )
    parser.add_argument(
        "--dpi",
        type=_parse_dpi,
        default=None,
        help=(
            "Export resolution in DPI, or 'original' to match each page "
            "(default: original)."
        ),
    )
    parser.add_argument(
        "--compression",
        choices=tuple(COMPRESSION_LABELS.keys()),
        default="match",
        help="Image compression mode for exported pages (default: match).",
    )
    parser.add_argument(
        "--auto-grayscale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically encode monochrome pages as 1-channel grayscale "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--pages",
        "--page-range",
        dest="page_range",
        type=str,
        default=None,
        help=(
            "1-based page range to enhance (e.g., '2-4, 7'). "
            "Excluded pages stay untouched in the output PDF."
        ),
    )
    parser.add_argument(
        "--password",
        type=str,
        default=None,
        help="Password to unlock an encrypted input PDF.",
    )
    return parser


def _resolve_enhancement_config(args: argparse.Namespace) -> EnhancementConfig:
    """Build an ``EnhancementConfig`` from optional preset and CLI overrides.

    Args:
        args: Parsed CLI namespace.

    Returns:
        Validated ``EnhancementConfig``.
    """
    base = get_preset(args.preset) if args.preset is not None else EnhancementConfig()
    return replace(
        base,
        page_lightness=(
            args.lightness if args.lightness is not None else base.page_lightness
        ),
        text_darkness=(
            args.darkness if args.darkness is not None else base.text_darkness
        ),
        flatten_shadows=(
            args.flatten_shadows
            if args.flatten_shadows is not None
            else base.flatten_shadows
        ),
        shadow_strength=(
            args.shadow_strength
            if args.shadow_strength is not None
            else base.shadow_strength
        ),
        grayscale=args.grayscale if args.grayscale is not None else base.grayscale,
    )


def build_compress_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``dark-pdf compress``.

    Returns:
        Configured ``ArgumentParser`` instance for PDF compression.
    """
    parser = argparse.ArgumentParser(
        prog="dark-pdf compress",
        description=(
            "Compress a PDF using Mixed Raster Content (MRC) or resolution "
            "downsampling while preserving sharp text and embedded text layers."
        ),
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the input PDF file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Path to save the compressed PDF (defaults to <input>_compressed.pdf).",
    )
    parser.add_argument(
        "--strategy",
        choices=tuple(COMPRESS_STRATEGY_LABELS.keys()),
        default="mrc",
        help="Compression strategy: 'mrc' (default) or 'resolution'.",
    )
    parser.add_argument(
        "--preset",
        type=_parse_compress_preset,
        default="balanced",
        help=(
            "Compression preset: 'smallest', 'balanced' (default), "
            "'sharpest' (or 'sharp-text'), or 'original'."
        ),
    )
    parser.add_argument(
        "--mask-dpi",
        type=_parse_dpi,
        default=None,
        help=(
            "MRC 1-bit text mask DPI override, or 'original' to keep each "
            "page's native DPI (default: preset cap)."
        ),
    )
    parser.add_argument(
        "--layer-dpi",
        type=_parse_dpi,
        default=None,
        help=(
            "MRC background/foreground layer DPI override, or 'original' to "
            "keep each page's native DPI (default: preset)."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=_parse_dpi,
        default=None,
        help=(
            "Resolution mode target DPI, or 'original' to keep each page's "
            "native DPI (default: preset DPI)."
        ),
    )
    parser.add_argument(
        "--codec",
        choices=tuple(RESOLUTION_CODEC_LABELS.keys()),
        default="auto",
        help="Resolution mode codec (default: auto).",
    )
    parser.add_argument(
        "--grayscale",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Convert compressed output to grayscale (default: preserve color).",
    )
    parser.add_argument(
        "--enhance-preset",
        choices=tuple(PRESETS.keys()),
        default=None,
        help=(
            "Optional background cleanup & text darkening preset to apply "
            "before compression."
        ),
    )
    parser.add_argument(
        "--lightness",
        type=float,
        default=None,
        help="Optional page background lightness strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--darkness",
        type=float,
        default=None,
        help="Optional text darkness strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--flatten-shadows",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional local uneven-lighting / shadow flattening before compression.",
    )
    parser.add_argument(
        "--shadow-strength",
        type=float,
        default=None,
        help="Optional shadow-flattening strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--universal-jpeg",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force JPEG (/DCTDecode) instead of JPEG2000 for legacy viewers.",
    )
    parser.add_argument(
        "--pages",
        "--page-range",
        dest="page_range",
        type=str,
        default=None,
        help=(
            "1-based page range to compress (e.g., '2-49'). "
            "Excluded pages stay untouched in the output PDF."
        ),
    )
    parser.add_argument(
        "--password",
        type=str,
        default=None,
        help="Password to unlock an encrypted input PDF.",
    )
    return parser


def _resolve_compress_enhancement(
    args: argparse.Namespace,
) -> EnhancementConfig | None:
    """Build an optional ``EnhancementConfig`` for ``dark-pdf compress``."""
    has_any = any(
        val is not None
        for val in (
            args.enhance_preset,
            args.lightness,
            args.darkness,
            args.flatten_shadows,
            args.shadow_strength,
        )
    )
    if not has_any:
        return None
    base = (
        get_preset(args.enhance_preset)
        if args.enhance_preset is not None
        else EnhancementConfig(
            page_lightness=0.0,
            text_darkness=0.0,
            flatten_shadows=False,
            shadow_strength=0.60,
            grayscale=False,
        )
    )
    return replace(
        base,
        page_lightness=(
            args.lightness if args.lightness is not None else base.page_lightness
        ),
        text_darkness=(
            args.darkness if args.darkness is not None else base.text_darkness
        ),
        flatten_shadows=(
            args.flatten_shadows
            if args.flatten_shadows is not None
            else base.flatten_shadows
        ),
        shadow_strength=(
            args.shadow_strength
            if args.shadow_strength is not None
            else base.shadow_strength
        ),
        grayscale=bool(args.grayscale),
    )


def _run_compress_cli(argv: Sequence[str]) -> int:
    """Execute the ``dark-pdf compress`` subcommand."""
    parser = build_compress_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    output_path: Path = (
        args.output
        if args.output is not None
        else default_compressed_output_path(input_path)
    )

    # Distinguish explicit '--*dpi original' from omitted flags.
    keep_original_mask_dpi = _flag_is_original(argv, "--mask-dpi")
    keep_original_layer_dpi = _flag_is_original(argv, "--layer-dpi")
    keep_original_dpi = _flag_is_original(argv, "--dpi")

    try:
        strategy: CompressionStrategy = args.strategy
        preset: CompressionPreset = args.preset
        codec: ResolutionCodec = args.codec
        enhancement = _resolve_compress_enhancement(args)
        options = CompressionOptions(
            strategy=strategy,
            preset=preset,
            mask_dpi=args.mask_dpi,
            keep_original_mask_dpi=keep_original_mask_dpi and args.mask_dpi is None,
            layer_dpi=args.layer_dpi,
            keep_original_layer_dpi=keep_original_layer_dpi and args.layer_dpi is None,
            target_dpi=args.dpi,
            keep_original_dpi=keep_original_dpi and args.dpi is None,
            resolution_codec=codec,
            grayscale=bool(args.grayscale),
            universal_jpeg=bool(args.universal_jpeg),
            page_range=args.page_range,
            enhancement=enhancement,
        )
        stats = compress_pdf(
            input_path,
            output_path,
            options,
            password=args.password,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved compressed PDF to {stats.output_path}")
    print(stats.format_summary())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Dark PDF entry point (desktop GUI, enhance CLI, or compress CLI).

    Args:
        argv: Optional sequence of command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status code (``0`` on success, non-zero on error).
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "compress":
        return _run_compress_cli(raw_argv[1:])

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    input_path: Path | None = args.input
    if input_path is None:
        from dark_pdf.gui import launch_gui

        return launch_gui()

    output_path: Path = (
        args.output if args.output is not None else default_output_path(input_path)
    )

    try:
        config = _resolve_enhancement_config(args)
        compression: CompressionMode = args.compression
        options = ExportOptions(
            dpi=args.dpi,
            enhancement=config,
            page_range=args.page_range,
            compression=compression,
            auto_grayscale=bool(args.auto_grayscale),
        )
        saved_path = enhance_pdf(
            input_path,
            output_path,
            options,
            password=args.password,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved enhanced PDF to {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
