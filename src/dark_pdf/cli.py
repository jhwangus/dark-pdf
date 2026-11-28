"""Command-line interface for Dark PDF."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from dark_pdf.compression import COMPRESSION_LABELS, CompressionMode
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Dark PDF entry point (desktop GUI by default, or CLI with an input PDF).

    Args:
        argv: Optional sequence of command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit status code (``0`` on success, non-zero on error).
    """
    parser = build_parser()
    args = parser.parse_args(argv)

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
