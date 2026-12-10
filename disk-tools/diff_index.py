"""Part 2: Compare a live Windows disk/folder against a prior pip-index file.

Traverses the target directory tree and compares every file against an existing
``pip-index-*.txt`` snapshot. Any file whose pathname is absent from the index
(``NEW``) or whose UTC modification timestamp changed beyond the tolerance
threshold (``MODIFIED``) is written to a UTF-8 TSV working list file.

Example:
    python disk-tools/diff_index.py D:\\ pip-index-2025-01-15.txt
    python disk-tools/diff_index.py D:\\ pip-index-2025-01-15.txt --new-only
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from index_common import (  # noqa: E402
    DEFAULT_EXCLUDED_DIRS,
    WalkStats,
    load_index_file,
    normalize_path_key,
    today_date_stamp,
    walk_files,
    write_lines_atomic,
)


@dataclass(slots=True)
class DiffSummary:
    """Summary counts produced by comparing a live tree against an index.

    Attributes:
        indexed_entries: Total file entries loaded from the reference index.
        new_files: Files present on disk but absent from the index.
        modified_files: Indexed files whose modified timestamp changed.
        unchanged_files: Indexed files whose timestamp matched within tolerance.
        walk_stats: Underlying traversal counters.
    """

    indexed_entries: int = 0
    new_files: int = 0
    modified_files: int = 0
    unchanged_files: int = 0
    walk_stats: WalkStats | None = None


def diff_against_index(
    root: str,
    index_path: Path,
    output_path: Path,
    *,
    new_only: bool = False,
    tolerance_seconds: int = 2,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
    quiet: bool = False,
) -> DiffSummary:
    """Compare files under ``root`` against ``index_path`` and write working list.

    Args:
        root: Live drive or directory to traverse.
        index_path: Reference ``pip-index-*.txt`` file from an earlier run.
        output_path: Destination working list file (UTF-8 TSV).
        new_only: If True, emit only files absent from the index (ignore mtime).
        tolerance_seconds: Max allowed mtime difference in seconds before a file
            is flagged as ``MODIFIED`` (default 2s for FAT32/exFAT rounding).
        exclude_dirs: Case-insensitive directory basenames to skip.
        quiet: If True, suppress per-error warnings on stderr.

    Returns:
        ``DiffSummary`` with counts of new, modified, and unchanged files.
    """
    reference_index = load_index_file(index_path)
    walk_stats = WalkStats()
    summary = DiffSummary(
        indexed_entries=len(reference_index),
        walk_stats=walk_stats,
    )

    def _iter_diff_lines() -> Iterator[str]:
        for record in walk_files(
            root,
            exclude_dirs=exclude_dirs,
            stats=walk_stats,
            warn_on_error=not quiet,
        ):
            key = normalize_path_key(record.path)
            indexed_epoch = reference_index.get(key)
            if indexed_epoch is None:
                summary.new_files += 1
                yield f"{record.mtime_iso}\t{record.path}\tNEW"
            elif (
                not new_only
                and abs(record.mtime_epoch - indexed_epoch) > tolerance_seconds
            ):
                summary.modified_files += 1
                yield f"{record.mtime_iso}\t{record.path}\tMODIFIED"
            else:
                summary.unchanged_files += 1

    write_lines_atomic(output_path, _iter_diff_lines())
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Traverse a disk or folder, compare against a pip-index file, and "
            "write new or modified files to a working list text file."
        )
    )
    parser.add_argument(
        "root",
        help="Root drive or folder to traverse (e.g., D:\\ or D:\\Projects).",
    )
    parser.add_argument(
        "index_file",
        type=Path,
        help="Path to the reference pip-index-YYYY-MM-DD.txt file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Explicit working list output path. Defaults to "
            "<output-dir>/working-list-YYYY-MM-DD.txt."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for default working-list output (default: CWD).",
    )
    parser.add_argument(
        "--new-only",
        action="store_true",
        help="Include only paths absent from the index (ignore modified dates).",
    )
    parser.add_argument(
        "--tolerance-seconds",
        type=int,
        default=2,
        help=(
            "Allowed timestamp drift in seconds before flagging a file as "
            "MODIFIED (default: 2)."
        ),
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help="Additional directory name to skip (repeatable, case-insensitive).",
    )
    parser.add_argument(
        "--no-default-excludes",
        action="store_true",
        help="Do not automatically skip $RECYCLE.BIN and System Volume Information.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress individual access-denied warnings on stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``diff_index.py``."""
    args = build_parser().parse_args(argv)
    if args.tolerance_seconds < 0:
        print("[ERROR] --tolerance-seconds must be >= 0", file=sys.stderr)
        return 2

    output_path: Path = (
        args.output
        if args.output is not None
        else args.output_dir / f"working-list-{today_date_stamp()}.txt"
    )

    excludes: set[str] = set()
    if not args.no_default_excludes:
        excludes.update(DEFAULT_EXCLUDED_DIRS)
    excludes.update(name.casefold() for name in args.exclude_dir)

    start = time.perf_counter()
    try:
        summary = diff_against_index(
            args.root,
            args.index_file,
            output_path,
            new_only=args.new_only,
            tolerance_seconds=args.tolerance_seconds,
            exclude_dirs=frozenset(excludes),
            quiet=args.quiet,
        )
    except OSError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - start
    total_flagged = summary.new_files + summary.modified_files
    walk_stats = summary.walk_stats or WalkStats()
    print(f"Working list written: {output_path.resolve()}")
    print(
        f"Index loaded: {summary.indexed_entries:,} | "
        f"Flagged: {total_flagged:,} "
        f"(NEW: {summary.new_files:,}, MODIFIED: {summary.modified_files:,}) | "
        f"Unchanged: {summary.unchanged_files:,} | "
        f"Errors: {walk_stats.errors:,} | Elapsed: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
