"""Part 1: Take a directory-tree snapshot of a Windows disk/folder.

Traverses the target drive or folder using ``os.scandir`` (stdlib-only) and
writes every file's UTC ISO-8601 modification timestamp and full pathname to
``pip-index-YYYY-MM-DD.txt`` in UTF-8 TSV format.

Example:
    python disk-tools/snapshot_disk.py D:\\
    python disk-tools/snapshot_disk.py D:\\Archive --output-dir C:\\Snapshots
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from index_common import (  # noqa: E402
    DEFAULT_EXCLUDED_DIRS,
    WalkStats,
    today_date_stamp,
    walk_files,
    write_lines_atomic,
)


def create_snapshot(
    root: str,
    output_path: Path,
    *,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
    quiet: bool = False,
) -> tuple[int, WalkStats]:
    """Snapshot all regular files under ``root`` into a UTF-8 TSV index file.

    Args:
        root: Drive or directory path to traverse.
        output_path: Destination ``pip-index-YYYY-MM-DD.txt`` file path.
        exclude_dirs: Case-insensitive directory basenames to skip.
        quiet: If True, suppress per-error warnings during traversal.

    Returns:
        Tuple of ``(records_written, walk_stats)``.
    """
    stats = WalkStats()

    def _iter_tsv_lines() -> Iterator[str]:
        for record in walk_files(
            root,
            exclude_dirs=exclude_dirs,
            stats=stats,
            warn_on_error=not quiet,
        ):
            yield f"{record.mtime_iso}\t{record.path}"

    written = write_lines_atomic(output_path, _iter_tsv_lines())
    return written, stats


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Take a snapshot of all files under a disk or directory and save "
            "their UTC modified dates and full paths to pip-index-YYYY-MM-DD.txt."
        )
    )
    parser.add_argument(
        "root",
        help="Root drive or folder to snapshot (e.g., D:\\ or D:\\Projects).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Explicit output file path. Defaults to "
            "<output-dir>/pip-index-YYYY-MM-DD.txt."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Directory for default pip-index-YYYY-MM-DD.txt output (default: CWD).",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Override date stamp in default filename (format: YYYY-MM-DD).",
    )
    parser.add_argument(
        "--exclude-dir",
        action="append",
        default=[],
        help=(
            "Additional directory name to skip (repeatable, case-insensitive). "
            "$RECYCLE.BIN and System Volume Information are always skipped unless "
            "--no-default-excludes is set."
        ),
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
    """CLI entry point for ``snapshot_disk.py``."""
    args = build_parser().parse_args(argv)

    date_stamp = args.date or today_date_stamp()
    output_path: Path = (
        args.output
        if args.output is not None
        else args.output_dir / f"pip-index-{date_stamp}.txt"
    )

    excludes: set[str] = set()
    if not args.no_default_excludes:
        excludes.update(DEFAULT_EXCLUDED_DIRS)
    excludes.update(name.casefold() for name in args.exclude_dir)

    start = time.perf_counter()
    try:
        written, stats = create_snapshot(
            args.root,
            output_path,
            exclude_dirs=frozenset(excludes),
            quiet=args.quiet,
        )
    except OSError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - start
    print(f"Snapshot written: {output_path.resolve()}")
    print(
        f"Files indexed: {written:,} | Dirs visited: {stats.dirs_visited:,} | "
        f"Links skipped: {stats.links_skipped:,} | "
        f"Excluded dirs: {stats.excluded_dirs_skipped:,} | "
        f"Errors: {stats.errors:,} | Elapsed: {elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
