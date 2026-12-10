"""Shared pure-stdlib utilities for Windows disk snapshotting and index diffing.

Provides Windows 11 extended-length path handling, reparse-point safe directory
traversal using ``os.scandir``, UTC ISO-8601 timestamp formatting/parsing, and
atomic UTF-8 TSV file output.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

# Windows reparse tags for symlinks and directory junctions / mount points.
# Cloud placeholder tags (e.g., OneDrive Files On-Demand) use different values
# and are intentionally NOT skipped.
_IO_REPARSE_TAG_MOUNT_POINT = 0xA0000003
_IO_REPARSE_TAG_SYMLINK = 0xA000000C
_SKIPPED_REPARSE_TAGS = frozenset(
    {_IO_REPARSE_TAG_MOUNT_POINT, _IO_REPARSE_TAG_SYMLINK}
)

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {"$recycle.bin", "system volume information"}
)


@dataclass(frozen=True, slots=True)
class FileRecord:
    """Represents a single indexed file and its UTC modification timestamp.

    Attributes:
        path: Clean, canonical full path (without ``\\\\?\\`` prefix).
        mtime_epoch: Whole-second UTC modification timestamp (Unix epoch).
    """

    path: str
    mtime_epoch: int

    @property
    def mtime_iso(self) -> str:
        """Return the modification timestamp formatted as UTC ISO-8601."""
        return format_utc_iso(self.mtime_epoch)


@dataclass(slots=True)
class WalkStats:
    """Counters accumulated while traversing a directory tree.

    Attributes:
        files_seen: Number of regular files yielded.
        dirs_visited: Number of directories entered.
        links_skipped: Number of symlinks or Windows junctions skipped.
        excluded_dirs_skipped: Number of excluded directories skipped by name.
        errors: Number of access-denied or OS errors encountered and logged.
    """

    files_seen: int = 0
    dirs_visited: int = 0
    links_skipped: int = 0
    excluded_dirs_skipped: int = 0
    errors: int = 0


def to_extended_path(path: str) -> str:
    """Convert a Windows path to extended-length form (``\\\\?\\...``) if needed.

    On non-Windows platforms, returns ``os.path.abspath(path)`` unchanged.

    Args:
        path: Input filesystem path.

    Returns:
        Normalized path safe for >260-character operations on Windows.
    """
    abs_path = os.path.abspath(path)
    if os.name != "nt":
        return abs_path
    if abs_path.startswith("\\\\?\\"):
        return abs_path
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def to_display_path(path: str) -> str:
    """Strip any Windows ``\\\\?\\`` extended-length prefix for clean output.

    Args:
        path: Filesystem path that may include an extended-length prefix.

    Returns:
        Standard user-facing path string.
    """
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def normalize_path_key(path: str) -> str:
    """Normalize a path for dictionary lookups across runs.

    Uses case-insensitive normalization on Windows and preserves case on POSIX.

    Args:
        path: Full path string (with or without ``\\\\?\\``).

    Returns:
        Normalized comparison key.
    """
    clean = os.path.normpath(to_display_path(path))
    if os.name == "nt":
        return clean.casefold()
    return clean


def format_utc_iso(epoch_seconds: int) -> str:
    """Format whole-second Unix epoch time as UTC ISO-8601 (``...Z``).

    Args:
        epoch_seconds: Whole seconds since 1970-01-01T00:00:00Z.

    Returns:
        ISO-8601 UTC timestamp string (e.g., ``2026-12-09T20:35:23Z``).
    """
    return datetime.fromtimestamp(epoch_seconds, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso_to_utc_epoch(timestamp: str) -> int:
    """Parse an ISO-8601 timestamp string into whole-second UTC epoch time.

    Naive timestamps (without timezone info) are treated as UTC.

    Args:
        timestamp: ISO-8601 formatted timestamp string.

    Returns:
        Whole-second UTC Unix epoch integer.

    Raises:
        ValueError: If ``timestamp`` is not a valid ISO-8601 string.
    """
    dt = datetime.fromisoformat(timestamp.strip())
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return math.floor(dt.timestamp())


def today_date_stamp() -> str:
    """Return today's local date formatted as ``YYYY-MM-DD``."""
    return datetime.now().strftime("%Y-%m-%d")


def _is_link_or_junction(entry: os.DirEntry[str], stat_result: os.stat_result) -> bool:
    """Return True if ``entry`` is a symlink or Windows directory junction."""
    if entry.is_symlink():
        return True
    is_junction_fn = getattr(entry, "is_junction", None)
    if callable(is_junction_fn) and bool(is_junction_fn()):
        return True
    reparse_tag = getattr(stat_result, "st_reparse_tag", 0)
    return int(reparse_tag) in _SKIPPED_REPARSE_TAGS


def walk_files(
    root: str,
    *,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
    stats: WalkStats | None = None,
    warn_on_error: bool = True,
) -> Iterator[FileRecord]:
    """Iteratively walk ``root`` yielding regular files with UTC timestamps.

    Uses ``os.scandir`` for minimal syscalls on Windows 11, skips symlinks and
    Windows junctions, skips excluded directory names (case-insensitively), and
    logs-and-continues on permission or OS errors.

    Args:
        root: Starting drive or directory path (e.g., ``D:\\`` or ``D:\\Work``).
        exclude_dirs: Lowercased directory basenames to skip.
        stats: Optional ``WalkStats`` instance updated in-place during traversal.
        warn_on_error: If True, write access/OS error warnings to ``sys.stderr``.

    Yields:
        ``FileRecord`` for each regular file encountered.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        NotADirectoryError: If ``root`` is not a directory.
    """
    ext_root = to_extended_path(root)
    if not os.path.exists(ext_root):
        raise FileNotFoundError(f"Root path does not exist: {root}")
    if not os.path.isdir(ext_root):
        raise NotADirectoryError(f"Root path is not a directory: {root}")

    excluded_lower = frozenset(name.casefold() for name in exclude_dirs)
    stack: list[str] = [ext_root]

    while stack:
        current_dir = stack.pop()
        if stats is not None:
            stats.dirs_visited += 1

        try:
            with os.scandir(current_dir) as it:
                entries = list(it)
        except OSError as exc:
            if stats is not None:
                stats.errors += 1
            if warn_on_error:
                print(
                    f"[WARN] Cannot read directory {to_display_path(current_dir)}: "
                    f"{exc}",
                    file=sys.stderr,
                )
            continue

        # Sort entries for deterministic traversal order; push subdirs reversed
        # so LIFO stack visits directories in ascending lexicographical order.
        entries.sort(key=lambda e: e.name.casefold())
        subdirs: list[str] = []

        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                if stats is not None:
                    stats.errors += 1
                if warn_on_error:
                    print(
                        f"[WARN] Cannot stat {to_display_path(entry.path)}: {exc}",
                        file=sys.stderr,
                    )
                continue

            if _is_link_or_junction(entry, st):
                if stats is not None:
                    stats.links_skipped += 1
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                if stats is not None:
                    stats.errors += 1
                if warn_on_error:
                    print(
                        f"[WARN] Cannot inspect {to_display_path(entry.path)}: {exc}",
                        file=sys.stderr,
                    )
                continue

            if is_dir:
                if entry.name.casefold() in excluded_lower:
                    if stats is not None:
                        stats.excluded_dirs_skipped += 1
                    continue
                subdirs.append(entry.path)
            else:
                if stats is not None:
                    stats.files_seen += 1
                yield FileRecord(
                    path=to_display_path(entry.path),
                    mtime_epoch=math.floor(st.st_mtime),
                )

        for subdir in reversed(subdirs):
            stack.append(subdir)


def load_index_file(index_path: Path) -> dict[str, int]:
    """Load a UTF-8 TSV ``pip-index-*.txt`` file into a lookup dictionary.

    Each non-empty, non-comment line is expected to contain
    ``<ISO-8601-timestamp>\\t<full-path>`` (extra columns are ignored).

    Args:
        index_path: Path to an existing index file.

    Returns:
        Mapping of normalized path keys to UTC whole-second modification epochs.

    Raises:
        FileNotFoundError: If ``index_path`` does not exist.
    """
    if not index_path.is_file():
        raise FileNotFoundError(f"Index file not found: {index_path}")

    index: dict[str, int] = {}
    with index_path.open("r", encoding="utf-8-sig") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                print(
                    f"[WARN] Skipping malformed line {line_num} in {index_path}",
                    file=sys.stderr,
                )
                continue
            ts_str, path_str = parts[0], parts[1]
            try:
                epoch = parse_iso_to_utc_epoch(ts_str)
            except ValueError:
                print(
                    f"[WARN] Skipping invalid timestamp on line {line_num} in "
                    f"{index_path}: {ts_str!r}",
                    file=sys.stderr,
                )
                continue
            index[normalize_path_key(path_str)] = epoch
    return index


def write_lines_atomic(target: Path, lines: Iterator[str]) -> int:
    """Write UTF-8 (no BOM) lines atomically via a sibling temporary file.

    Args:
        target: Destination file path.
        lines: Iterator yielding line strings without trailing newlines.

    Returns:
        Number of lines written.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line)
                handle.write("\n")
                count += 1
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return count
