"""Inverse line filter for Windows 11 (pure Python equivalent of ``grep -v``).

Streams lines from one or more input files (or stdin) and outputs only lines
that do NOT match any supplied exclusion pattern. Designed for filtering
``pip-index-*.txt``, ``working-list-*.txt``, ``search-results-*.txt``, or any
UTF-8/UTF-16/CP1252 text stream without PowerShell BOM or regex-escaping traps.

Examples:
    python disk-tools/grep_v.py working-list.txt -e .html -e .exe
    python disk-tools/grep_v.py working-list.txt -e .html -e .exe -o filtered.txt
    python disk-tools/grep_v.py working-list.txt -f exclude_patterns.txt --regex
    type working-list.txt | python disk-tools/grep_v.py -e .tmp -e node_modules
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TextIO


class LineExcludeMatcher:
    """Checks whether a line matches any configured exclusion pattern."""

    def __init__(
        self,
        patterns: Sequence[str],
        *,
        case_sensitive: bool = False,
        use_regex: bool = False,
    ) -> None:
        self._case_sensitive = case_sensitive
        self._use_regex = use_regex
        if use_regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            self._regexes: tuple[re.Pattern[str], ...] = tuple(
                re.compile(p, flags) for p in patterns
            )
            self._literals: tuple[str, ...] = ()
        else:
            self._regexes = ()
            self._literals = tuple(p if case_sensitive else p.lower() for p in patterns)

    def is_excluded(self, line: str) -> bool:
        """Return True if ``line`` matches any exclusion pattern."""
        if self._use_regex:
            return any(rx.search(line) is not None for rx in self._regexes)
        haystack = line if self._case_sensitive else line.lower()
        return any(lit in haystack for lit in self._literals)


def load_pattern_file(pattern_file: Path) -> list[str]:
    """Load non-empty exclusion patterns (one per line) from a UTF-8 file.

    Args:
        pattern_file: Path to a text file containing one pattern per line.

    Returns:
        List of non-empty pattern strings.

    Raises:
        FileNotFoundError: If ``pattern_file`` does not exist.
    """
    if not pattern_file.is_file():
        raise FileNotFoundError(f"Pattern file not found: {pattern_file}")
    patterns: list[str] = []
    with pattern_file.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if line:
                patterns.append(line)
    return patterns


def _open_text_auto(path: Path) -> TextIO:
    """Open a text file detecting UTF-16 LE/BE BOM or UTF-8 with CP1252 fallback."""
    with path.open("rb") as raw:
        bom = raw.read(3)
    if bom.startswith(b"\xff\xfe"):
        return path.open("r", encoding="utf-16", errors="replace")
    if bom.startswith(b"\xfe\xff"):
        return path.open("r", encoding="utf-16", errors="replace")
    return path.open("r", encoding="utf-8-sig", errors="replace")


def filter_lines(
    lines: Iterable[str],
    matcher: LineExcludeMatcher,
    *,
    show_line_numbers: bool = False,
    prefix: str = "",
) -> Iterator[str]:
    """Yield lines that do NOT match ``matcher`` (strip trailing CR/LF).

    Args:
        lines: Input line iterable.
        matcher: Compiled exclusion matcher.
        show_line_numbers: If True, prepend ``<1-based-line-no>:``.
        prefix: Optional filename prefix (e.g., ``"file.txt:"`` for multi-file).

    Yields:
        Kept output lines without trailing newline characters.
    """
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if matcher.is_excluded(line):
            continue
        if show_line_numbers:
            yield f"{prefix}{line_no}:{line}"
        else:
            yield f"{prefix}{line}"


def _write_lines_atomic(target: Path, lines: Iterable[str]) -> int:
    """Atomically write UTF-8 (no BOM) lines to ``target``."""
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


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``grep_v.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Inverse line filter (Windows 11 equivalent of 'grep -v'). Outputs "
            "all lines from input file(s) or stdin that do NOT match any pattern."
        )
    )
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Input file(s) to filter. Omit or pass '-' to read from stdin.",
    )
    parser.add_argument(
        "-e",
        "--pattern",
        action="append",
        default=[],
        help="Exclusion pattern (repeatable, e.g. -e .html -e .exe).",
    )
    parser.add_argument(
        "-f",
        "--pattern-file",
        type=Path,
        default=None,
        help="File containing exclusion patterns (one per line).",
    )
    parser.add_argument(
        "-E",
        "--regex",
        action="store_true",
        help="Interpret patterns as Python regular expressions (default: literal).",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Use case-sensitive matching (default: case-insensitive).",
    )
    parser.add_argument(
        "-n",
        "--line-number",
        action="store_true",
        help="Prefix each kept output line with its 1-based line number.",
    )
    parser.add_argument(
        "-c",
        "--count",
        action="store_true",
        help="Print only the count of kept (non-matching) lines.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write filtered output atomically to a UTF-8 file instead of stdout.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Filter a single input file in place (atomically replacing it).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``grep_v.py``."""
    args = build_parser().parse_args(argv)

    patterns: list[str] = list(args.pattern)
    if args.pattern_file is not None:
        try:
            patterns.extend(load_pattern_file(args.pattern_file))
        except OSError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2

    if not patterns:
        print(
            "[ERROR] Provide at least one exclusion pattern via -e/--pattern "
            "or -f/--pattern-file.",
            file=sys.stderr,
        )
        return 2

    try:
        matcher = LineExcludeMatcher(
            patterns,
            case_sensitive=args.case_sensitive,
            use_regex=args.regex,
        )
    except re.error as exc:
        print(f"[ERROR] Invalid regular expression: {exc}", file=sys.stderr)
        return 2

    input_files: list[Path] = list(args.files)
    if args.in_place:
        if args.output is not None:
            print(
                "[ERROR] --in-place cannot be combined with -o/--output.",
                file=sys.stderr,
            )
            return 2
        if len(input_files) != 1 or str(input_files[0]) == "-":
            print(
                "[ERROR] --in-place requires exactly one input file path.",
                file=sys.stderr,
            )
            return 2
        if args.count:
            print(
                "[ERROR] --in-place cannot be combined with -c/--count.",
                file=sys.stderr,
            )
            return 2

    def _iter_all_kept() -> Iterator[str]:
        if not input_files or (len(input_files) == 1 and str(input_files[0]) == "-"):
            yield from filter_lines(
                sys.stdin,
                matcher,
                show_line_numbers=args.line_number,
            )
            return

        multi = len(input_files) > 1
        for file_path in input_files:
            if str(file_path) == "-":
                prefix = "(stdin):" if multi else ""
                yield from filter_lines(
                    sys.stdin,
                    matcher,
                    show_line_numbers=args.line_number,
                    prefix=prefix,
                )
                continue
            if not file_path.is_file():
                raise FileNotFoundError(f"Input file not found: {file_path}")
            prefix = f"{file_path}:" if multi else ""
            with _open_text_auto(file_path) as handle:
                yield from filter_lines(
                    handle,
                    matcher,
                    show_line_numbers=args.line_number,
                    prefix=prefix,
                )

    try:
        if args.in_place:
            target_file = input_files[0]
            kept_list = list(_iter_all_kept())
            _write_lines_atomic(target_file, kept_list)
            return 0 if kept_list else 1

        if args.count:
            kept_count = sum(1 for _ in _iter_all_kept())
            if args.output is not None:
                _write_lines_atomic(args.output, [str(kept_count)])
            else:
                print(kept_count)
            return 0 if kept_count > 0 else 1

        if args.output is not None:
            kept_count = _write_lines_atomic(args.output, _iter_all_kept())
            return 0 if kept_count > 0 else 1

        kept_any = False
        for out_line in _iter_all_kept():
            kept_any = True
            print(out_line)
        return 0 if kept_any else 1
    except OSError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
