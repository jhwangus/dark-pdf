"""Part 3 (Python): Scan files from a working list for a search string.

Pure Python 3.10+ stdlib scanner designed for Windows 11 with parity against
``Search-WorkingList.ps1``. Searches filenames (short-circuiting without disk
I/O when matched) and file contents across:
- Plain text files (UTF-8 with/without BOM, UTF-16 LE/BE, CP1252 fallback)
- Office / OpenDocument XML archives (.docx, .xlsx, .pptx, .odt, .ods, .odp)
- Best-effort PDF text streams (.pdf; plain and FlateDecode streams via zlib)

Known binary extensions and files containing NUL bytes in their first 8 KB are
skipped, as are files exceeding ``--max-size-mb`` (default 50 MB).

Example:
    python disk-tools/search_working_list.py working-list-2026-12-09.txt "budget"
    python disk-tools/search_working_list.py wl.txt "oasys OR GDS NOT html NOT exe"
    python disk-tools/search_working_list.py wl.txt "invoice" -o hits.txt --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

OFFICE_EXTENSIONS: frozenset[str] = frozenset(
    {".docx", ".xlsx", ".pptx", ".odt", ".ods", ".odp"}
)

KNOWN_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe",
        ".dll",
        ".sys",
        ".bin",
        ".so",
        ".dylib",
        ".obj",
        ".o",
        ".lib",
        ".pdb",
        ".msi",
        ".cab",
        ".iso",
        ".img",
        ".vhd",
        ".vhdx",
        ".vmdk",
        ".zip",
        ".7z",
        ".rar",
        ".gz",
        ".bz2",
        ".xz",
        ".tar",
        ".tgz",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".webp",
        ".tif",
        ".tiff",
        ".psd",
        ".heic",
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".aac",
        ".m4a",
        ".mp4",
        ".mkv",
        ".avi",
        ".mov",
        ".wmv",
        ".webm",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".eot",
        ".pyc",
        ".pyd",
        ".class",
        ".jar",
        ".wasm",
        ".sqlite",
        ".db",
        ".mdb",
        ".accdb",
        ".lnk",
        ".dat",
        ".pak",
    }
)

_BINARY_SNIFF_BYTES = 8192
_XML_BLOCK_TAGS = frozenset({"p", "row", "si", "tr", "br"})
_PDF_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\n?endstream", re.DOTALL)
_PDF_BT_ET_RE = re.compile(rb"\bBT\b(.*?)\bET\b", re.DOTALL)
_PDF_IMAGE_FILTERS = (b"/DCTDecode", b"/JPXDecode", b"/CCITTFaxDecode", b"/JBIG2Decode")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Immutable configuration controlling how each working-list file is scanned.

    Attributes:
        query: Raw search string, Boolean expression, or regex pattern.
        case_sensitive: Whether matching is case-sensitive.
        use_regex: Whether ``query`` is interpreted as a regular expression.
        use_literal: Disable Boolean operator parsing (``OR``/``AND``/``NOT``).
        match_full_path: If True, match against the full path instead of basename.
        max_size_bytes: Max file size in bytes to read content (0 = unlimited).
        workers: Number of concurrent worker threads (1 = sequential).
        quiet: Suppress per-file unreadable warnings.
    """

    query: str
    case_sensitive: bool = False
    use_regex: bool = False
    use_literal: bool = False
    match_full_path: bool = False
    max_size_bytes: int = 50 * 1024 * 1024
    workers: int = 1
    quiet: bool = False


@dataclass(frozen=True, slots=True)
class FileScanResult:
    """Outcome of scanning a single path from the working list.

    Attributes:
        path: Clean full pathname from the working list.
        matched: True if the file matched in filename or content.
        match_source: ``"filename"``, ``"content"``, or ``""``.
        bytes_read: Number of content bytes read from disk.
        status: ``"matched"``, ``"unmatched"``, ``"skipped_binary"``,
            ``"skipped_size"``, or ``"error"``.
        error_message: Warning text if ``status == "error"``.
    """

    path: str
    matched: bool
    match_source: str = ""
    bytes_read: int = 0
    status: str = "unmatched"
    error_message: str = ""


@dataclass(slots=True)
class ScanSummary:
    """Aggregate metrics for a complete working-list scan."""

    total_entries: int = 0
    files_scanned: int = 0
    matches_found: int = 0
    matched_by_filename: int = 0
    matched_by_content: int = 0
    skipped_binary: int = 0
    skipped_size: int = 0
    errors: int = 0
    bytes_read: int = 0
    elapsed_seconds: float = 0.0


_BOOLEAN_OPERATORS = frozenset({"OR", "AND", "NOT"})


def _tokenize_boolean_query(query: str) -> list[tuple[str, bool]]:
    """Split ``query`` into ``(token, is_quoted)`` pairs preserving quoted phrases."""
    tokens: list[tuple[str, bool]] = []
    n = len(query)
    i = 0
    while i < n:
        while i < n and query[i].isspace():
            i += 1
        if i >= n:
            break
        if query[i] == '"':
            i += 1
            start = i
            while i < n and query[i] != '"':
                i += 1
            quoted = query[start:i]
            if i < n and query[i] == '"':
                i += 1
            if quoted:
                tokens.append((quoted, True))
        else:
            start = i
            while i < n and not query[i].isspace() and query[i] != '"':
                i += 1
            tokens.append((query[start:i], False))
    return tokens


def parse_boolean_query(
    query: str,
) -> tuple[tuple[tuple[str, ...], ...], tuple[str, ...]]:
    """Parse a File-Explorer-style Boolean query into positive OR-of-ANDs and NOTs.

    Supports uppercase ``OR``, ``AND``, and ``NOT`` (including ``OR NOT`` and
    ``AND NOT``, with ``NOT`` placed anywhere in the string) as well as quoted
    phrases. If no unquoted Boolean operators are present, the entire query is
    treated as a single literal phrase.

    Args:
        query: Raw query string.

    Returns:
        Tuple of ``(positive_groups, excluded_terms)`` where each group in
        ``positive_groups`` is an AND-tuple of terms (and groups are ORed
        together), and any match in ``excluded_terms`` rejects the file.
    """
    tokens = _tokenize_boolean_query(query)
    if not tokens:
        return ((), ())

    has_operator = any(
        not is_quoted and tok in _BOOLEAN_OPERATORS for tok, is_quoted in tokens
    )
    if not has_operator:
        if len(tokens) == 1 and tokens[0][1]:
            return (((tokens[0][0],),), ())
        return (((query,),), ())

    positive_groups: list[list[str]] = []
    current_group: list[str] = []
    excluded_terms: list[str] = []
    phrase_buf: list[str] = []
    expect_not = False

    def _flush_phrase() -> None:
        if phrase_buf:
            current_group.append(" ".join(phrase_buf))
            phrase_buf.clear()

    for idx, (tok, is_quoted) in enumerate(tokens):
        if not is_quoted and tok == "NOT":
            _flush_phrase()
            expect_not = True
        elif not is_quoted and tok == "OR":
            _flush_phrase()
            next_is_not = (
                idx + 1 < len(tokens)
                and not tokens[idx + 1][1]
                and tokens[idx + 1][0] == "NOT"
            )
            if not next_is_not:
                if current_group:
                    positive_groups.append(current_group)
                    current_group = []
                expect_not = False
        elif not is_quoted and tok == "AND":
            _flush_phrase()
            expect_not = False
        elif expect_not:
            excluded_terms.append(tok)
            expect_not = False
        else:
            phrase_buf.append(tok)

    _flush_phrase()
    if current_group:
        positive_groups.append(current_group)

    return (tuple(tuple(g) for g in positive_groups), tuple(excluded_terms))


class TextMatcher:
    """Fast literal, regex, or Boolean (OR/AND/NOT) text matcher."""

    def __init__(
        self,
        query: str,
        *,
        case_sensitive: bool = False,
        use_regex: bool = False,
        use_literal: bool = False,
    ) -> None:
        self._case_sensitive = case_sensitive
        self._use_regex = use_regex
        flags = 0 if case_sensitive else re.IGNORECASE

        if use_regex:
            self._regex_pattern: re.Pattern[str] | None = re.compile(query, flags)
            self._positive_terms: tuple[str, ...] = (query,)
            self._positive_groups: tuple[tuple[int, ...], ...] = ((0,),)
            self._excluded_terms: tuple[str, ...] = ()
        else:
            self._regex_pattern = None
            if use_literal:
                raw_groups: tuple[tuple[str, ...], ...] = ((query,),) if query else ()
                raw_excluded: tuple[str, ...] = ()
            else:
                raw_groups, raw_excluded = parse_boolean_query(query)

            term_to_idx: dict[str, int] = {}
            unique_terms: list[str] = []
            indexed_groups: list[tuple[int, ...]] = []
            for grp in raw_groups:
                idxs: list[int] = []
                for term in grp:
                    norm = term if case_sensitive else term.lower()
                    if norm not in term_to_idx:
                        term_to_idx[norm] = len(unique_terms)
                        unique_terms.append(norm)
                    idxs.append(term_to_idx[norm])
                indexed_groups.append(tuple(idxs))

            self._positive_terms = tuple(unique_terms)
            self._positive_groups = tuple(indexed_groups)
            self._excluded_terms = tuple(
                t if case_sensitive else t.lower() for t in raw_excluded
            )

    @property
    def has_exclusions(self) -> bool:
        """Return True if the query contains any ``NOT`` exclusion terms."""
        return bool(self._excluded_terms)

    @property
    def has_positives(self) -> bool:
        """Return True if the query contains any positive terms."""
        return bool(self._positive_groups)

    def matches_any_excluded(self, text: str) -> bool:
        """Return True if any ``NOT`` exclusion term appears in ``text``."""
        if not text or not self._excluded_terms:
            return False
        haystack = text if self._case_sensitive else text.lower()
        return any(term in haystack for term in self._excluded_terms)

    def update_positive_hits(self, text: str, hit_terms: set[int]) -> None:
        """Record indices of all positive terms found in ``text`` into ``hit_terms``."""
        if not text or not self._positive_terms:
            return
        if self._regex_pattern is not None:
            if 0 not in hit_terms and self._regex_pattern.search(text) is not None:
                hit_terms.add(0)
            return
        haystack = text if self._case_sensitive else text.lower()
        for idx, term in enumerate(self._positive_terms):
            if idx not in hit_terms and term in haystack:
                hit_terms.add(idx)

    def is_positive_satisfied(self, hit_terms: set[int]) -> bool:
        """Return True if positive clauses are satisfied (or none exist)."""
        if not self._positive_groups:
            return True
        return any(
            all(idx in hit_terms for idx in grp) for grp in self._positive_groups
        )

    def matches(self, text: str) -> bool:
        """Return True if ``text`` matches positive terms and no excluded terms."""
        if not text:
            return False
        if self.matches_any_excluded(text):
            return False
        hits: set[int] = set()
        self.update_positive_hits(text, hits)
        return self.is_positive_satisfied(hits)


def to_extended_path(path: str) -> str:
    """Return a Windows extended-length path when needed for >260-char files."""
    if os.name != "nt":
        return path
    if path.startswith("\\\\?\\"):
        return path
    abs_path = os.path.abspath(path)
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def load_working_list(working_list_path: Path) -> list[str]:
    """Load file paths from a 1-, 2-, or 3-column UTF-8 TSV working list.

    Supports:
    - 2-column TSV: ``<timestamp>\\t<full_path>``
    - 3-column TSV: ``<timestamp>\\t<full_path>\\t<NEW|MODIFIED>``
    - 1-column plain text: ``<full_path>``

    Duplicate paths are removed while preserving original order.

    Args:
        working_list_path: Path to the working list text file.

    Returns:
        Ordered list of deduplicated file path strings.

    Raises:
        FileNotFoundError: If ``working_list_path`` does not exist.
    """
    if not working_list_path.is_file():
        raise FileNotFoundError(f"Working list file not found: {working_list_path}")

    paths: list[str] = []
    seen: set[str] = set()
    with working_list_path.open("r", encoding="utf-8-sig") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            path_str = cols[1].strip() if len(cols) >= 2 else cols[0].strip()
            if not path_str:
                continue
            dedup_key = path_str.casefold() if os.name == "nt" else path_str
            if dedup_key not in seen:
                seen.add(dedup_key)
                paths.append(path_str)
    return paths


def _is_target_office_xml(ext: str, member_name: str) -> bool:
    """Return True if ``member_name`` inside an Office/ODF ZIP holds user text."""
    name = member_name.replace("\\", "/").lower()
    if not name.endswith(".xml"):
        return False
    if ext == ".docx":
        if name in {
            "word/document.xml",
            "word/footnotes.xml",
            "word/endnotes.xml",
            "word/comments.xml",
        }:
            return True
        return name.startswith(("word/header", "word/footer"))
    if ext == ".xlsx":
        return (
            name == "xl/sharedstrings.xml"
            or name.startswith("xl/worksheets/")
            or name.startswith("xl/comments")
        )
    if ext == ".pptx":
        return (
            name.startswith("ppt/slides/")
            or name.startswith("ppt/notesslides/")
            or name.startswith("ppt/comments/")
        )
    if ext in {".odt", ".ods", ".odp"}:
        return name in {"content.xml", "styles.xml"}
    return False


def _xml_local_name(tag: str) -> str:
    """Strip XML namespace URI prefix from an ElementTree tag."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


def _extract_xml_text(xml_bytes: bytes) -> str:
    """Extract concatenated text content from an XML document."""
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return ""

    chunks: list[str] = []
    for elem in root.iter():
        local = _xml_local_name(elem.tag)
        if local == "tab":
            chunks.append("\t")
        elif local == "br":
            chunks.append("\n")
        if elem.text:
            chunks.append(elem.text)
        if local in _XML_BLOCK_TAGS:
            chunks.append("\n")
        if elem.tail:
            chunks.append(elem.tail)
    return "".join(chunks)


def _search_office_archive(
    open_path: str,
    ext: str,
    matcher: TextMatcher,
    hit_terms: set[int],
) -> bool:
    """Scan XML text parts inside an OOXML/ODF ZIP archive."""
    try:
        with zipfile.ZipFile(open_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not _is_target_office_xml(ext, info.filename):
                    continue
                try:
                    xml_bytes = zf.read(info)
                except (OSError, zipfile.BadZipFile, RuntimeError, zlib.error):
                    continue
                text = _extract_xml_text(xml_bytes)
                if matcher.has_exclusions and matcher.matches_any_excluded(text):
                    return False
                matcher.update_positive_hits(text, hit_terms)
                if not matcher.has_exclusions and matcher.is_positive_satisfied(
                    hit_terms
                ):
                    return True
    except (OSError, zipfile.BadZipFile):
        return False
    return matcher.is_positive_satisfied(hit_terms)


def _decode_pdf_literal(data: bytes, start: int) -> tuple[str, int]:
    """Decode a PDF parenthesized literal string starting at ``(``."""
    out = bytearray()
    n = len(data)
    i = start + 1
    depth = 1
    while i < n and depth > 0:
        b = data[i]
        if b == 0x5C:  # backslash escape
            i += 1
            if i >= n:
                break
            esc = data[i]
            if esc == ord("n"):
                out.append(0x0A)
            elif esc == ord("r"):
                out.append(0x0D)
            elif esc == ord("t"):
                out.append(0x09)
            elif esc == ord("b"):
                out.append(0x08)
            elif esc == ord("f"):
                out.append(0x0C)
            elif esc in (ord("("), ord(")"), 0x5C):
                out.append(esc)
            elif esc == 0x0D:
                if i + 1 < n and data[i + 1] == 0x0A:
                    i += 1
            elif esc == 0x0A:
                pass
            elif 0x30 <= esc <= 0x37:  # octal \ddd
                oct_digits = [esc]
                for _ in range(2):
                    if i + 1 < n and 0x30 <= data[i + 1] <= 0x37:
                        i += 1
                        oct_digits.append(data[i])
                    else:
                        break
                out.append(int(bytes(oct_digits), 8) & 0xFF)
            else:
                out.append(esc)
        elif b == ord("("):
            depth += 1
            out.append(b)
        elif b == ord(")"):
            depth -= 1
            if depth > 0:
                out.append(b)
        else:
            out.append(b)
        i += 1
    return out.decode("cp1252", errors="replace"), i


def _decode_pdf_hex(data: bytes, start: int) -> tuple[str, int]:
    """Decode a PDF hex string ``<...>`` starting at ``<``."""
    end = data.find(b">", start + 1)
    if end == -1:
        return "", len(data)
    hex_chars = re.sub(rb"\s+", b"", data[start + 1 : end])
    if len(hex_chars) % 2 == 1:
        hex_chars += b"0"
    try:
        raw = bytes.fromhex(hex_chars.decode("ascii"))
    except ValueError:
        return "", end + 1
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace"), end + 1
    return raw.decode("cp1252", errors="replace"), end + 1


def _extract_pdf_bt_text(stream_bytes: bytes) -> str:
    """Extract literal and hex text tokens from ``BT ... ET`` PDF blocks."""
    pieces: list[str] = []
    for bt_match in _PDF_BT_ET_RE.finditer(stream_bytes):
        block = bt_match.group(1)
        i = 0
        n = len(block)
        in_array = False
        while i < n:
            b = block[i]
            if b == ord("["):
                in_array = True
                i += 1
            elif b == ord("]"):
                in_array = False
                pieces.append(" ")
                i += 1
            elif b == ord("("):
                text, i = _decode_pdf_literal(block, i)
                pieces.append(text)
                if not in_array:
                    pieces.append(" ")
            elif b == ord("<"):
                if i + 1 < n and block[i + 1] == ord("<"):
                    i += 2
                else:
                    text, i = _decode_pdf_hex(block, i)
                    pieces.append(text)
                    if not in_array:
                        pieces.append(" ")
            else:
                i += 1
        pieces.append("\n")
    return "".join(pieces)


def _search_pdf_bytes(
    raw_bytes: bytes,
    matcher: TextMatcher,
    hit_terms: set[int],
) -> bool:
    """Best-effort pure-Python PDF text search across plain & FlateDecode streams."""
    for match in _PDF_STREAM_RE.finditer(raw_bytes):
        header_start = max(0, match.start() - 320)
        header = raw_bytes[header_start : match.start()]
        if any(img_filter in header for img_filter in _PDF_IMAGE_FILTERS):
            continue

        stream_data = match.group(1)
        decoded_stream: bytes | None = None
        if b"/FlateDecode" in header or b"/Fl" in header:
            try:
                decoded_stream = zlib.decompress(stream_data)
            except zlib.error:
                try:
                    decoded_stream = zlib.decompress(stream_data, -zlib.MAX_WBITS)
                except zlib.error:
                    decoded_stream = None
        elif b"BT" in stream_data:
            decoded_stream = stream_data

        if decoded_stream and b"BT" in decoded_stream:
            text = _extract_pdf_bt_text(decoded_stream)
            if matcher.has_exclusions and matcher.matches_any_excluded(text):
                return False
            matcher.update_positive_hits(text, hit_terms)
            if not matcher.has_exclusions and matcher.is_positive_satisfied(hit_terms):
                return True
    return matcher.is_positive_satisfied(hit_terms)


def _decode_plain_text(raw_bytes: bytes) -> str | None:
    """Decode plain text (UTF-8/UTF-16/CP1252) or return None if binary."""
    if raw_bytes.startswith(b"\xff\xfe"):
        return raw_bytes[2:].decode("utf-16-le", errors="replace")
    if raw_bytes.startswith(b"\xfe\xff"):
        return raw_bytes[2:].decode("utf-16-be", errors="replace")
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        head = raw_bytes[3 : 3 + _BINARY_SNIFF_BYTES]
        if b"\x00" in head:
            return None
        return raw_bytes[3:].decode("utf-8", errors="replace")

    if b"\x00" in raw_bytes[:_BINARY_SNIFF_BYTES]:
        return None
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("cp1252", errors="replace")


def scan_single_file(
    path: str,
    matcher: TextMatcher,
    config: SearchConfig,
) -> FileScanResult:
    """Scan one file path for filename and (if needed) content matches."""
    target_name = path if config.match_full_path else os.path.basename(path)

    # Evaluate NOT exclusions against filename/path FIRST for instant rejection
    if matcher.has_exclusions and matcher.matches_any_excluded(target_name):
        return FileScanResult(path=path, matched=False, status="unmatched")

    hit_terms: set[int] = set()
    matcher.update_positive_hits(target_name, hit_terms)
    filename_positive = matcher.has_positives and matcher.is_positive_satisfied(
        hit_terms
    )
    if filename_positive and not matcher.has_exclusions:
        return FileScanResult(
            path=path,
            matched=True,
            match_source="filename",
            status="matched",
        )

    open_path = to_extended_path(path)
    try:
        file_size = os.path.getsize(open_path)
    except OSError as exc:
        return FileScanResult(
            path=path,
            matched=False,
            status="error",
            error_message=f"Cannot access {path}: {exc}",
        )

    if config.max_size_bytes > 0 and file_size > config.max_size_bytes:
        return FileScanResult(path=path, matched=False, status="skipped_size")
    if file_size == 0:
        matched = matcher.is_positive_satisfied(hit_terms)
        return FileScanResult(
            path=path,
            matched=matched,
            match_source=("filename" if filename_positive else "content")
            if matched
            else "",
            status="matched" if matched else "unmatched",
        )

    ext = os.path.splitext(path)[1].lower()
    if ext in KNOWN_BINARY_EXTENSIONS:
        if filename_positive:
            return FileScanResult(
                path=path,
                matched=True,
                match_source="filename",
                status="matched",
            )
        return FileScanResult(path=path, matched=False, status="skipped_binary")

    if ext in OFFICE_EXTENSIONS:
        matched = _search_office_archive(open_path, ext, matcher, hit_terms)
        return FileScanResult(
            path=path,
            matched=matched,
            match_source=("filename" if filename_positive else "content")
            if matched
            else "",
            bytes_read=file_size,
            status="matched" if matched else "unmatched",
        )

    try:
        with open(open_path, "rb") as handle:
            raw_bytes = handle.read()
    except OSError as exc:
        return FileScanResult(
            path=path,
            matched=False,
            status="error",
            error_message=f"Cannot read {path}: {exc}",
        )

    if ext == ".pdf":
        matched = _search_pdf_bytes(raw_bytes, matcher, hit_terms)
        return FileScanResult(
            path=path,
            matched=matched,
            match_source=("filename" if filename_positive else "content")
            if matched
            else "",
            bytes_read=len(raw_bytes),
            status="matched" if matched else "unmatched",
        )

    decoded = _decode_plain_text(raw_bytes)
    if decoded is None:
        if filename_positive:
            return FileScanResult(
                path=path,
                matched=True,
                match_source="filename",
                bytes_read=len(raw_bytes),
                status="matched",
            )
        return FileScanResult(
            path=path,
            matched=False,
            bytes_read=len(raw_bytes),
            status="skipped_binary",
        )

    if matcher.has_exclusions and matcher.matches_any_excluded(decoded):
        return FileScanResult(
            path=path,
            matched=False,
            bytes_read=len(raw_bytes),
            status="unmatched",
        )

    matcher.update_positive_hits(decoded, hit_terms)
    matched = matcher.is_positive_satisfied(hit_terms)
    return FileScanResult(
        path=path,
        matched=matched,
        match_source=("filename" if filename_positive else "content")
        if matched
        else "",
        bytes_read=len(raw_bytes),
        status="matched" if matched else "unmatched",
    )


def scan_working_list(
    working_list_path: Path,
    config: SearchConfig,
    *,
    verbose: bool = False,
) -> tuple[list[str], ScanSummary]:
    """Scan all paths in ``working_list_path`` and return matching pathnames.

    Args:
        working_list_path: Path to the working list TSV file.
        config: Search behavior and concurrency settings.
        verbose: If True, print each match and its match source to stdout.

    Returns:
        Tuple of ``(matching_paths_in_order, scan_summary)``.
    """
    start = time.perf_counter()
    paths = load_working_list(working_list_path)
    matcher = TextMatcher(
        config.query,
        case_sensitive=config.case_sensitive,
        use_regex=config.use_regex,
        use_literal=config.use_literal,
    )

    summary = ScanSummary(total_entries=len(paths))
    matches: list[str] = []

    if config.workers > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            results = list(
                pool.map(lambda p: scan_single_file(p, matcher, config), paths)
            )
    else:
        results = [scan_single_file(p, matcher, config) for p in paths]

    for res in results:
        summary.bytes_read += res.bytes_read
        if res.status == "error":
            summary.errors += 1
            if not config.quiet:
                print(f"[WARN] {res.error_message}", file=sys.stderr)
        elif res.status == "skipped_binary":
            summary.skipped_binary += 1
        elif res.status == "skipped_size":
            summary.skipped_size += 1
        else:
            summary.files_scanned += 1
            if res.matched:
                summary.matches_found += 1
                if res.match_source == "filename":
                    summary.matched_by_filename += 1
                else:
                    summary.matched_by_content += 1
                matches.append(res.path)
                if verbose:
                    print(f"[{res.match_source}] {res.path}")

    summary.elapsed_seconds = time.perf_counter() - start
    return matches, summary


def _write_matches_atomic(output_path: Path, matches: Sequence[str]) -> None:
    """Atomically write UTF-8 (no BOM) matched pathnames, one per line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for item in matches:
                handle.write(item)
                handle.write("\n")
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Scan files listed in a working list for a search string (filename "
            "and plain-text/Office/PDF contents) and write matching paths."
        )
    )
    parser.add_argument(
        "working_list",
        type=Path,
        help="Path to the working list text file (2- or 3-column TSV).",
    )
    parser.add_argument(
        "query",
        help="Search string (or regular expression when --regex is set).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output file for matching pathnames (only created if >= 1 match). "
            "Defaults to search-results-YYYY-MM-DD.txt."
        ),
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Use case-sensitive matching (default: case-insensitive).",
    )
    parser.add_argument(
        "--regex",
        action="store_true",
        help="Interpret query as a Python regular expression.",
    )
    parser.add_argument(
        "--literal",
        action="store_true",
        help="Disable Boolean operator parsing (OR/AND/NOT) and match literally.",
    )
    parser.add_argument(
        "--match-full-path",
        action="store_true",
        help="Match query against full pathname instead of filename only.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=50.0,
        help="Skip files larger than this size in MB (default: 50; 0 = unlimited).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker threads (default: 1 = single-threaded).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print each matched path and match source ([filename]/[content]).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress warnings about vanished or unreadable files.",
    )
    parser.add_argument(
        "--json-stats",
        action="store_true",
        help="Output machine-readable JSON stats to stdout instead of text summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``search_working_list.py``."""
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        print("[ERROR] --workers must be >= 1", file=sys.stderr)
        return 2
    if args.max_size_mb < 0:
        print("[ERROR] --max-size-mb must be >= 0", file=sys.stderr)
        return 2

    today = datetime.now().strftime("%Y-%m-%d")
    output_path: Path = (
        args.output
        if args.output is not None
        else Path.cwd() / f"search-results-{today}.txt"
    )

    config = SearchConfig(
        query=args.query,
        case_sensitive=args.case_sensitive,
        use_regex=args.regex,
        use_literal=args.literal,
        match_full_path=args.match_full_path,
        max_size_bytes=int(args.max_size_mb * 1024 * 1024),
        workers=args.workers,
        quiet=args.quiet,
    )

    try:
        matches, summary = scan_working_list(
            args.working_list,
            config,
            verbose=args.verbose and not args.json_stats,
        )
    except (OSError, re.error) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    output_written = False
    if matches:
        _write_matches_atomic(output_path, matches)
        output_written = True

    elapsed = max(summary.elapsed_seconds, 1e-9)
    files_per_sec = summary.total_entries / elapsed
    mb_read = summary.bytes_read / (1024 * 1024)
    mb_per_sec = mb_read / elapsed

    if args.json_stats:
        payload = {
            "engine": "python",
            "workers": config.workers,
            "total_entries": summary.total_entries,
            "files_scanned": summary.files_scanned,
            "matches_found": summary.matches_found,
            "matched_by_filename": summary.matched_by_filename,
            "matched_by_content": summary.matched_by_content,
            "skipped_binary": summary.skipped_binary,
            "skipped_size": summary.skipped_size,
            "errors": summary.errors,
            "bytes_read": summary.bytes_read,
            "elapsed_seconds": round(summary.elapsed_seconds, 6),
            "files_per_sec": round(files_per_sec, 2),
            "mb_per_sec": round(mb_per_sec, 2),
            "output_written": output_written,
            "output_path": str(output_path.resolve()) if output_written else None,
        }
        print(json.dumps(payload))
    else:
        if output_written:
            print(f"Matches written: {output_path.resolve()}")
        else:
            print("0 matches found; no output file written.")
        print(
            f"Entries: {summary.total_entries:,} | "
            f"Matches: {summary.matches_found:,} "
            f"(filename: {summary.matched_by_filename:,}, "
            f"content: {summary.matched_by_content:,}) | "
            f"Skipped binary: {summary.skipped_binary:,} | "
            f"Skipped size: {summary.skipped_size:,} | "
            f"Errors: {summary.errors:,}"
        )
        print(
            f"Elapsed: {summary.elapsed_seconds:.4f}s | "
            f"Throughput: {files_per_sec:,.1f} files/s, {mb_per_sec:,.2f} MB/s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
