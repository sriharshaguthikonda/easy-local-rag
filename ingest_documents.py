"""Bounded, provenance-preserving source ingestion primitives.

This module deliberately has no Chroma, embedding, or application-state
dependencies.  It scans an explicitly selected directory, fingerprints the
files that are in scope, and turns one verified source into deterministic
chunks.  The workflow layer owns persistence and pruning; this layer only
reports a source as unavailable or changed when it cannot safely read it.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import logging
import os
import stat
import threading
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Mapping, Sequence


MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_NORMALIZED_TEXT_BYTES = 2 * 1024 * 1024
MAX_CHUNKS = 1024
MAX_DOCX_ENTRY_BYTES = 8 * 1024 * 1024
MAX_DOCX_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_PDF_PAGES = 10_000

SPLITTER_STAMP = "semantic-text-splitter:0.27.0:1200:100:trim-false"
_SPLITTER_CAPACITY = 1200
_SPLITTER_OVERLAP = 100

try:
    _BS4_VERSION = package_version("beautifulsoup4")
except PackageNotFoundError:
    # The lock pins 4.15.0.  Keep a deterministic stamp in environments that
    # only import the module for text parsing and do not install HTML extras.
    _BS4_VERSION = "4.15.0"

_SUPPORTED_SUFFIXES = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".htm",
        ".html",
        ".xhtml",
        ".shtml",
        ".dhtml",
        ".pdf",
        ".docx",
    }
)

_PARSER_STAMPS = {
    ".txt": "text:adapter-1:1",
    ".md": "markdown:adapter-1:1",
    ".markdown": "markdown:adapter-1:1",
    ".htm": f"html:adapter-1:{_BS4_VERSION}",
    ".html": f"html:adapter-1:{_BS4_VERSION}",
    ".xhtml": f"html:adapter-1:{_BS4_VERSION}",
    ".shtml": f"html:adapter-1:{_BS4_VERSION}",
    ".dhtml": f"html:adapter-1:{_BS4_VERSION}",
    ".pdf": "pdf:adapter-1:7.2.0",
    ".docx": "docx:adapter-1:1.2.0",
}

_PDF_LOG_LOCK = threading.RLock()


class IngestError(RuntimeError):
    """A bounded parser/scan failure with a machine-readable code.

    Error strings intentionally contain only the static code.  Source paths
    and source text are never placed in diagnostics returned by this layer.
    """

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = str(code)
        super().__init__(message or self.code)


@dataclass(frozen=True)
class SourceFile:
    """The immutable scan-time identity and fingerprint for one source."""

    root: Path
    root_key: str
    relative_path: str
    absolute_path: Path
    raw_sha256: str | None
    mtime: float
    parser_stamp: str
    splitter_stamp: str = SPLITTER_STAMP
    root_identity: tuple[int, int] = field(default_factory=tuple)
    file_identity: tuple[int, int] = field(default_factory=tuple)
    size: int = -1
    mtime_ns: int = -1


@dataclass(frozen=True)
class SourceInventory:
    """The complete result of a bounded, database-free source scan."""

    root: Path
    root_key: str
    sources: tuple[SourceFile, ...]
    complete: bool
    errors: int


@dataclass(frozen=True)
class Chunk:
    """One deterministic text chunk and its scalar metadata."""

    id: str
    text: str
    metadata: Mapping[str, object]


def _hash_json(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def chunk_identifier(metadata: Mapping[str, object]) -> str:
    """Return the deterministic ID for one complete chunk metadata record."""

    return _hash_json([
        "elrag-chunk-1",
        metadata["elrag_version"],
        metadata["elrag_splitter"],
        metadata["elrag_locator"],
        metadata["elrag_ordinal"],
        metadata["elrag_chunk_count"],
        metadata["elrag_offset"],
        metadata["elrag_end"],
        metadata["elrag_chunk_sha256"],
    ])


def _is_reparse_or_symlink(info: os.stat_result) -> bool:
    if stat.S_ISLNK(info.st_mode):
        return True
    # ``st_file_attributes`` is Windows-only.  Treating a missing attribute
    # as a reparse point makes ordinary files unusable on platforms whose
    # ``stat_result`` does not expose it.
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(info, "st_file_attributes", 0) & reparse)


def _lstat(path: Path) -> os.stat_result:
    try:
        return path.lstat()
    except FileNotFoundError as exc:
        raise IngestError("source_missing") from exc
    except PermissionError as exc:
        raise IngestError("source_denied") from exc
    except OSError as exc:
        raise IngestError("source_unavailable") from exc


def _ancestor_paths(path: Path) -> Iterator[Path]:
    current = path
    while True:
        yield current
        parent = current.parent
        if parent == current:
            return
        current = parent


def _reject_linked_ancestors(path: Path) -> None:
    """Reject links/reparse points in the path before any read is opened."""

    # ``abspath`` removes lexical ``..`` without resolving a link.  This is
    # important: checking ``resolve()`` first could hide the linked ancestor.
    lexical = Path(os.path.abspath(os.fspath(path)))
    for ancestor in reversed(tuple(_ancestor_paths(lexical))):
        try:
            info = ancestor.lstat()
        except FileNotFoundError as exc:
            raise IngestError("source_missing") from exc
        except PermissionError as exc:
            raise IngestError("source_denied") from exc
        except OSError as exc:
            raise IngestError("source_unavailable") from exc
        if _is_reparse_or_symlink(info):
            raise IngestError("linked_path")


def _physical_root(root: os.PathLike[str] | str) -> Path:
    candidate = Path(os.path.abspath(os.fspath(root)))
    _reject_linked_ancestors(candidate)
    info = _lstat(candidate)
    if _is_reparse_or_symlink(info) or not stat.S_ISDIR(info.st_mode):
        raise IngestError("invalid_root")
    try:
        physical = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise IngestError("invalid_root") from exc
    _reject_linked_ancestors(physical)
    physical_info = _lstat(physical)
    if _is_reparse_or_symlink(physical_info) or not stat.S_ISDIR(physical_info.st_mode):
        raise IngestError("invalid_root")
    return physical


def _root_key(root: Path) -> str:
    info = _lstat(root)
    canonical = os.path.normcase(os.path.abspath(os.fspath(root)))
    return _hash_json(["elrag-root-1", canonical, int(info.st_dev), int(info.st_ino)])


def root_matches(root: os.PathLike[str] | str, root_key: str) -> bool:
    """Check that a source root still has its scan-time physical identity."""
    try:
        return _root_key(_physical_root(root)) == root_key
    except (IngestError, OSError, RuntimeError, TypeError, ValueError):
        return False


def source_is_absent(root: Path, relative: str) -> bool:
    """Prove lexical absence under a verified root without following links."""
    if not path_in_scope(relative) or "\\" in relative:
        return False
    parts = PurePosixPath(relative).parts
    if not parts or "/".join(parts) != relative or (os.name == "nt" and any(":" in p for p in parts)):
        return False
    candidate = root
    for index, part in enumerate(parts):
        candidate = candidate / part
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            return True
        except (OSError, ValueError):
            return False
        if _is_reparse_or_symlink(info) or (index < len(parts) - 1 and not stat.S_ISDIR(info.st_mode)):
            return False
    return False


def _identity(info: os.stat_result) -> tuple[int, int]:
    return (int(getattr(info, "st_dev", 0)), int(getattr(info, "st_ino", 0)))


def _signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return (
        int(getattr(info, "st_dev", 0)),
        int(getattr(info, "st_ino", 0)),
        int(getattr(info, "st_size", -1)),
        int(getattr(info, "st_mtime_ns", -1)),
    )


def _ensure_regular(info: os.stat_result) -> None:
    if _is_reparse_or_symlink(info):
        raise IngestError("linked_path")
    if not stat.S_ISREG(info.st_mode):
        raise IngestError("special_file")


def _read_regular_bytes(path: Path, *, limit: int = MAX_SOURCE_BYTES) -> bytes:
    """Read a regular file with no-follow support and replacement checks."""

    _reject_linked_ancestors(path)
    before = _lstat(path)
    _ensure_regular(before)
    if int(before.st_size) > limit:
        raise IngestError("oversized_source")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        flags |= nofollow
    nonblock = getattr(os, "O_NONBLOCK", 0)
    if nonblock:
        flags |= nonblock
    try:
        fd = os.open(os.fspath(path), flags)
    except FileNotFoundError as exc:
        raise IngestError("source_missing") from exc
    except PermissionError as exc:
        raise IngestError("source_denied") from exc
    except OSError as exc:
        # ELOOP is the usual POSIX no-follow failure.  Windows may expose a
        # reparse target as a generic access error, which remains bounded.
        if getattr(exc, "errno", None) in {getattr(os, "ELOOP", 40), 40}:
            raise IngestError("linked_path") from exc
        raise IngestError("source_unavailable") from exc

    try:
        opened = os.fstat(fd)
        _ensure_regular(opened)
        if _identity(opened) != _identity(before):
            raise IngestError("source_changed")
        chunks: list[bytes] = []
        total = 0
        while True:
            part = os.read(fd, min(1024 * 1024, limit - total + 1))
            if not part:
                break
            total += len(part)
            if total > limit:
                raise IngestError("oversized_source")
            chunks.append(part)
        after = os.fstat(fd)
        if _signature(after) != _signature(opened):
            raise IngestError("source_changed")
        # A directory component can be replaced while the descriptor is
        # open.  Re-check the path after reading so a linked/reparse ancestor
        # cannot silently turn a successful read into an out-of-scope read.
        _reject_linked_ancestors(path)
        return b"".join(chunks)
    except IngestError:
        raise
    except PermissionError as exc:
        raise IngestError("source_denied") from exc
    except OSError as exc:
        raise IngestError("source_unavailable") from exc
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _relative_path(root: Path, path: Path) -> str:
    try:
        relative = os.path.relpath(os.fspath(path), os.fspath(root))
    except ValueError as exc:
        raise IngestError("outside_root") from exc
    relative = relative.replace("\\", "/")
    if relative in {"", "."} or relative.startswith("/"):
        raise IngestError("invalid_path")
    parts = PurePosixPath(relative).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise IngestError("invalid_path")
    try:
        relative.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise IngestError("invalid_path") from exc
    return relative


def _normal_scope_pattern(pattern: os.PathLike[str] | str) -> str:
    value = os.fspath(pattern).replace("\\", "/")
    if value.startswith("/") or (len(value) >= 2 and value[1] == ":"):
        return ""
    while value.startswith("./"):
        value = value[2:]
    return value.strip("/")


def _glob_matches(relative_path: str, pattern: str) -> bool:
    pattern = _normal_scope_pattern(pattern)
    if not pattern:
        return False
    path = PurePosixPath(relative_path)
    candidates = [relative_path]
    if pattern.startswith("**/"):
        candidates.append(pattern[3:])
    if "/" not in pattern:
        candidates.append(path.name)
    for candidate in candidates:
        if fnmatch.fnmatchcase(candidate, pattern):
            return True
    try:
        if path.match(pattern):
            return True
    except (ValueError, TypeError):
        pass
    return False


def path_in_scope(
    relative_path: os.PathLike[str] | str,
    includes: Iterable[os.PathLike[str] | str] = (),
    excludes: Iterable[os.PathLike[str] | str] = (),
) -> bool:
    """Return whether a POSIX root-relative path survives include/exclude globs."""

    try:
        normalized = os.fspath(relative_path).replace("\\", "/")
        if (
            not normalized
            or normalized.startswith("/")
            or (len(normalized) >= 2 and normalized[1] == ":")
        ):
            return False
        parts = PurePosixPath(normalized).parts
        if any(part in {"", ".", ".."} for part in parts):
            return False
        normalized.encode("utf-8")
    except (TypeError, UnicodeEncodeError):
        return False

    if any(_glob_matches(normalized, pattern) for pattern in excludes):
        return False
    includes = tuple(includes)
    return not includes or any(_glob_matches(normalized, pattern) for pattern in includes)


def _parser_stamp(relative_path: str) -> str:
    suffix = Path(relative_path).suffix.lower()
    return _PARSER_STAMPS.get(suffix, f"unsupported:adapter-1:1")


def _path_identity(relative_path: str) -> str:
    """Normalize a relative path using the host filesystem's identity rules."""

    normalized = relative_path.replace("\\", "/")
    if os.name == "nt":
        normalized = os.path.normcase(normalized).replace("\\", "/")
    return normalized


def _source_for_path(
    root: Path,
    root_key: str,
    root_identity: tuple[int, int],
    path: Path,
    relative_path: str,
    info: os.stat_result,
) -> tuple[SourceFile, bool]:
    raw_sha256: str | None = None
    ok = True
    try:
        raw = _read_regular_bytes(path)
        raw_sha256 = hashlib.sha256(raw).hexdigest()
    except IngestError:
        ok = False
    return (
        SourceFile(
            root=root,
            root_key=root_key,
            relative_path=relative_path,
            absolute_path=path,
            raw_sha256=raw_sha256,
            mtime=float(info.st_mtime),
            parser_stamp=_parser_stamp(relative_path),
            splitter_stamp=SPLITTER_STAMP,
            root_identity=root_identity,
            file_identity=_identity(info),
            size=int(info.st_size),
            mtime_ns=int(getattr(info, "st_mtime_ns", -1)),
        ),
        ok,
    )


def scan_sources(
    root: os.PathLike[str] | str,
    includes: Iterable[os.PathLike[str] | str] = (),
    excludes: Iterable[os.PathLike[str] | str] = (),
) -> SourceInventory:
    """Inventory supported files without opening a database or embedding model."""

    physical = _physical_root(root)
    root_key = _root_key(physical)
    root_identity = _identity(_lstat(physical))
    include_values = tuple(includes)
    exclude_values = tuple(excludes)
    found: list[SourceFile] = []
    errors = 0
    complete = True
    seen_paths: set[str] = set()
    pending = [physical]

    while pending:
        directory = pending.pop()
        try:
            entries = list(os.scandir(directory))
        except (FileNotFoundError, PermissionError, OSError):
            errors += 1
            complete = False
            continue
        entries.sort(key=lambda entry: os.fsencode(entry.name))
        for entry in entries:
            path = Path(entry.path)
            try:
                info = _lstat(path)
                if _is_reparse_or_symlink(info):
                    errors += 1
                    complete = False
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                    continue
                if not stat.S_ISREG(info.st_mode):
                    errors += 1
                    complete = False
                    continue
                if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                    continue
                relative = _relative_path(physical, path)
                if not path_in_scope(relative, include_values, exclude_values):
                    continue
                normalized_key = _path_identity(relative)
                if normalized_key in seen_paths:
                    errors += 1
                    complete = False
                    continue
                seen_paths.add(normalized_key)
                source, fingerprinted = _source_for_path(
                    physical, root_key, root_identity, path, relative, info
                )
                found.append(source)
                if not fingerprinted:
                    errors += 1
                    complete = False
            except IngestError:
                errors += 1
                complete = False

    found.sort(key=lambda source: source.relative_path)
    return SourceInventory(
        root=physical,
        root_key=root_key,
        sources=tuple(found),
        complete=bool(complete and errors == 0),
        errors=errors,
    )


def source_identifier(root_key: str, relative_path: str, salt: int = 0) -> str:
    """Derive a stable ID for a path, allowing the workflow to salt collisions."""

    if not isinstance(relative_path, str):
        relative_path = os.fspath(relative_path)
    normalized = _path_identity(relative_path)
    if not path_in_scope(normalized):
        raise IngestError("invalid_path")
    if int(salt) < 0:
        raise IngestError("invalid_salt")
    return _hash_json(["elrag-source-1", str(root_key), normalized, int(salt)])


def _decode_utf8(raw: bytes) -> str:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IngestError("invalid_encoding") from exc
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _ensure_text_limit(text: str) -> str:
    try:
        encoded_length = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise IngestError("invalid_encoding") from exc
    if encoded_length > MAX_NORMALIZED_TEXT_BYTES:
        raise IngestError("oversized_text")
    return text


def _parse_plain(raw: bytes) -> list[tuple[str, str, str | None]]:
    text = _ensure_text_limit(_decode_utf8(raw))
    return [("text:1", text, None)] if text else []


def _parse_html(raw: bytes) -> list[tuple[str, str, str | None]]:
    try:
        from bs4 import BeautifulSoup, NavigableString, Tag
    except ImportError as exc:
        raise IngestError("parser_unavailable") from exc
    try:
        soup = BeautifulSoup(_decode_utf8(raw), "html.parser")
        for tag in soup.find_all((
            "base", "head", "link", "meta", "noscript", "script", "style", "template", "title",
        )):
            tag.decompose()
        body = soup.body or soup
        block_names = {
            "article",
            "blockquote",
            "div",
            "footer",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "li",
            "main",
            "p",
            "pre",
            "section",
            "table",
        }
        heading_names = {"h1", "h2", "h3", "h4", "h5", "h6"}
        # Find leaf block elements once, in reverse document order, so the
        # descendant check is linear instead of repeatedly walking each
        # subtree.  A leaf owns its inline descendants; non-leaf wrappers are
        # traversed below and contribute only their own bare text nodes.
        tags = body.find_all(True)
        has_block_descendant: dict[int, bool] = {}
        for tag in reversed(tags):
            has_block_descendant[id(tag)] = any(
                isinstance(child, Tag)
                and (child.name in block_names or has_block_descendant.get(id(child), False))
                for child in tag.children
            )
        leaf_ids = {
            id(tag)
            for tag in tags
            if tag.name in block_names and not has_block_descendant[id(tag)]
        }

        # Build a document-order sequence of visible leaf blocks and bare text
        # nodes.  Walking the tree explicitly lets us skip a leaf's children
        # without an O(depth) ancestor check for every text node.  Exact
        # NavigableString objects are visible text; BeautifulSoup's subclasses
        # include comments, doctypes, CDATA, and processing instructions.
        elements: list[tuple[str, str, str | None]] = []

        def visible_tag_text(tag: Tag) -> str:
            return " ".join(
                str(child).strip()
                for child in tag.descendants
                if type(child) is NavigableString and str(child).strip()
            )

        stack = [iter(body.children)]
        while stack:
            try:
                node = next(stack[-1])
            except StopIteration:
                stack.pop()
                continue
            if isinstance(node, Tag):
                if id(node) in leaf_ids:
                    value = visible_tag_text(node)
                    if value:
                        elements.append((str(node.name), value, str(node.name)))
                    continue
                stack.append(iter(node.children))
            elif type(node) is NavigableString:
                value = str(node).strip()
                if value:
                    elements.append(("text", value, None))

        # A heading starts a section; its following body blocks remain in the
        # same section until the next heading.  Documents without headings
        # retain all visible blocks in one section.
        grouped: list[tuple[list[str], str | None]] = []
        current: list[str] = []
        label: str | None = None
        for tag_name, value, element_label in elements:
            if tag_name in heading_names and current:
                grouped.append((current, label))
                current = []
                label = None
            if tag_name in heading_names and label is None:
                label = element_label
            current.append(value)
        if current:
            grouped.append((current, label))

        sections: list[tuple[str, str, str | None]] = []
        for values, element_label in grouped:
            value = _ensure_text_limit("\n".join(values))
            if value:
                sections.append((f"section:{len(sections) + 1}", value, element_label))
        total = sum(len(value.encode("utf-8")) for _, value, _ in sections)
        if total > MAX_NORMALIZED_TEXT_BYTES:
            raise IngestError("oversized_text")
        return sections
    except IngestError:
        raise
    except (UnicodeError, ValueError, TypeError) as exc:
        raise IngestError("invalid_html") from exc


def _validate_zip(info: zipfile.ZipInfo) -> None:
    name = info.filename.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise IngestError("unsafe_archive")
    if info.flag_bits & 0x1:
        raise IngestError("protected_docx")
    if info.file_size < 0 or info.file_size > MAX_DOCX_ENTRY_BYTES:
        raise IngestError("oversized_archive")


def _preflight_docx(raw: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as archive:
            total = 0
            entries = archive.infolist()
            if len(entries) > 10_000:
                raise IngestError("oversized_archive")
            for info in entries:
                _validate_zip(info)
                total += int(info.file_size)
                if total > MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise IngestError("oversized_archive")
            if "word/document.xml" not in archive.namelist():
                raise IngestError("invalid_docx")
    except IngestError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise IngestError("invalid_docx") from exc


def _parse_docx(raw: bytes) -> list[tuple[str, str, str | None]]:
    _preflight_docx(raw)
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        document = Document(io.BytesIO(raw))
        sections: list[tuple[str, str, str | None]] = []
        for item in document.iter_inner_content():
            value = ""
            kind = "paragraph"
            if isinstance(item, Paragraph):
                value = item.text
                kind = "paragraph"
            elif isinstance(item, Table):
                kind = "table"
                rows: list[str] = []
                for row in item.rows:
                    rows.append(" | ".join(cell.text for cell in row.cells))
                value = "\n".join(rows)
            if not value:
                continue
            value = _ensure_text_limit(value.replace("\r\n", "\n").replace("\r", "\n"))
            sections.append((f"block:{len(sections) + 1}", value, kind))
        total = sum(len(value.encode("utf-8")) for _, value, _ in sections)
        if total > MAX_NORMALIZED_TEXT_BYTES:
            raise IngestError("oversized_text")
        return sections
    except IngestError:
        raise
    except ImportError as exc:
        raise IngestError("parser_unavailable") from exc
    except Exception as exc:
        raise IngestError("invalid_docx") from exc


@contextmanager
def _quiet_pypdf_logging():
    """Suppress pypdf's data-bearing warnings for one parse operation."""

    logger = logging.getLogger("pypdf")
    with _PDF_LOG_LOCK:
        previous_level = logger.level
        logger.setLevel(logging.CRITICAL + 1)
        try:
            yield
        finally:
            logger.setLevel(previous_level)


def _parse_pdf(raw: bytes) -> list[tuple[str, str, str | None]]:
    try:
        from pypdf import PdfReader, apply_configuration
    except ImportError as exc:
        raise IngestError("parser_unavailable") from exc
    # pypdf's public logger_warning helper formats attacker-controlled PDF
    # bytes into warnings (for example, invalid headers).  Parsing is an
    # internal bounded operation, so suppress that output and restore the
    # caller's logger configuration afterwards.
    with _quiet_pypdf_logging():
        try:
            with apply_configuration(
                maximum_declared_stream_length=MAX_SOURCE_BYTES,
                array_based_stream_maximum_output_length=MAX_NORMALIZED_TEXT_BYTES,
                zlib_maximum_output_length=MAX_NORMALIZED_TEXT_BYTES,
                lzw_maximum_output_length=MAX_NORMALIZED_TEXT_BYTES,
                run_length_maximum_output_length=MAX_NORMALIZED_TEXT_BYTES,
                stream_decoding_work_maximum_length=8 * MAX_NORMALIZED_TEXT_BYTES,
                page_tree_maximum_entries=MAX_PDF_PAGES,
                page_tree_maximum_page_entries=MAX_PDF_PAGES,
            ):
                reader = PdfReader(io.BytesIO(raw), strict=True)
                if reader.is_encrypted:
                    raise IngestError("protected_pdf")
                if len(reader.pages) > MAX_PDF_PAGES:
                    raise IngestError("oversized_pdf")
                sections: list[tuple[str, str, str | None]] = []
                total = 0
                for number, page in enumerate(reader.pages, 1):
                    try:
                        value = page.extract_text() or ""
                    except Exception:
                        raise IngestError("invalid_pdf") from None
                    value = _ensure_text_limit(value.replace("\r\n", "\n").replace("\r", "\n"))
                    total += len(value.encode("utf-8"))
                    if total > MAX_NORMALIZED_TEXT_BYTES:
                        raise IngestError("oversized_text")
                    if value:
                        sections.append((f"page:{number}", value, None))
                return sections
        except IngestError:
            raise
        except Exception:
            raise IngestError("invalid_pdf") from None


def _parse_sections(source: SourceFile, raw: bytes) -> list[tuple[str, str, str | None]]:
    suffix = Path(source.relative_path).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        return _parse_plain(raw)
    if suffix in {".htm", ".html", ".xhtml", ".shtml", ".dhtml"}:
        return _parse_html(raw)
    if suffix == ".docx":
        return _parse_docx(raw)
    if suffix == ".pdf":
        return _parse_pdf(raw)
    raise IngestError("unsupported_format")


def _chunk_sections(
    source: SourceFile,
    source_id: str,
    sections: Sequence[tuple[str, str, str | None]],
) -> tuple[Chunk, ...]:
    try:
        from semantic_text_splitter import TextSplitter
    except ImportError as exc:
        raise IngestError("splitter_unavailable") from exc

    source_version = _hash_json(
        ["elrag-version-1", source_id, source.raw_sha256, source.parser_stamp]
    )
    splitter = TextSplitter(_SPLITTER_CAPACITY, overlap=_SPLITTER_OVERLAP, trim=False)
    staged: list[tuple[str, dict[str, object]]] = []
    ordinal = 0
    for locator, text, label in sections:
        if not text:
            continue
        try:
            indexed = splitter.chunk_indices(text)
        except Exception as exc:
            raise IngestError("splitter_failed") from exc
        for offset, chunk_text in indexed:
            start = int(offset)
            end = start + len(chunk_text)
            if start < 0 or end < start or text[start:end] != chunk_text:
                raise IngestError("splitter_failed")
            digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
            metadata: dict[str, object] = {
                "elrag_ingest_v": 1,
                "elrag_root": source.root_key,
                "elrag_source": source_id,
                "elrag_version": source_version,
                "elrag_sha256": source.raw_sha256,
                "elrag_chunk_sha256": digest,
                "elrag_path": source.relative_path,
                "elrag_parser": source.parser_stamp,
                "elrag_splitter": source.splitter_stamp,
                "elrag_locator": locator,
                "elrag_ordinal": ordinal,
                "elrag_offset": start,
                "elrag_end": end,
                "file_name": str(source.absolute_path),
                "modification_time": float(source.mtime),
            }
            if label:
                metadata["elrag_section_label"] = label
            staged.append((chunk_text, metadata))
            ordinal += 1
            if len(staged) > MAX_CHUNKS:
                raise IngestError("too_many_chunks")
    count = len(staged)
    chunks: list[Chunk] = []
    for chunk_text, metadata in staged:
        metadata = {**metadata, "elrag_chunk_count": count}
        chunks.append(Chunk(chunk_identifier(metadata), chunk_text, metadata))
    return tuple(chunks)


def _validate_source_path(source: SourceFile) -> None:
    root = Path(source.root)
    path = Path(source.absolute_path)
    _reject_linked_ancestors(root)
    _reject_linked_ancestors(path)
    root_info = _lstat(root)
    if _is_reparse_or_symlink(root_info) or not stat.S_ISDIR(root_info.st_mode):
        raise IngestError("source_changed")
    if source.root_identity and _identity(root_info) != source.root_identity:
        raise IngestError("source_changed")
    try:
        if os.path.commonpath((os.path.abspath(os.fspath(root)), os.path.abspath(os.fspath(path)))) != os.path.abspath(os.fspath(root)):
            raise IngestError("outside_root")
    except ValueError as exc:
        raise IngestError("outside_root") from exc
    relative = _relative_path(root, path)
    if relative != source.relative_path:
        raise IngestError("source_changed")


def verify_source(source: SourceFile) -> None:
    """Re-fingerprint a source and raise ``source_changed`` on any drift."""

    if source.raw_sha256 is None:
        raise IngestError("source_unavailable")
    _validate_source_path(source)
    info = _lstat(Path(source.absolute_path))
    _ensure_regular(info)
    if source.file_identity and _identity(info) != source.file_identity:
        raise IngestError("source_changed")
    if source.mtime_ns >= 0 and int(getattr(info, "st_mtime_ns", -1)) != source.mtime_ns:
        raise IngestError("source_changed")
    if source.size >= 0 and int(info.st_size) != source.size:
        raise IngestError("source_changed")
    raw = _read_regular_bytes(Path(source.absolute_path))
    _validate_source_path(source)
    if hashlib.sha256(raw).hexdigest() != source.raw_sha256:
        raise IngestError("source_changed")


def prepare_source(source: SourceFile, source_id: str) -> tuple[Chunk, ...]:
    """Read, verify, parse, and split one source deterministically."""

    if source.raw_sha256 is None:
        raise IngestError("source_unavailable")
    _validate_source_path(source)
    path = Path(source.absolute_path)
    info = _lstat(path)
    _ensure_regular(info)
    if source.file_identity and _identity(info) != source.file_identity:
        raise IngestError("source_changed")
    if source.mtime_ns >= 0 and int(getattr(info, "st_mtime_ns", -1)) != source.mtime_ns:
        raise IngestError("source_changed")
    if source.size >= 0 and int(info.st_size) != source.size:
        raise IngestError("source_changed")
    raw = _read_regular_bytes(path)
    _validate_source_path(source)
    if hashlib.sha256(raw).hexdigest() != source.raw_sha256:
        raise IngestError("source_changed")
    sections = _parse_sections(source, raw)
    if not sections:
        raise IngestError("empty_source")
    return _chunk_sections(source, str(source_id), sections)


__all__ = [
    "Chunk",
    "IngestError",
    "MAX_CHUNKS",
    "MAX_NORMALIZED_TEXT_BYTES",
    "MAX_SOURCE_BYTES",
    "SPLITTER_STAMP",
    "SourceFile",
    "SourceInventory",
    "path_in_scope",
    "prepare_source",
    "scan_sources",
    "source_identifier",
    "verify_source",
]
