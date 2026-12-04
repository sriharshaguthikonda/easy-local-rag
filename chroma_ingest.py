"""Controller for deterministic, maintained-Chroma source ingestion.

Source parsing is intentionally delegated to ``ingest_documents``.  Native
inventory, journal publication, replay, collection locking and verification
are delegated to ``chroma_ingest_native`` through the existing guarded
``chroma_hybrid_retrieval._run_operation`` subprocess boundary.  This module
does not open a Chroma handle or a recovery database in the controller
process.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Any

from chroma_hybrid_retrieval import (
    ChromaAccessError,
    _read_selection,
    _run_operation,
)
from ingest_documents import (
    IngestError,
    _hash_json,
    _physical_root,
    _root_key,
    path_in_scope,
    prepare_source,
    scan_sources,
    source_identifier,
    verify_source,
)


_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_MAX_NATIVE_FLOAT32 = 3.4028234663852886e38
_CLOUD_TERMS = frozenset({
    "cloud", "remote", "openai", "azure", "anthropic", "claude", "gemini",
    "gpt", "bedrock", "vertex", "together", "groq", "hosted", "online",
})
_SOURCE_RACE_CODES = frozenset({
    "source_changed", "source_missing", "source_denied", "source_unavailable",
    "linked_path", "special_file", "outside_root", "invalid_path",
})


def _static_error(error: BaseException, default: str = "ingest_failed") -> IngestError:
    code = getattr(error, "code", None)
    if isinstance(code, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", code):
        return IngestError(code)
    return IngestError(default)


def _relative(value: Any) -> str:
    text = os.fspath(value).replace("\\", "/")
    return text


def _compare_key(value: Any) -> str:
    text = _relative(value)
    return os.path.normcase(text) if os.name == "nt" else text


def _source_ids(
    inventory: Any,
    sources: Sequence[Any],
    groups: Mapping[str, Sequence[Mapping[str, Any]]] = (),
):
    """Return current IDs, reusing an owned path's previous source ID.

    A path is the first-generation source identity.  Once a source has been
    renamed, however, its owned metadata contains the new path while retaining
    the original ID.  Prefer that exact (case-normalised) path mapping before
    deriving a new ID.  All owned IDs remain reserved so a newly discovered
    source cannot accidentally reuse a historical ID whose path is currently
    absent.
    """

    groups = groups or {}
    owned_ids = {str(source_id) for source_id in groups}
    paths: dict[str, list[str]] = defaultdict(list)
    for source_id, rows in groups.items():
        path = _group_path(rows)
        if isinstance(path, str):
            paths[_compare_key(path)].append(str(source_id))

    used: set[str] = set()
    result: dict[str, str] = {}
    for source in sources:
        relative = _relative(source.relative_path)
        key = _compare_key(relative)
        candidates = tuple(dict.fromkeys(paths.get(key, ())))
        if len(candidates) > 1:
            raise IngestError("ownership_conflict")
        if len(candidates) == 1 and candidates[0] not in used:
            value = candidates[0]
            used.add(value)
            result[key] = value
            continue

        value = source_identifier(inventory.root_key, relative, 0)
        salt = 0
        while value in used or value in owned_ids:
            salt += 1
            value = source_identifier(inventory.root_key, relative, salt)
            if salt > 1_000_000:
                raise IngestError("source_invalid")
        used.add(value)
        result[key] = value
    return result


def _group_path(rows: Sequence[Mapping[str, Any]]) -> str | None:
    paths = {
        item.get("metadata", {}).get("elrag_path") if isinstance(item, Mapping)
        and isinstance(item.get("metadata"), Mapping) else None
        for item in rows
    }
    return next(iter(paths)) if len(paths) == 1 and isinstance(next(iter(paths)), str) else None


def _group_hash(rows: Sequence[Mapping[str, Any]]) -> str | None:
    values = {
        item.get("metadata", {}).get("elrag_sha256") if isinstance(item, Mapping)
        and isinstance(item.get("metadata"), Mapping) else None
        for item in rows
    }
    return next(iter(values)) if len(values) == 1 and isinstance(next(iter(values)), str) else None


def _group_pipeline(rows: Sequence[Mapping[str, Any]]) -> tuple[str | None, str | None]:
    parsers = {
        item.get("metadata", {}).get("elrag_parser") if isinstance(item, Mapping)
        and isinstance(item.get("metadata"), Mapping) else None
        for item in rows
    }
    splitters = {
        item.get("metadata", {}).get("elrag_splitter") if isinstance(item, Mapping)
        and isinstance(item.get("metadata"), Mapping) else None
        for item in rows
    }
    return (
        next(iter(parsers)) if len(parsers) == 1 and isinstance(next(iter(parsers)), str) else None,
        next(iter(splitters)) if len(splitters) == 1 and isinstance(next(iter(splitters)), str) else None,
    )


def _complete_group(rows: Sequence[Mapping[str, Any]]) -> bool:
    """Require a complete, contiguous chunk set before no-op or rename use."""

    if not rows:
        return False
    counts: set[int] = set()
    ordinals: list[int] = []
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("metadata"), Mapping):
            return False
        metadata = row["metadata"]
        count = metadata.get("elrag_chunk_count")
        ordinal = metadata.get("elrag_ordinal")
        if type(count) is not int or count <= 0 or type(ordinal) is not int or ordinal < 0:
            return False
        counts.add(count)
        ordinals.append(ordinal)
    if len(counts) != 1:
        return False
    count = next(iter(counts))
    return count == len(rows) and sorted(ordinals) == list(range(count))


def _grouped(rows: Sequence[Mapping[str, Any]], root_key: str):
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        metadata = row.get("metadata")
        if not isinstance(metadata, Mapping):
            continue
        if metadata.get("elrag_ingest_v") != 1 or metadata.get("elrag_root") != root_key:
            continue
        source_id = metadata.get("elrag_source")
        if isinstance(source_id, str):
            groups[source_id].append(dict(row))
    return dict(groups)


def _safe_existing_path(root: Path, relative: str) -> bool:
    """Return true unless a missing path is proven safe for rename/prune."""
    try:
        root_info = root.lstat()
        if (
            stat.S_ISLNK(root_info.st_mode)
            or getattr(root_info, "st_file_attributes", 0) & 0x400
            or not stat.S_ISDIR(root_info.st_mode)
        ):
            return True
        raw = os.fspath(relative)
        if os.path.isabs(raw) or re.match(r"^[A-Za-z]:", raw):
            return True
        normalized = _relative(raw)
        parts = PurePosixPath(normalized).parts
        if not parts or any(part in {"", ".", ".."} for part in parts):
            return True
        candidate = root.joinpath(*parts)
        # A present regular, special, linked or broken-linked path is not a
        # deletion/rename proof.  lstat is used throughout; a permission
        # failure is conservatively treated as present.
        current = root
        for part in parts[:-1]:
            current = current / part
            try:
                info = current.lstat()
            except FileNotFoundError:
                break
            except (PermissionError, OSError):
                return True
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                return True
            if not stat.S_ISDIR(info.st_mode):
                return True
        try:
            candidate.lstat()
        except FileNotFoundError:
            return False
        except (PermissionError, OSError):
            return True
        return True
    except (OSError, RuntimeError, TypeError, ValueError):
        return True


def _stable_root(inventory: Any) -> bool:
    """Return true only while the parser's physical root is unchanged."""

    try:
        physical = _physical_root(inventory.root)
        return _root_key(physical) == str(inventory.root_key)
    except (IngestError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _exact_group_path(source: Any, rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the stored locator has the same spelling as this source."""

    stored = _group_path(rows)
    return isinstance(stored, str) and stored == _relative(source.relative_path)


def _group_matches(source: Any, source_id: str, rows: Sequence[Mapping[str, Any]], root_key: str) -> bool:
    if not rows or not isinstance(source.raw_sha256, str) or not _HEX64.fullmatch(source.raw_sha256):
        return False
    version = _hash_json(["elrag-version-1", source_id, source.raw_sha256.lower(), source.parser_stamp])
    expected_path = _compare_key(source.relative_path)
    for row in rows:
        metadata = row.get("metadata", {})
        if not isinstance(metadata, Mapping):
            return False
        if (
            metadata.get("elrag_ingest_v") != 1
            or metadata.get("elrag_root") != root_key
            or metadata.get("elrag_source") != source_id
            or metadata.get("elrag_version") != version
            or metadata.get("elrag_sha256") != source.raw_sha256.lower()
            or metadata.get("elrag_parser") != source.parser_stamp
            or metadata.get("elrag_splitter") != source.splitter_stamp
            or _compare_key(metadata.get("elrag_path", "")) != expected_path
        ):
            return False
    return True


def _metadata_records(inventory: Any, source: Any, source_id: str, chunks: Sequence[Any]):
    """Convert parser chunks without rewriting their locked metadata schema."""
    if not isinstance(source.raw_sha256, str) or not _HEX64.fullmatch(source.raw_sha256):
        raise IngestError("source_changed")
    records = []
    seen: set[str] = set()
    for chunk in chunks:
        identifier = str(chunk.id)
        text = chunk.text
        metadata = dict(chunk.metadata)
        if identifier in seen or not isinstance(text, str) or not text:
            raise IngestError("id_collision" if identifier in seen else "source_invalid")
        seen.add(identifier)
        if metadata.get("elrag_ingest_v") != 1:
            raise IngestError("source_invalid")
        if metadata.get("elrag_root") != str(inventory.root_key) or metadata.get("elrag_source") != source_id:
            raise IngestError("source_invalid")
        if metadata.get("elrag_sha256") != source.raw_sha256.lower():
            raise IngestError("source_invalid")
        if any(not isinstance(value, (str, int, float, bool)) for value in metadata.values()):
            raise IngestError("source_invalid")
        records.append({"id": identifier, "text": text, "metadata": metadata})
    return records


def _vector(value: Any) -> list[float]:
    try:
        values = value.tolist() if hasattr(value, "tolist") else list(value)
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in values):
            raise IngestError("embedding_failed")
        result = [float(item) for item in values]
    except IngestError:
        raise
    except (TypeError, ValueError, OverflowError) as error:
        raise IngestError("embedding_failed") from error
    if not result or any(
        isinstance(item, bool) or not math.isfinite(item) or abs(item) > _MAX_NATIVE_FLOAT32
        for item in result
    ):
        raise IngestError("embedding_failed")
    return result


def _embed(records: Sequence[Mapping[str, Any]], provider: Any, dimension: int | None):
    if not callable(provider):
        raise IngestError("embedding_failed")
    output = []
    for record in records:
        try:
            vector = _vector(provider(record["text"]))
        except IngestError:
            raise
        except Exception as error:
            raise IngestError("embedding_failed") from error
        if dimension is None:
            dimension = len(vector)
        if len(vector) != dimension:
            raise IngestError("embedding_failed")
        output.append({
            "id": record["id"], "text": record["text"],
            "metadata": record["metadata"], "embedding": vector,
        })
    return output, dimension


def _base_model(value: str) -> str:
    value = value.strip().casefold()
    return value[:-7] if value.endswith(":latest") else value


def _cloud_name(value: Any) -> bool:
    return any(token in _CLOUD_TERMS for token in re.split(r"[^a-z0-9]+", str(value).casefold()))


def _loopback(value: Any) -> bool:
    if value in (None, "", False):
        return True
    text = str(value).casefold().strip()
    if "://" in text:
        from urllib.parse import urlparse
        try:
            text = urlparse(text).hostname or ""
        except ValueError:
            return False
    return text in {"localhost", "127.0.0.1", "::1", "[::1]"}


class _OllamaEmbedder:
    """Raw loopback transport so remote tag fields are not dropped by ollama."""

    def __init__(self, model: str):
        client = None
        try:
            import httpx
            client = httpx.Client(
                base_url="http://127.0.0.1:11434", trust_env=False,
                follow_redirects=False, timeout=30.0,
            )
        except ImportError as error:
            raise IngestError("embedding_provider_unavailable") from error
        except Exception as error:
            raise IngestError("embedding_provider_unavailable") from error
        self._client = client
        self.model = model
        try:
            response = self._client.get("/api/tags")
            if response.status_code != 200:
                raise IngestError("embedding_provider_unavailable")
            body = response.json()
            models = body.get("models") if isinstance(body, Mapping) else None
        except IngestError:
            self.close()
            raise
        except Exception as error:
            self.close()
            raise IngestError("embedding_provider_unavailable") from error
        match = None
        if isinstance(models, list):
            for item in models:
                if not isinstance(item, Mapping):
                    continue
                names = (item.get("name"), item.get("model"))
                if not any(isinstance(name, str) and _base_model(name) == _base_model(model) for name in names):
                    continue
                if _cloud_name(item.get("name")) or _cloud_name(item.get("model")):
                    self.close()
                    raise IngestError("remote_provider")
                # The official tags response exposes these fields even for a
                # loopback server.  Their presence means the selected model
                # is routed upstream; do not trust a loopback-looking value.
                if item.get("remote_model") not in (None, "") or item.get("remote_host") not in (None, ""):
                    self.close()
                    raise IngestError("remote_provider")
                if (
                    isinstance(item.get("digest"), str)
                    and re.fullmatch(r"(?:sha256:)?[0-9a-fA-F]{64}", item.get("digest").strip())
                    and type(item.get("size")) is int and item.get("size") > 0
                ):
                    match = item
                    break
        if match is None:
            self.close()
            raise IngestError("embedding_model_unavailable")

    def __call__(self, text: str) -> list[float]:
        try:
            response = self._client.post("/api/embeddings", json={"model": self.model, "prompt": text})
            if response.status_code != 200:
                raise IngestError("embedding_failed")
            body = response.json()
            return _vector(body.get("embedding") if isinstance(body, Mapping) else None)
        except IngestError:
            raise
        except Exception as error:
            raise IngestError("embedding_failed") from error

    def close(self):
        try:
            self._client.close()
        except Exception:
            pass


def _expected(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(row["id"]): dict(row.get("metadata", {}))
        for row in rows if isinstance(row.get("id"), str) and isinstance(row.get("metadata"), Mapping)
    }


def _payload(selection, model, root_key, source_id, expected, upserts, updates, deletes, dimension):
    return {
        "schema": 1,
        "selection": dict(selection),
        "embedding_model": model,
        "root_key": str(root_key),
        "source_id": str(source_id),
        "expected": expected,
        "upserts": list(upserts),
        "updates": list(updates),
        "deletes": [str(value) for value in deletes],
        "dimension": dimension,
    }


def _normalise_selection(path: Any, name: str | None = None):
    try:
        return _read_selection(path, name)
    except ChromaAccessError as error:
        raise IngestError(error.code) from error
    except Exception as error:
        raise _static_error(error, "invalid_argument") from error


def _prepare_records(inventory: Any, source: Any, source_id: str):
    try:
        chunks = prepare_source(source, source_id)
        return _metadata_records(inventory, source, source_id, chunks)
    except IngestError:
        raise
    except Exception as error:
        raise _static_error(error, "source_invalid") from error


def _rename_pairs(inventory: Any, sources: Sequence[Any], ids: Mapping[str, str], groups: Mapping[str, Sequence[Mapping[str, Any]]], includes, excludes):
    if not bool(getattr(inventory, "complete", False)) or not _stable_root(inventory):
        return {}
    current = {_compare_key(source.relative_path) for source in sources}
    new_by_key: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for source in sources:
        sid = ids[_compare_key(source.relative_path)]
        if sid in groups or not isinstance(source.raw_sha256, str) or not _HEX64.fullmatch(source.raw_sha256):
            continue
        new_by_key[(source.raw_sha256.lower(), str(source.parser_stamp), str(source.splitter_stamp))].append(sid)
    old_by_key: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    root = Path(inventory.root)
    for sid, rows in groups.items():
        old_path = _group_path(rows)
        parser, splitter = _group_pipeline(rows)
        digest = _group_hash(rows)
        if (
            not old_path
            or not parser
            or not splitter
            or not isinstance(digest, str)
            or not _HEX64.fullmatch(digest)
        ):
            continue
        if _compare_key(old_path) in current or not path_in_scope(old_path, includes, excludes):
            continue
        if _safe_existing_path(root, old_path):
            continue
        old_by_key[(digest, str(parser), str(splitter))].append(sid)
    pairs: dict[str, str] = {}
    for key, new_ids in new_by_key.items():
        old_ids = old_by_key.get(key, [])
        if len(new_ids) == 1 and len(old_ids) == 1 and _complete_group(groups[old_ids[0]]):
            pairs[new_ids[0]] = old_ids[0]
    return pairs


def _rename_updates(source: Any, old_rows: Sequence[Mapping[str, Any]]):
    # The parser has already verified this exact path immediately before the
    # native publication.  Resolving again here could follow a replacement
    # link/reparse point between verification and metadata construction.
    absolute = str(Path(str(source.absolute_path)))
    return [
        {
            "id": row["id"],
            "metadata": dict(row["metadata"]) | {
                "elrag_path": _relative(source.relative_path),
                "file_name": absolute,
                "modification_time": float(source.mtime),
            },
        }
        for row in old_rows
    ]


def scan(root, *, includes=(), excludes=()):
    inventory = scan_sources(root, includes, excludes)
    files = len(inventory.sources)
    chunks = 0
    errors = int(inventory.errors)
    ids = _source_ids(inventory, inventory.sources)
    for source in inventory.sources:
        # scan_sources already counted an unreadable/unstable fingerprint;
        # do not turn that same source into a second parser error.
        if source.raw_sha256 is None:
            continue
        try:
            chunks += len(_prepare_records(inventory, source, ids[_compare_key(source.relative_path)]))
        except IngestError:
            errors += 1
    return {"files": files, "chunks": chunks, "errors": errors}


def _result():
    return {"unchanged": 0, "added": 0, "replaced": 0, "renamed": 0, "pruned": 0, "retained": 0, "errors": 0}


def _native_inventory(inventory: Any, store: Any, collection: Any, embedding_model: str):
    """Capture one frozen native inventory for both preview and publication."""

    requested = _normalise_selection(store, collection)
    try:
        inventory_result = _run_operation(
            "ingest_inventory", requested,
            root_key=inventory.root_key, embedding_model=embedding_model,
        )
    except ChromaAccessError as error:
        raise IngestError(error.code) from error
    except IngestError:
        raise
    except Exception as error:
        raise _static_error(error, "native_failed") from error
    if not isinstance(inventory_result, Mapping):
        raise IngestError("native_failed")
    selection = inventory_result.get("selection")
    rows = inventory_result.get("rows", [])
    if not isinstance(rows, list):
        raise IngestError("native_failed")
    groups = _grouped(rows, str(inventory.root_key))
    dimension = inventory_result.get("dimension")
    if dimension is not None and (type(dimension) is not int or dimension <= 0):
        raise IngestError("native_failed")
    if not isinstance(selection, Mapping):
        raise IngestError("native_failed")
    return dict(selection), groups, dimension


def _plan_source(
    inventory: Any,
    source: Any,
    source_id: str,
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    pairs: Mapping[str, str],
):
    """Classify one source and parse only when reconciliation needs chunks."""

    existing_id = pairs.get(source_id, source_id)
    existing = list(groups.get(existing_id, ()))
    if source.raw_sha256 is None:
        return {
            "kind": "scan_error",
            "source_id": source_id,
            "existing_id": existing_id,
            "existing": existing,
            "records": None,
        }
    if source_id in pairs:
        return {
            "kind": "rename",
            "source_id": source_id,
            "existing_id": existing_id,
            "existing": existing,
            "records": None,
        }
    if existing and _complete_group(existing) and _group_matches(
        source, source_id, existing, str(inventory.root_key)
    ):
        return {
            "kind": "unchanged" if _exact_group_path(source, existing) else "metadata_rename",
            "source_id": source_id,
            "existing_id": existing_id,
            "existing": existing,
            "records": None,
        }
    try:
        records = _prepare_records(inventory, source, source_id)
    except IngestError as error:
        return {
            "kind": "invalid",
            "source_id": source_id,
            "existing_id": existing_id,
            "existing": existing,
            "records": None,
            "error": error,
        }
    if not records:
        return {
            "kind": "invalid",
            "source_id": source_id,
            "existing_id": existing_id,
            "existing": existing,
            "records": None,
            "error": IngestError("source_invalid"),
        }
    return {
        "kind": "replace" if existing else "add",
        "source_id": source_id,
        "existing_id": existing_id,
        "existing": existing,
        "records": records,
    }


def _retain_plan(
    output: dict[str, int], plan: Mapping[str, Any], handled: set[str], *, count_error: bool = True,
):
    if count_error:
        output["errors"] += 1
    existing_id = str(plan["existing_id"])
    if plan["existing"]:
        output["retained"] += 1
        handled.add(existing_id)


def _apply_rename(
    inventory: Any,
    selection: Mapping[str, Any],
    embedding_model: str,
    plan: Mapping[str, Any],
):
    """Verify a rename candidate immediately before native metadata updates."""

    source = plan["source"]
    old_rows = plan["existing"]
    old_path = _group_path(old_rows)
    requires_absence = plan["kind"] == "rename"
    if not isinstance(old_path, str):
        return False
    if requires_absence and _safe_existing_path(Path(inventory.root), old_path):
        return False
    # Both checks deliberately happen after all preparation and directly before
    # constructing the payload submitted to the guarded native operation.
    verify_source(source)
    if requires_absence and _safe_existing_path(Path(inventory.root), old_path):
        return False
    payload = _payload(
        selection, embedding_model, inventory.root_key, str(plan["existing_id"]),
        _expected(old_rows), [], _rename_updates(source, old_rows), [], plan["dimension"],
    )
    try:
        _run_operation("ingest_apply", selection, payload=payload)
    except ChromaAccessError as error:
        raise IngestError(error.code) from error
    return True


def _prune_or_retain(
    inventory: Any,
    selection: Mapping[str, Any],
    embedding_model: str,
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
    handled: set[str],
    includes,
    excludes,
    prune: bool,
    dry_run: bool,
    dimension: int | None,
    output: dict[str, int],
):
    can_prune = bool(prune and inventory.complete and int(inventory.errors) == 0)
    for source_id, old_rows in groups.items():
        if source_id in handled:
            continue
        old_path = _group_path(old_rows)
        if not can_prune or not isinstance(old_path, str) or not path_in_scope(old_path, includes, excludes):
            output["retained"] += 1
            continue
        if not _stable_root(inventory):
            output["retained"] += 1
            can_prune = False
            continue
        # A true result means present, linked, invalid or otherwise unclear;
        # only a proven lexical absence can authorize a delete.
        if _safe_existing_path(Path(inventory.root), old_path):
            output["retained"] += 1
            continue
        if not _stable_root(inventory):
            output["retained"] += 1
            can_prune = False
            continue
        payload = _payload(
            selection, embedding_model, inventory.root_key, str(source_id),
            _expected(old_rows), [], [], [row["id"] for row in old_rows], dimension,
        )
        if dry_run:
            output["pruned"] += 1
            continue
        try:
            _run_operation("ingest_apply", selection, payload=payload)
        except ChromaAccessError as error:
            raise IngestError(error.code) from error
        output["pruned"] += 1


def sync(root, store, collection, embedding_model, *, includes=(), excludes=(), dry_run=False, prune=False, embed=None):
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise IngestError("embedding_model")
    inventory = scan_sources(root, includes, excludes)
    output = _result()
    output["errors"] = int(inventory.errors)
    # Preview and publication intentionally share the exact frozen native
    # inventory and planner.  Dry-run never constructs an embedder or calls an
    # apply operation, but it still validates the selected destination.
    selection, groups, dimension = _native_inventory(inventory, store, collection, embedding_model)
    ids = _source_ids(inventory, inventory.sources, groups)
    pairs = _rename_pairs(inventory, inventory.sources, ids, groups, includes, excludes)
    handled: set[str] = set()
    provider = embed
    try:
        for source in inventory.sources:
            key = _compare_key(source.relative_path)
            source_id = ids[key]
            plan = _plan_source(inventory, source, source_id, groups, pairs)
            plan = {**plan, "source": source, "dimension": dimension}
            kind = plan["kind"]
            if kind == "unchanged":
                output["unchanged"] += 1
                handled.add(str(plan["existing_id"]))
                continue
            if kind in {"rename", "metadata_rename"}:
                if dry_run:
                    output["renamed"] += 1
                    handled.add(str(plan["existing_id"]))
                    continue
                try:
                    published = _apply_rename(inventory, selection, embedding_model, plan)
                except IngestError as error:
                    if error.code not in _SOURCE_RACE_CODES:
                        raise
                    output["errors"] += 1
                    if plan["existing"]:
                        output["retained"] += 1
                        handled.add(str(plan["existing_id"]))
                    continue
                if published:
                    output["renamed"] += 1
                    handled.add(str(plan["existing_id"]))
                    continue
                # A rename candidate became present/unclear after the frozen
                # inventory.  Treat it as a normal independent source and
                # retain the old group; never infer a destructive move.
                if kind == "rename":
                    plan = _plan_source(inventory, source, source_id, groups, {})
                    plan = {**plan, "source": source, "dimension": dimension}
                    kind = plan["kind"]
                else:
                    _retain_plan(output, {**plan, "error": IngestError("source_changed")}, handled)
                    continue
            if kind == "invalid":
                _retain_plan(output, plan, handled)
                continue
            if kind == "scan_error":
                _retain_plan(output, plan, handled, count_error=False)
                continue
            records = plan["records"]
            if dry_run:
                output["replaced" if kind == "replace" else "added"] += 1
                handled.add(str(plan["existing_id"] if kind == "replace" else source_id))
                continue
            if provider is None:
                provider = _OllamaEmbedder(embedding_model)
            upserts, source_dimension = _embed(records, provider, dimension)
            # Verify after embedding and immediately before handing the exact
            # operation to the journal/native boundary.
            verify_source(source)
            upsert_ids = {item["id"] for item in upserts}
            stale = [row["id"] for row in plan["existing"] if row["id"] not in upsert_ids]
            payload = _payload(
                selection, embedding_model, inventory.root_key, source_id,
                _expected(plan["existing"]), upserts, [], stale, source_dimension,
            )
            try:
                _run_operation("ingest_apply", selection, payload=payload)
            except ChromaAccessError as error:
                raise IngestError(error.code) from error
            output["replaced" if plan["existing"] else "added"] += 1
            handled.add(str(plan["existing_id"] if plan["existing"] else source_id))
            dimension = source_dimension
        _prune_or_retain(
            inventory, selection, embedding_model, groups, handled,
            includes, excludes, prune, dry_run, dimension, output,
        )
        return output
    finally:
        if isinstance(provider, _OllamaEmbedder):
            provider.close()


def recover(store):
    requested = _normalise_selection(store)
    try:
        result = _run_operation("ingest_recover", requested)
    except ChromaAccessError as error:
        raise IngestError(error.code) from error
    except IngestError:
        raise
    except Exception as error:
        raise _static_error(error, "native_failed") from error
    if not isinstance(result, Mapping) or not isinstance(result.get("recovered"), bool):
        raise IngestError("native_failed")
    return {"recovered": result["recovered"]}


class _ArgumentFailure(Exception):
    """Private parse failure; argparse must not echo user-supplied values."""


class _SafeArgumentParser(argparse.ArgumentParser):
    def error(self, _message):
        raise _ArgumentFailure


def _parser() -> argparse.ArgumentParser:
    parser = _SafeArgumentParser(prog="chroma_ingest.py")
    commands = parser.add_subparsers(
        dest="command", required=True, parser_class=_SafeArgumentParser,
    )
    scan_parser = commands.add_parser("scan")
    scan_parser.add_argument("root")
    scan_parser.add_argument("--include", action="append", default=[])
    scan_parser.add_argument("--exclude", action="append", default=[])
    sync_parser = commands.add_parser("sync")
    sync_parser.add_argument("root")
    sync_parser.add_argument("--store", required=True)
    sync_parser.add_argument("--collection", required=True)
    sync_parser.add_argument("--embedding-model", required=True)
    sync_parser.add_argument("--include", action="append", default=[])
    sync_parser.add_argument("--exclude", action="append", default=[])
    sync_parser.add_argument("--dry-run", action="store_true")
    sync_parser.add_argument("--prune", action="store_true")
    recover_parser = commands.add_parser("recover")
    recover_parser.add_argument("--store", required=True)
    return parser


def _print(value: Mapping[str, Any], code: int = 0) -> int:
    print(json.dumps(dict(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return code


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "scan":
            return _print(scan(args.root, includes=args.include, excludes=args.exclude))
        if args.command == "sync":
            return _print(sync(
                args.root, args.store, args.collection, args.embedding_model,
                includes=args.include, excludes=args.exclude,
                dry_run=args.dry_run, prune=args.prune,
            ))
        if args.command == "recover":
            return _print(recover(args.store))
        return _print({"error": "invalid_argument"}, 2)
    except _ArgumentFailure:
        return _print({"error": "invalid_argument"}, 2)
    except (IngestError, ChromaAccessError) as error:
        return _print({"error": getattr(error, "code", "ingest_failed")}, 1)
    except KeyboardInterrupt:
        return _print({"error": "ingest_failed"}, 1)
    except Exception:
        return _print({"error": "ingest_failed"}, 1)


__all__ = [
    "IngestError", "main", "recover", "scan", "sync",
]


if __name__ == "__main__":
    raise SystemExit(main())
