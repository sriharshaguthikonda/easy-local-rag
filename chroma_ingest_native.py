"""Native Chroma reconciliation, used only in the guarded operation process."""

import hashlib
import math
import os
from pathlib import Path, PurePosixPath
import re

import numpy as np

import chroma_hybrid_retrieval as hybrid
from chroma_ingest_state import StateError, clear, load, save
from embedding_contract import EmbeddingContractError, validate_embedding_compatibility
from ingest_documents import (
    IngestError,
    SourceFile,
    _hash_json,
    chunk_identifier,
    root_matches,
    source_is_absent,
    verify_source,
)

_MAX_BATCH = 128
_MAX_CHUNKS = 1024
_MAX_FLOAT32 = 3.4028234663852886e38
_HEX = re.compile(r"[0-9a-f]{64}")
_PAYLOAD_KEYS = {
    "schema", "selection", "embedding_model", "root_key", "source_id",
    "expected", "upserts", "updates", "deletes", "dimension",
}
_HASH_KEYS = ("elrag_root", "elrag_source", "elrag_version", "elrag_sha256", "elrag_chunk_sha256")
_TEXT_KEYS = ("elrag_path", "elrag_parser", "elrag_splitter", "elrag_locator", "file_name")
_INT_KEYS = ("elrag_ordinal", "elrag_offset", "elrag_end")


def _digest(value):
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _valid_number(value, maximum=math.inf):
    if type(value) is int:
        return -(2**63) <= value < 2**63 and -maximum <= value <= maximum
    return type(value) is float and math.isfinite(value) and abs(value) <= maximum


def _scalar(value):
    return isinstance(value, (str, bool)) or _valid_number(value)


def _valid_row(identifier, metadata, root_key, source_id=None):
    if not _digest(identifier) or not isinstance(metadata, dict):
        return False
    if any(not isinstance(k, str) or not _scalar(v) for k, v in metadata.items()):
        return False
    if type(metadata.get("elrag_ingest_v")) is not int or metadata["elrag_ingest_v"] != 1:
        return False
    if metadata.get("elrag_root") != root_key:
        return False
    if source_id is not None and metadata.get("elrag_source") != source_id:
        return False
    if any(not _digest(metadata.get(key)) for key in _HASH_KEYS):
        return False
    if any(not isinstance(metadata.get(key), str) or not metadata[key] for key in _TEXT_KEYS):
        return False
    if any(type(metadata.get(key)) is not int or metadata[key] < 0 for key in _INT_KEYS):
        return False
    count = metadata.get("elrag_chunk_count")
    if type(count) is not int or not metadata["elrag_ordinal"] < count <= _MAX_CHUNKS:
        return False
    if not _valid_number(metadata.get("modification_time")) or metadata["elrag_end"] <= metadata["elrag_offset"]:
        return False
    version = _hash_json(["elrag-version-1", metadata["elrag_source"], metadata["elrag_sha256"],
                          metadata["elrag_parser"]])
    return metadata["elrag_version"] == version and identifier == chunk_identifier(metadata)


def _where(root_key, **fields):
    return {"$and": [{"elrag_ingest_v": 1}, {"elrag_root": root_key}, *({k: v} for k, v in fields.items())]}


def _metadata_rows(response, root_key, source_id=None):
    result = {}
    for identifier, metadata in zip(response["ids"], response["metadatas"], strict=True):
        if identifier in result or not _valid_row(identifier, metadata, root_key, source_id):
            raise IngestError("ownership_conflict")
        result[identifier] = metadata
    return result


def _open(selection, model):
    collection, identity = hybrid._reader_collection(selection)
    try:
        validate_embedding_compatibility(collection, model, for_write=True)
    except EmbeddingContractError as error:
        raise IngestError("embedding_model") from error
    details = hybrid._describe_collection(collection, identity)
    frozen = {
        **selection, "tenant": details["tenant"], "database": details["database"],
        "expected_id": details["id"], "expected_file_identity": list(details["file_identity"]),
    }
    return collection, frozen


def _dimension(collection):
    dimension = collection.get_model().dimension
    if dimension is not None and (type(dimension) is not int or dimension <= 0):
        raise IngestError("incompatible")
    return dimension


def _inventory(selection, root_key, embedding_model):
    if not _digest(root_key):
        raise IngestError("invalid_argument")
    collection, frozen = _open(selection, embedding_model)
    where = _where(root_key)
    rows = {}
    while True:
        page = _metadata_rows(collection.get(where=where, limit=512, offset=len(rows), include=["metadatas"]), root_key)
        if rows.keys() & page.keys():
            raise IngestError("changed")
        rows.update(page)
        if len(page) < 512:
            break
    return {"selection": frozen, "dimension": _dimension(collection),
            "rows": [{"id": identifier, "metadata": metadata} for identifier, metadata in rows.items()]}


def _content_matches(text, metadata):
    return isinstance(text, str) and len(text) == metadata["elrag_end"] - metadata["elrag_offset"] and (
        hashlib.sha256(text.encode("utf-8")).hexdigest() == metadata["elrag_chunk_sha256"]
    )


def _same_metadata(observed, planned):
    if observed == planned:
        return True
    if observed is None or planned is None or observed.keys() != planned.keys():
        return False
    # Chroma's Rust metadata round trip can move a float timestamp by one
    # representable value. Hashes, locators and all identity fields stay exact.
    return all(
        value == planned[key] or (
            key == "modification_time"
            and type(value) is type(planned[key]) is float
            and abs(value - planned[key]) <= max(math.ulp(value), math.ulp(planned[key]))
        )
        for key, value in observed.items()
    )


def _operation(payload, selection):
    if not isinstance(payload, dict) or set(payload) != _PAYLOAD_KEYS or type(payload["schema"]) is not int:
        raise IngestError("invalid_recovery_payload")
    if payload["schema"] != 1 or payload["selection"] != selection:
        raise IngestError("invalid_recovery_payload")
    root_key, source_id = payload["root_key"], payload["source_id"]
    dimension = payload["dimension"]
    expected, deletes = payload["expected"], payload["deletes"]
    if (not _digest(root_key) or not _digest(source_id) or not isinstance(expected, dict)
            or len(expected) > _MAX_CHUNKS or not isinstance(deletes, list)):
        raise IngestError("invalid_recovery_payload")
    if dimension is not None and (type(dimension) is not int or dimension <= 0):
        raise IngestError("invalid_recovery_payload")
    if any(not _valid_row(i, m, root_key, source_id) for i, m in expected.items()):
        raise IngestError("invalid_recovery_payload")
    if any(not _digest(i) or i not in expected for i in deletes) or len(set(deletes)) != len(deletes):
        raise IngestError("invalid_recovery_payload")

    new_metadata = {}
    for name, fields in (("upserts", {"id", "text", "metadata", "embedding"}), ("updates", {"id", "metadata"})):
        items = payload[name]
        if not isinstance(items, list) or len(items) > _MAX_CHUNKS:
            raise IngestError("invalid_recovery_payload")
        for item in items:
            if not isinstance(item, dict) or set(item) != fields:
                raise IngestError("invalid_recovery_payload")
            identifier, metadata = item["id"], item["metadata"]
            if not _valid_row(identifier, metadata, root_key, source_id) or identifier in new_metadata or identifier in deletes:
                raise IngestError("invalid_recovery_payload")
            if name == "updates" and (identifier not in expected or
                    metadata["elrag_chunk_sha256"] != expected[identifier]["elrag_chunk_sha256"]):
                raise IngestError("invalid_recovery_payload")
            if name == "upserts":
                vector = item["embedding"]
                if (not _content_matches(item["text"], metadata) or not isinstance(vector, list)
                        or len(vector) != dimension or any(not _valid_number(v, _MAX_FLOAT32) for v in vector)):
                    raise IngestError("invalid_recovery_payload")
            new_metadata[identifier] = metadata
    final = {identifier: metadata for identifier, metadata in expected.items() if identifier not in deletes}
    final.update(new_metadata)
    paths = {metadata["elrag_path"] for metadata in final.values()}
    if len(paths) > 1 or len(final) > _MAX_CHUNKS or not (new_metadata or deletes):
        raise IngestError("invalid_recovery_payload")
    if final and (
        any(metadata["elrag_chunk_count"] != len(final) for metadata in final.values())
        or {metadata["elrag_ordinal"] for metadata in final.values()} != set(range(len(final)))
    ):
        raise IngestError("invalid_recovery_payload")
    return expected, final, next(iter(paths), None)


def _batches(items, size):
    for offset in range(0, len(items), size):
        yield items[offset:offset + size]


def _verified_vectors(collection, upserts, limit):
    """Compare the published vectors in Chroma's native float32 representation."""
    verified = set()
    for batch in _batches(upserts, limit):
        proposed = {row["id"]: row["embedding"] for row in batch}
        rows = collection.get(ids=list(proposed), include=["embeddings"])
        for identifier, observed in zip(rows["ids"], rows["embeddings"], strict=True):
            if identifier in proposed and np.array_equal(
                np.asarray(proposed[identifier], dtype=np.float32),
                np.asarray(observed, dtype=np.float32),
            ):
                verified.add(identifier)
    return verified


def _verify_rows(collection, payload, expected, final, path, limit, *, phase):
    root_key, source_id = payload["root_key"], payload["source_id"]
    where = _where(root_key, elrag_source=source_id)
    # Recovery may observe a full replacement beside all old chunks.
    maximum = 2 * _MAX_CHUNKS + 1
    grouped = _metadata_rows(collection.get(where=where, limit=maximum, include=["metadatas"]),
                             root_key, source_id)
    if path is not None:
        at_path = collection.get(where=_where(root_key, elrag_path=path), limit=maximum, include=["metadatas"])
        if any(m.get("elrag_source") != source_id for m in _metadata_rows(at_path, root_key).values()):
            raise IngestError("ownership_conflict")
    all_ids = sorted(expected.keys() | final.keys())
    if grouped.keys() - set(all_ids):
        raise IngestError("changed")
    native = {}
    for ids in _batches(all_ids, limit):
        result = collection.get(ids=ids, include=["documents", "metadatas"])
        for identifier, text, metadata in zip(result["ids"], result["documents"], result["metadatas"], strict=True):
            if not _valid_row(identifier, metadata, root_key, source_id) or not _content_matches(text, metadata):
                raise IngestError("id_collision")
            native[identifier] = metadata
    if native != grouped:
        raise IngestError("changed")
    for identifier in all_ids:
        before, after, observed = expected.get(identifier), final.get(identifier), native.get(identifier)
        allowed = (before, after) if phase == "replay" else (before,) if phase == "preflight" else (after,)
        if not any(_same_metadata(observed, metadata) for metadata in allowed):
            raise IngestError("recovery_conflict" if phase == "replay" else "changed")
    return native


def _verify_source_guard(payload, expected, final, guard):
    """Check the live source state at the native publication boundary."""
    if not isinstance(guard, dict) or set(guard) != {"root", "fingerprint"}:
        raise IngestError("invalid_source_guard")
    if not isinstance(guard["root"], str) or not Path(guard["root"]).is_absolute():
        raise IngestError("invalid_source_guard")
    root = Path(guard["root"])
    root_key = payload["root_key"]
    if not root_matches(root, root_key):
        raise IngestError("source_changed")

    fingerprint = guard["fingerprint"]
    current_path = None
    if final:
        fields = {"root_identity", "file_identity", "size", "mtime_ns"}
        if not isinstance(fingerprint, dict) or set(fingerprint) != fields:
            raise IngestError("invalid_source_guard")
        for key in ("root_identity", "file_identity"):
            identity = fingerprint[key]
            if (not isinstance(identity, list) or len(identity) != 2
                    or any(type(value) is not int for value in identity)):
                raise IngestError("invalid_source_guard")
        if (type(fingerprint["size"]) is not int or fingerprint["size"] < 0
                or type(fingerprint["mtime_ns"]) is not int):
            raise IngestError("invalid_source_guard")
        metadata = next(iter(final.values()))
        current_path = metadata["elrag_path"]
        source = SourceFile(
            root=root, root_key=root_key, relative_path=current_path,
            absolute_path=Path(metadata["file_name"]), raw_sha256=metadata["elrag_sha256"],
            mtime=metadata["modification_time"], parser_stamp=metadata["elrag_parser"],
            root_identity=tuple(fingerprint["root_identity"]),
            file_identity=tuple(fingerprint["file_identity"]),
            size=fingerprint["size"], mtime_ns=fingerprint["mtime_ns"],
        )
        verify_source(source)
    elif fingerprint is not None:
        raise IngestError("invalid_source_guard")

    if not final or payload["updates"]:
        previous = {(row["elrag_path"], row["file_name"]) for row in expected.values()}
        if len(previous) != 1:
            raise IngestError("invalid_source_guard")
        old_path, old_locator = previous.pop()
        if current_path is None or os.path.normcase(old_path) != os.path.normcase(current_path):
            candidate = root.joinpath(*PurePosixPath(old_path).parts)
            if Path(old_locator) != candidate or not source_is_absent(root, old_path):
                raise IngestError("source_present")
    if not root_matches(root, root_key):
        raise IngestError("source_changed")


def _apply(selection, payload, *, recovery, guard=None):
    if not selection.get("expected_id") or selection.get("expected_file_identity") is None:
        raise IngestError("invalid_recovery_payload")
    expected, final, path = _operation(payload, selection)
    collection, frozen = _open(selection, payload["embedding_model"])
    if selection != frozen:
        raise IngestError("changed")
    dimension = _dimension(collection)
    if dimension is not None and dimension != payload["dimension"]:
        raise IngestError("changed")
    limit = min(_MAX_BATCH, collection._client.get_max_batch_size())
    if limit <= 0:
        raise IngestError("incompatible")
    current = _verify_rows(collection, payload, expected, final, path, limit,
                           phase="replay" if recovery else "preflight")

    if not recovery:
        _verify_source_guard(payload, expected, final, guard)
        save(selection["path"], hybrid.state_root(), payload)
    upserts = payload["upserts"]
    if recovery:
        published = [row for row in upserts if _same_metadata(current.get(row["id"]), row["metadata"])]
        published_vectors = _verified_vectors(collection, published, limit)
        for row in published:
            identifier = row["id"]
            if identifier not in published_vectors and not _same_metadata(expected.get(identifier), row["metadata"]):
                raise IngestError("recovery_conflict")
        upserts = [row for row in upserts if row["id"] not in published_vectors]
    updates = [row for row in payload["updates"] if not _same_metadata(current.get(row["id"]), row["metadata"])]
    deletes = [identifier for identifier in payload["deletes"] if identifier in current]
    for batch in _batches(upserts, limit):
        collection.upsert(ids=[row["id"] for row in batch],
                          documents=[row["text"] for row in batch],
                          metadatas=[row["metadata"] for row in batch],
                          embeddings=[row["embedding"] for row in batch])
    for batch in _batches(updates, limit):
        collection.update(ids=[row["id"] for row in batch], metadatas=[row["metadata"] for row in batch])
    for ids in _batches(deletes, limit):
        collection.delete(ids=ids)
    verified, frozen = _open(selection, payload["embedding_model"])
    if selection != frozen or _dimension(verified) != payload["dimension"]:
        raise IngestError("changed")
    _verify_rows(verified, payload, expected, final, path, limit, phase="final")
    if len(_verified_vectors(verified, payload["upserts"], limit)) != len(payload["upserts"]):
        raise IngestError("changed")
    clear(selection["path"], hybrid.state_root())
    return {"applied": True}


def _recover(store):
    with hybrid._recovery_store_lock(store):
        payload = load(store, hybrid.state_root())
        if payload is None:
            return {"recovered": False}
        selection = payload.get("selection")
        if not isinstance(selection, dict) or selection.get("path") != store:
            raise IngestError("invalid_recovery_payload")
        _apply(selection, payload, recovery=True)
        return {"recovered": True}


def native_operation(operation, selection, **arguments):
    """Execute a private operation with the same fence as maintained reads."""
    try:
        if operation == "ingest_recover":
            return _recover(selection["path"])
        with hybrid.store_lock(selection["path"]):
            if operation == "ingest_inventory":
                return _inventory(selection, **arguments)
            if operation == "ingest_apply":
                return _apply(selection, arguments["payload"], recovery=False, guard=arguments.get("guard"))
        raise IngestError("invalid_operation")
    except StateError as error:
        raise IngestError("invalid_recovery_state") from error
