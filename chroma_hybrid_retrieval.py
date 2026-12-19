"""Independent lexical and vector reads of a consistent Chroma collection."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from chromadb.api.models.Collection import Collection
import numpy as np

import chroma_lexical_index as lexical
from embedding_contract import EmbeddingContractError, validate_embedding_compatibility
from hybrid_rank_fusion import METHODS as FUSION_METHODS, boost_scale, fuse_candidates


PAGE_SIZE = 512
MAX_CHUNK_BYTES = 512 * 1024
MAX_EVIDENCE_BYTES = 32 * 1024 * 1024
MAX_INDEX_BYTES = 2 * 1024**3
CAPTURE_SECONDS = 90
LOCK_SECONDS = 15
# One search may build the lexical index once and retry its capture a
# bounded number of times. The capture and lock bounds are unchanged.
MAX_CAPTURE_ATTEMPTS = lexical.MAX_ATTEMPTS
CAPTURE_PROCESS_TIMEOUT = (
    lexical.BUILD_SECONDS + MAX_CAPTURE_ATTEMPTS * (CAPTURE_SECONDS + LOCK_SECONDS) + 10
)
WHERE_UNPAGED_ROWS = 50_000
NO_CATALOG = "no-catalog"
NO_DIRECT_READ = "no-direct-read"
_RETRY = object()
_INGEST_OPERATIONS = frozenset({"ingest_inventory", "ingest_apply", "ingest_recover"})

# Chroma 1.5.9 embeds these SQL files only in its Rust bindings. The digests
# are from the matching release sources, verified against its native catalog.
RUST_159_MIGRATIONS = {
    ("metadb", 6): "352340cb5ffe1d2e2a44b3d6d2651128933f8f16479c7220692b52a19c9ad985",
    ("sysdb", 10): "38b8b08790d290caff0043129e71e983cb15c4cb0980773d8bb39d5855c1d5d6",
}
LOCAL_CHROMA_APIS = {"chromadb.api.rust.RustBindingsAPI", "chromadb.api.segment.SegmentAPI"}


class RetrievalError(RuntimeError):
    """A complete retrieval could not be produced."""


class _CandidateUnavailable(RetrievalError):
    """A candidate disappeared while the native result was being hydrated."""


class _HydratedDocumentMismatch(RetrievalError):
    """A native hydrated document disagreed with the persistent index."""


class ChromaAccessError(RetrievalError):
    """A local store operation failed with a safe, actionable diagnostic."""

    MESSAGES = {
        "missing_store": "Choose an existing Chroma directory or ingest documents to initialize a store, then retry.",
        "empty_collection": "The selected Chroma collection is empty. Ingest documents into it, then retry.",
        "missing_collection": "The selected Chroma collection is missing. Choose an existing collection or ingest documents into the intended collection, then retry.",
        "corrupt": "The selected directory does not contain a readable Chroma database. Choose a known-good store or restore a backup before retrying.",
        "incompatible": "The Chroma store schema differs from this installation. Use the Chroma version that initialized it, then retry.",
        "unavailable_store": "Chroma could not access the selected store. Check the local Chroma installation and store settings, then retry.",
        "permission": "Chroma cannot access the selected store. Check directory and database permissions, then retry.",
        "busy": "Timed out accessing the Chroma store. Let the other operation finish, then retry.",
        "chroma_search_timeout": "The Chroma search exceeded its time limit.",
        "recovery_pending": "A Chroma ingestion recovery is pending. Run `python chroma_ingest.py recover --store PATH`, then retry.",
        "changed": "The selected Chroma store or collection changed. Reconnect to the intended collection and retry.",
    }

    def __init__(self, code):
        self.code = code
        super().__init__(self.MESSAGES[code])


@dataclass(frozen=True)
class ChromaSelection:
    """Identity of a local collection without an in-process native handle."""

    path: str
    name: str
    id: str
    tenant: str
    database: str
    file_identity: tuple[int, int]
    requested_path: str | None = None

    def count(self):
        return _run_operation("count", persistent_selection(self))

    def get(self, *, limit, include):
        return _run_operation("get", persistent_selection(self), limit=limit, include=include)

    def validate(self):
        _run_operation("validate", persistent_selection(self))

    def validate_for_retrieval(self, embedding_model):
        _validate_for_retrieval(persistent_selection(self), embedding_model)


def canonical_store_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def state_root():
    """Per-account runtime state: lock files and the derived lexical index."""
    return Path(
        os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME")
        or (Path.home() / ".local" / "state")
    )


def _check_recovery_pending(path):
    """Fail closed when an ingestion recovery record fences this store."""
    from chroma_ingest_state import StateError, is_pending

    try:
        pending = is_pending(path, state_root())
    except StateError as error:
        # An unreadable or malformed recovery record is just as unsafe as a
        # valid record.  Do not let a broken fence become an access bypass.
        raise ChromaAccessError("recovery_pending") from error
    if pending:
        raise ChromaAccessError("recovery_pending")


@contextmanager
def _store_lock(path, *, fenced=True):
    """Serialize native readers and managed writers for the same store."""
    lock_dir = state_root() / "easy-local-rag" / "chroma-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(canonical_store_path(path).encode("utf-8")).hexdigest()
    with (lock_dir / f"{digest}.lock").open("a+b", buffering=0) as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

        deadline = time.monotonic() + LOCK_SECONDS
        while True:
            try:
                acquire()
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise ChromaAccessError("busy") from error
                time.sleep(0.05)
        if fenced:
            _check_recovery_pending(path)
        yield


@contextmanager
def store_lock(path):
    """Serialize native access and fence normal callers on pending recovery."""
    with _store_lock(path):
        yield


@contextmanager
def _recovery_store_lock(path):
    """Private lock for the explicit ingestion recovery/apply child only."""
    with _store_lock(path, fenced=False):
        yield


def persistent_selection(collection):
    """Return the connection coordinates for a managed native collection."""
    if isinstance(collection, ChromaSelection):
        return {
            "path": collection.path,
            "requested_path": collection.requested_path,
            "name": collection.name,
            "tenant": collection.tenant,
            "database": collection.database,
            "expected_id": collection.id,
            "expected_file_identity": collection.file_identity,
        }
    if not isinstance(collection, Collection):
        return None
    client = collection._client
    settings = client.get_settings()
    if not settings.is_persistent:
        return None
    tenant = collection.tenant
    database = collection.database
    return {
        "path": canonical_store_path(settings.persist_directory),
        "name": collection.name,
        "tenant": tenant,
        "database": database,
        "expected_id": str(collection.id),
        "expected_file_identity": _database_identity(
            Path(settings.persist_directory).resolve() / "chroma.sqlite3",
        ),
    }


def open_client(path, *, tenant=None, database=None, create_store=False):
    """Open a guarded writer while its caller holds the store lock."""
    import chromadb
    from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT
    from chromadb.errors import ChromaError

    selection = _read_selection(path) | {"tenant": tenant, "database": database}
    try:
        return _open_reader_client(selection)[0]
    except ChromaAccessError as error:
        if error.code != "missing_store" or not create_store:
            raise
    directory = Path(selection["path"])
    try:
        if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
            raise ChromaAccessError("corrupt")
        return chromadb.PersistentClient(
            path=selection["path"], settings=_local_settings(migrations="apply"),
            tenant=tenant or DEFAULT_TENANT, database=database or DEFAULT_DATABASE,
        )
    except PermissionError as error:
        raise ChromaAccessError("permission") from error
    except (ChromaError, OSError, ValueError) as error:
        raise ChromaAccessError("unavailable_store") from error


def _read_selection(path, name=None, expected_id=None, expected_file_identity=None):
    if isinstance(path, str) and not path.strip():
        raise ChromaAccessError("missing_store")
    try:
        requested_path = str(Path.cwd() / Path(path))
        resolved = canonical_store_path(requested_path)
    except PermissionError as error:
        raise ChromaAccessError("permission") from error
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ChromaAccessError("unavailable_store") from error
    return {
        "path": resolved, "requested_path": requested_path, "name": name, "expected_id": expected_id,
        "expected_file_identity": expected_file_identity,
    }


def open_existing_collection(path, name):
    """Open the exact existing collection without initializing or migrating a store."""
    selection = _read_selection(path, name)
    result = _run_operation("describe", selection)
    return _selection_descriptor(selection, result)


def open_writer_collection(path, name, embedding_model):
    """Initialize or select a writer in a fresh process under the store lock."""
    selection = _read_selection(path, name)
    result = _run_operation("open_writer", selection, embedding_model=embedding_model)
    return _selection_descriptor(selection, result)


def _selection_descriptor(selection, result):
    return ChromaSelection(
        path=selection["path"], name=selection["name"], id=result["id"], tenant=result["tenant"],
        database=result["database"], file_identity=tuple(result["file_identity"]),
        requested_path=selection["requested_path"],
    )


def list_existing_collections(path):
    """List names in an existing local store without opening any native handle here."""
    return _run_operation("list", _read_selection(path))


def validate_existing_collection(path, name, *, embedding_model, expected_id=None, expected_file_identity=None):
    """Check that the exact collection can be used before provider rewriting."""
    _validate_for_retrieval(_read_selection(path, name, expected_id, expected_file_identity), embedding_model)


def _database_identity(database):
    try:
        info = database.stat()
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ChromaAccessError("missing_store") from error
    except PermissionError as error:
        raise ChromaAccessError("permission") from error
    except (OSError, ValueError) as error:
        raise ChromaAccessError("unavailable_store") from error
    if not stat.S_ISREG(info.st_mode):
        raise ChromaAccessError("corrupt")
    return info.st_dev, info.st_ino


def _local_settings(*, migrations):
    from chromadb.config import Settings

    settings = Settings(
        migrations=migrations, anonymized_telemetry=False,
        allow_reset=False, chroma_otel_granularity="none",
    )
    if settings.chroma_api_impl not in LOCAL_CHROMA_APIS:
        raise ChromaAccessError("unavailable_store")
    return settings


def _validate_schema(database, settings):
    from chromadb import __version__
    from chromadb.db.migrations import find_migrations

    migrations = files("chromadb.migrations")
    hash_algorithm = settings.migrations_hash_algorithm
    expected = {
        (entry["dir"], entry["version"]): (entry["hash"], entry["sql"])
        for directory in ("embeddings_queue", "metadb", "sysdb")
        for entry in find_migrations(migrations / directory, "sqlite", hash_algorithm)
    }
    native_only = (
        RUST_159_MIGRATIONS
        if __version__ == "1.5.9" and settings.chroma_api_impl == "chromadb.api.rust.RustBindingsAPI"
        else {}
    )
    try:
        with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True, timeout=1)) as connection:
            if hasattr(connection, "setlimit"):
                connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1024 * 1024)
            catalog = connection.execute(
                "SELECT dir, version, hash, sql FROM migrations LIMIT ?",
                (len(expected.keys() | native_only.keys()) + 1,),
            ).fetchall()
    except sqlite3.DatabaseError as error:
        sqlite_code = getattr(error, "sqlite_errorcode", 0) & 0xff
        if sqlite_code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            code = "busy"
        elif sqlite_code in (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_PERM, sqlite3.SQLITE_READONLY):
            code = "permission"
        elif sqlite_code == sqlite3.SQLITE_IOERR:
            code = "unavailable_store"
        else:
            code = "corrupt"
        raise ChromaAccessError(code) from error
    known = expected.keys() | native_only.keys()
    found = {(directory, version) for directory, version, _, _ in catalog}
    if not expected or found != known or len(catalog) != len(known):
        raise ChromaAccessError("incompatible")
    for directory, version, digest, sql in catalog:
        key = directory, version
        if key in expected:
            valid = (digest, sql) == expected[key]
        else:
            valid = (
                isinstance(sql, str)
                and hashlib.sha256(sql.encode()).hexdigest() == native_only[key]
                and hashlib.new(hash_algorithm, sql.encode()).hexdigest() == digest
            )
        if not valid:
            raise ChromaAccessError("incompatible")


def _check_store_alias(selection):
    requested_path = selection.get("requested_path")
    if requested_path is not None and _read_selection(requested_path)["path"] != selection["path"]:
        raise ChromaAccessError("changed")


def _open_reader_client(selection):
    import chromadb
    from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT
    from chromadb.errors import ChromaError

    _check_store_alias(selection)
    database = Path(selection["path"]) / "chroma.sqlite3"
    identity = _database_identity(database)
    expected = selection.get("expected_file_identity")
    if expected is not None and tuple(expected) != identity:
        raise ChromaAccessError("changed")
    try:
        settings = _local_settings(migrations="validate")
        _validate_schema(database, settings)
        if _database_identity(database) != identity:
            raise ChromaAccessError("changed")
        client = chromadb.PersistentClient(
            path=selection["path"], settings=settings,
            tenant=selection.get("tenant") or DEFAULT_TENANT,
            database=selection.get("database") or DEFAULT_DATABASE,
        )
        if _database_identity(database) != identity:
            raise ChromaAccessError("changed")
        _check_store_alias(selection)
    except PermissionError as error:
        raise ChromaAccessError("permission") from error
    except (ChromaError, OSError, ValueError) as error:
        raise ChromaAccessError("unavailable_store") from error
    return client, identity


def _reader_collection(selection):
    from chromadb.errors import ChromaError, NotFoundError

    client, identity = _open_reader_client(selection)
    try:
        collection = client.get_collection(selection["name"], embedding_function=None)
    except NotFoundError as error:
        code = "changed" if selection.get("expected_id") else "missing_collection"
        raise ChromaAccessError(code) from error
    except PermissionError as error:
        raise ChromaAccessError("permission") from error
    except (ChromaError, OSError, ValueError) as error:
        raise ChromaAccessError("unavailable_store") from error
    _check_selection(collection, selection.get("expected_id"), None)
    return collection, identity


def _open_selection(selection):
    return _reader_collection(selection)[0]


def open_selected_writer(selection):
    """Reopen the frozen destination while the writer owns the store lock."""
    return _open_selection(selection)


def _describe_collection(collection, identity):
    return {
        "id": str(collection.id), "tenant": collection.tenant,
        "database": collection.database, "file_identity": identity,
    }


def _initialize_writer(selection, embedding_model):
    from embedding_contract import open_collection_for_embedding_write

    with store_lock(selection["path"]):
        _check_store_alias(selection)
        client = open_client(selection["path"], create_store=True)
        identity = _database_identity(Path(selection["path"]) / "chroma.sqlite3")
        collection = open_collection_for_embedding_write(client, selection["name"], embedding_model)
        return _describe_collection(collection, identity)


def _list_collections(selection):
    from chromadb.errors import ChromaError

    with store_lock(selection["path"]):
        client, _ = _open_reader_client(selection)
        try:
            names = client.list_collections()
        except (ChromaError, OSError, ValueError) as error:
            raise ChromaAccessError("unavailable_store") from error
        return sorted(item if isinstance(item, str) else item.name for item in names)


def _read_collection(selection, action, **options):
    from chromadb.errors import ChromaError

    with store_lock(selection["path"]):
        collection, identity = _reader_collection(selection)
        if action == "describe":
            return _describe_collection(collection, identity)
        if action == "validate":
            return None
        try:
            if action == "ready":
                compatible = validate_embedding_compatibility(collection, options["embedding_model"])
                if not compatible or collection.count() == 0:
                    raise ChromaAccessError("empty_collection")
                return None
            return collection.count() if action == "count" else collection.get(**options)
        except EmbeddingContractError:
            raise
        except (ChromaError, OSError, ValueError) as error:
            raise ChromaAccessError("unavailable_store") from error


def _check_selection(collection, expected_id, embedding_model):
    if expected_id is not None and str(collection.id) != expected_id:
        raise ChromaAccessError("changed")
    return embedding_model is None or validate_embedding_compatibility(collection, embedding_model)


def _guarded_database(selection):
    """Run the reader guards and return the catalog path and file identity without a native client."""
    _check_store_alias(selection)
    database = Path(selection["path"]) / "chroma.sqlite3"
    identity = _database_identity(database)
    expected = selection.get("expected_file_identity")
    if expected is not None and tuple(expected) != identity:
        raise ChromaAccessError("changed")
    _validate_schema(database, _local_settings(migrations="validate"))
    if _database_identity(database) != identity:
        raise ChromaAccessError("changed")
    return database, identity


def _open_catalog(selection):
    """Open the read-only catalog after the same guards as a native reader."""
    database, identity = _guarded_database(selection)
    return lexical.Catalog.open(database, identity)


def _catalog_facts(selection):
    """Return the collection UUID, typed metadata and record count as the native guards see them."""
    from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT

    with _open_catalog(selection) as catalog:
        collection_id = catalog.collection_id(
            selection["name"], selection.get("tenant") or DEFAULT_TENANT,
            selection.get("database") or DEFAULT_DATABASE,
        )
        if collection_id is None:
            raise ChromaAccessError("changed" if selection.get("expected_id") else "missing_collection")
        if selection.get("expected_id") is not None and collection_id != selection["expected_id"]:
            raise ChromaAccessError("changed")
        return collection_id, catalog.metadata(collection_id), catalog.count(collection_id)


def _catalog_failure(error):
    """Keep the existing busy code; any other catalog failure selects the native path."""
    if error.reason == "busy":
        raise ChromaAccessError("busy") from error


def _validate_for_retrieval(selection, embedding_model):
    """Reject an unusable collection before any provider call without opening a native client.

    The catalog answers in-process. An empty collection, an unreadable catalog
    or a layout this adapter does not know uses the native operation instead.
    """
    try:
        with store_lock(selection["path"]):
            _collection_id, metadata, count = _catalog_facts(selection)
        if count and validate_embedding_compatibility(
            SimpleNamespace(metadata=metadata, count=lambda: count), embedding_model
        ):
            return
    except lexical.LexicalIndexError as error:
        _catalog_failure(error)
    _run_operation("ready", selection, embedding_model=embedding_model)


def _native_inspect(selection, embedding_model):
    with store_lock(selection["path"]):
        collection = _open_selection(selection)
        if not _check_selection(collection, selection.get("expected_id"), embedding_model):
            return None
        if collection.count() == 0:
            return None
        return str(collection.id)


def _inspect(selection, embedding_model, native=None):
    """Validate before any provider call, in-process when the catalog can answer.

    ``native`` runs the previous path and takes the store lock itself; it is
    called only after this function has released the lock. An empty collection
    is always confirmed natively.
    """
    if native is None:
        def native():
            return _native_inspect(selection, embedding_model)
    try:
        with store_lock(selection["path"]):
            collection_id, metadata, count = _catalog_facts(selection)
        if count:
            if embedding_model is None or validate_embedding_compatibility(
                SimpleNamespace(metadata=metadata, count=lambda: count), embedding_model
            ):
                return collection_id
            return None
    except lexical.LexicalIndexError as error:
        _catalog_failure(error)
    return native()


def _capture_selection(selection, embedding_model, options):
    """Capture in this process, which has not opened the vector index before now."""
    stamp = _ensure_lexical(selection) if _needs_index(options) else None
    for _ in range(MAX_CAPTURE_ATTEMPTS):
        result = _capture_once(selection, embedding_model, options, stamp)
        if result is not _RETRY:
            return result
        stamp = _ensure_lexical(selection)
    raise RetrievalError("The Chroma store kept changing during retrieval.")


def _needs_index(options):
    """The persistent index serves the lexical leg and the GUI text filter, nothing else."""
    return bool(options.get("filter_text")) or (
        options.get("lexical_weight", 1) > 0 and bool(_fts_query(options["query"]))
    )


@lru_cache(maxsize=1)
def _layout_key():
    """Name the runtime and catalog layout that a direct-read confirmation applies to."""
    import chromadb
    from chromadb.db.migrations import find_migrations

    migrations = files("chromadb.migrations")
    algorithm = _local_settings(migrations="validate").migrations_hash_algorithm
    catalog = sorted(
        (directory, entry["version"], entry["hash"])
        for directory in ("embeddings_queue", "metadb", "sysdb")
        for entry in find_migrations(migrations / directory, "sqlite", algorithm)
    )
    digest = hashlib.sha256(json.dumps([catalog, sorted(RUST_159_MIGRATIONS.items())]).encode("utf-8")).hexdigest()
    return "|".join((
        "chroma-lexical-index", str(lexical.SCHEMA_VERSION), chromadb.__version__, sqlite3.sqlite_version, digest,
    ))


def _lexical_scope(selection):
    """Return the index directory and the marker scope: this layout in this store file."""
    _database, identity = _guarded_database(selection)
    directory = lexical.store_directory(state_root(), selection["path"])
    return directory, json.dumps([_layout_key(), list(identity)])


def _lexical_error(error, selection=None, *, lock_held=False):
    """Return the retrieval error for an index failure, or None when the catalog cannot serve the store."""
    if error.reason == "layout":
        if lock_held:
            directory, scope = _lexical_scope(selection)
            lexical.reject(directory, NO_CATALOG, scope)
        else:
            # ``ensure`` normally reports this after releasing its lock.  Do
            # not write the marker in an unfenced window: a pending ingestion
            # record must fence cache setup and invalidation alike.
            with store_lock(selection["path"]):
                directory, scope = _lexical_scope(selection)
                lexical.reject(directory, NO_CATALOG, scope)
        return None
    messages = {
        "oversized": "A Chroma chunk exceeds the lexical text limit.",
        "duplicate": "Chroma returned a duplicate eligible chunk ID.",
        "limit": "The Chroma lexical index exceeds its size limit.",
        "changed": "The Chroma store kept changing during retrieval.",
    }
    if error.reason in messages:
        return RetrievalError(messages[error.reason])
    if error.reason == "busy":
        return ChromaAccessError("busy")
    if error.reason == "budget":
        return ChromaAccessError("chroma_search_timeout")
    if error.reason == "missing":
        return ChromaAccessError("changed" if selection.get("expected_id") else "missing_collection")
    return RetrievalError("The Chroma lexical index could not be created or read.")


def _ensure_lexical(selection):
    """Return a verified index stamp for the selection, or None when the catalog cannot serve it."""
    # Scope derivation reads the native catalog and marker() may remove a
    # stale marker.  Both must happen after the shared pending-recovery fence.
    with store_lock(selection["path"]):
        directory, scope = _lexical_scope(selection)
        if lexical.marker(directory, NO_CATALOG, scope):
            return None
    from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT

    deadline = time.monotonic() + lexical.BUILD_SECONDS

    def fallback_rows():
        for page in _pages(_open_selection(selection), None, deadline):
            for chunk_id, document, _metadata in page:
                yield chunk_id, document or ""

    try:
        return lexical.ensure(
            directory, selection["path"], selection["name"],
            selection.get("tenant") or DEFAULT_TENANT, selection.get("database") or DEFAULT_DATABASE,
            catalog=lambda: _open_catalog(selection), lock=lambda: store_lock(selection["path"]),
            native=lambda: _open_selection(selection), fallback_rows=fallback_rows,
            max_chunk_bytes=MAX_CHUNK_BYTES, max_index_bytes=MAX_INDEX_BYTES, layout_key=scope,
        )
    except lexical.LexicalIndexError as error:
        problem = _lexical_error(error, selection)
        if problem is None:
            return None
        raise problem from error


def _capture_once(selection, embedding_model, options, stamp):
    """One lock hold: native open, guards, revision, candidates, hydration and a closing revision check."""
    with store_lock(selection["path"]):
        collection = _open_selection(selection)
        compatible = _check_selection(collection, selection.get("expected_id"), embedding_model)
        if stamp is None:
            if not compatible or collection.count() == 0:
                return []
            return capture(collection, **options)
        # Emptiness is decided natively, never from the catalog alone.
        if not compatible:
            return []
        if stamp.revision[0] == 0:
            if collection.count():
                lexical.reject(stamp.path.parent, NO_CATALOG, _lexical_scope(selection)[1])
                lexical.discard(stamp.path)
                return capture(collection, **options)
            return []
        try:
            with _open_catalog(selection) as catalog:
                if not lexical.current(stamp, catalog):
                    return _RETRY
                index = lexical.LexicalIndex.open(stamp.path)
                mismatch = False
                try:
                    try:
                        rows = capture(collection, persistent=index, catalog=catalog, **options)
                    except _CandidateUnavailable:
                        # A native writer may delete a candidate after ranks
                        # were computed.  Retry only when the existing closing
                        # coherency check proves that race; other capture
                        # errors remain deterministic.
                        if not lexical.current(stamp, catalog):
                            return _RETRY
                        raise
                    except _HydratedDocumentMismatch:
                        # A stable disagreement means direct catalog reads are
                        # not trustworthy for this layout.  If the source
                        # moved during hydration, retry the snapshot without
                        # rejecting a layout that may still be valid.
                        if not lexical.current(stamp, catalog):
                            return _RETRY
                        mismatch = True
                finally:
                    index.close()
                if mismatch:
                    # The hydrated native text is the evidence. The index is not.
                    lexical.reject(stamp.path.parent, NO_DIRECT_READ, _lexical_scope(selection)[1])
                    lexical.discard(stamp.path)
                    return _RETRY
                if not lexical.current(stamp, catalog):
                    return _RETRY
                return rows
        except lexical.LexicalIndexError as error:
            if error.reason == "corrupt":
                lexical.discard(stamp.path)
                return _RETRY
            problem = _lexical_error(error, selection, lock_held=True)
            raise (problem or RetrievalError("The Chroma lexical index could not be created or read.")) from error


def _run_operation(operation, selection, **arguments):
    payload = json.dumps({"operation": operation, "selection": selection, **arguments})
    try:
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve())],
            input=payload, capture_output=True, encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=CAPTURE_PROCESS_TIMEOUT,
        )
    except subprocess.TimeoutExpired as error:
        raise ChromaAccessError("busy") from error
    except OSError as error:
        raise ChromaAccessError("unavailable_store") from error
    if child.returncode:
        raise ChromaAccessError("unavailable_store")
    try:
        response = json.loads(child.stdout)
    except ValueError as error:
        raise ChromaAccessError("unavailable_store") from error
    if isinstance(response, dict):
        code = response.get("access_code")
        if isinstance(code, str) and code in ChromaAccessError.MESSAGES:
            raise ChromaAccessError(code)
        ingest_code = response.get("ingest_code")
        if operation in _INGEST_OPERATIONS and isinstance(ingest_code, str):
            from ingest_documents import IngestError

            raise IngestError(ingest_code)
        message = response.get("error")
        if isinstance(message, str):
            error_type = EmbeddingContractError if response.get("contract") else RetrievalError
            raise error_type(message)
        if "result" in response:
            return response["result"]
    raise ChromaAccessError("unavailable_store")


def search_path_in_worker(
    path, name, query, *, embedding_model=None, embed=None,
    expected_id=None, expected_file_identity=None, **options,
):
    """Search from a fresh operation process that has never opened the vector index."""
    vector_enabled = options.get("vector_weight", 0) > 0
    if vector_enabled and embedding_model is None:
        raise EmbeddingContractError("A valid embedding_model is required.")
    selection = _read_selection(path, name, expected_id, expected_file_identity)
    collection_id = _inspect(selection, embedding_model)
    if collection_id is None:
        return []
    selection["expected_id"] = collection_id
    options["embedding"] = embed() if vector_enabled else None
    return _capture_selection(selection, embedding_model, {"query": query, **options})


def self_test_query(path, name, embedding_model, expected_id, embed, top_k, include, *, expected_file_identity=None):
    if embedding_model is None:
        raise EmbeddingContractError("A valid embedding_model is required.")
    selection = _read_selection(path, name, expected_id, expected_file_identity)
    collection_id = _inspect(selection, embedding_model)
    if collection_id is None:
        empty = dict.fromkeys(["documents", "metadatas", "distances", "embeddings", "uris", "data"])
        empty.update({field: [[]] for field in include if field in empty})
        return {**empty, "ids": [[]], "included": include}
    embedding = embed()
    with store_lock(selection["path"]):
        collection = _open_selection(selection)
        if _check_selection(collection, collection_id, embedding_model):
            result = collection.query(query_embeddings=[embedding], n_results=top_k, include=include)
            return {**result, "collection_id": collection_id}
        raise EmbeddingContractError("The collection lost its embedding_model during retrieval.")


def search_collection(collection, query, *, embedding_model=None, embed=None, **options):
    """Use a fresh native index for persistent Chroma and support injected collections."""
    selection = persistent_selection(collection)
    vector_enabled = options.get("vector_weight", 0) > 0
    if vector_enabled and embedding_model is None:
        raise EmbeddingContractError("A valid embedding_model is required.")
    if selection:
        return _search_persistent(selection, query, embedding_model, embed, options)
    if not _check_selection(collection, None, embedding_model) or collection.count() == 0:
        return []
    options["embedding"] = embed() if vector_enabled else None
    if not _check_selection(collection, None, embedding_model):
        return []
    return capture(collection, query, **options)


def search_store(
    path, name, query, *, embedding_model=None, embed=None,
    expected_id=None, expected_file_identity=None, **options,
):
    """Read a persisted collection from a long-lived caller without opening a native index there."""
    selection = _read_selection(path, name, expected_id, expected_file_identity)
    return _search_persistent(selection, query, embedding_model, embed, options)


def _search_persistent(selection, query, embedding_model, embed, options):
    embedding = None
    if options.get("vector_weight", 0) > 0:
        if embedding_model is None:
            raise EmbeddingContractError("A valid embedding_model is required.")
        current_id = _inspect(
            selection, embedding_model,
            native=lambda: _run_operation("inspect", selection, embedding_model=embedding_model),
        )
        if current_id is None:
            return []
        selection = {**selection, "expected_id": current_id}
        embedding = embed()
    return _run_operation(
        "capture", selection, embedding_model=embedding_model,
        options={**options, "query": query, "embedding": embedding},
    )


def distance_key(value, *, descending=False):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return (False, -value if descending else value)
    return (True, 0)


def matches_filter(metadata, document, filter_text):
    filename = str((metadata or {}).get("file_name") or "")
    return filter_text in f"{filename} {document or ''}".casefold()


def _fts_query(text):
    terms = sorted(set(re.findall(r"[^\W_]+", text.lower())))
    if len(terms) > 256 or sum(map(len, terms)) > 8192:
        raise RetrievalError("The lexical search exceeds the query term limit.")
    return " OR ".join(f'"{term}"' for term in terms)


@contextmanager
def _lexical_index(enabled):
    if not enabled:
        yield None
        return
    try:
        with TemporaryDirectory(prefix="easy-rag-bm25-") as directory:
            connection = sqlite3.connect(Path(directory) / "lexical.sqlite")
            try:
                connection.execute("PRAGMA cache_size = -4096")
                connection.execute("PRAGMA temp_store = FILE")
                connection.execute("PRAGMA journal_mode = OFF")
                page_size = connection.execute("PRAGMA page_size").fetchone()[0]
                connection.execute(f"PRAGMA max_page_count = {MAX_INDEX_BYTES // page_size}")
                connection.execute("CREATE TABLE seen (chunk_id TEXT PRIMARY KEY) WITHOUT ROWID")
                connection.execute(
                    "CREATE VIRTUAL TABLE evidence USING fts5(chunk_id UNINDEXED, document, tokenize='unicode61')"
                )
                yield connection
            finally:
                connection.close()
    except sqlite3.Error as error:
        raise RetrievalError(f"Could not build or search the bounded SQLite FTS5 index: {error}") from error


def _check_time(deadline):
    if time.monotonic() > deadline:
        raise ChromaAccessError("chroma_search_timeout")


def _check_chunk_id(chunk_id):
    if not isinstance(chunk_id, str) or not chunk_id:
        raise RetrievalError("Chroma returned an invalid chunk ID.")


def _evidence_bytes(chunk_id, document, metadata):
    document_bytes = len(document.encode("utf-8"))
    if document_bytes > MAX_CHUNK_BYTES:
        raise RetrievalError("A Chroma chunk exceeds the lexical text limit.")
    return document_bytes + len(chunk_id.encode("utf-8")) + len(
        json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    )


def _vector_hits(collection, embedding, window):
    result = collection.query(
        query_embeddings=[embedding], n_results=window, include=["distances"],
    )
    hits = {}
    for chunk_id, distance in zip(result["ids"][0], result["distances"][0], strict=True):
        _check_chunk_id(chunk_id)
        if chunk_id in hits:
            raise RetrievalError("Chroma returned a duplicate vector chunk ID.")
        hits[chunk_id] = None if distance_key(distance)[0] else distance
    return hits


def _filtered_vector_hits(collection, embedding, ids, deadline):
    """Rank the eligible IDs Chroma returns even when its filtered ANN omits them."""
    config = collection.configuration or {}
    config = config.get("hnsw") or config.get("spann") or {}
    space = config.get("space") or (collection.metadata or {}).get("hnsw:space", "l2")
    if space not in {"l2", "cosine", "ip"}:
        raise RetrievalError(f"Unsupported Chroma distance metric: {space}.")
    query = np.asarray(embedding, dtype=np.float64)
    if query.ndim != 1 or not np.isfinite(query).all():
        raise RetrievalError("The Chroma query vector is invalid.")
    hits = {}
    for offset in range(0, len(ids), 32):
        _check_time(deadline)
        batch = ids[offset:offset + 32]
        page = collection.get(ids=batch, include=["embeddings"])
        if len(page["ids"]) != len(batch) or set(page["ids"]) != set(batch):
            raise _CandidateUnavailable("Chroma returned incomplete embeddings for filtered evidence.")
        vectors = np.asarray(page["embeddings"], dtype=np.float64)
        if vectors.shape != (len(batch), len(query)) or not np.isfinite(vectors).all():
            raise RetrievalError("The stored Chroma vectors do not match the query dimension.")
        if space == "l2":
            difference = vectors - query
            distances = np.einsum("ij,ij->i", difference, difference)
        elif space == "ip":
            distances = 1.0 - vectors @ query
        else:
            norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
            similarity = np.divide(
                vectors @ query, norms, out=np.zeros(len(batch)), where=norms > 0,
            )
            distances = 1.0 - np.clip(similarity, -1.0, 1.0)
        hits.update(zip(page["ids"], map(float, distances), strict=True))
    return hits


def _ordered_distances(distances):
    return sorted(distances, key=lambda key: (distance_key(distances[key]), key))


def _pages(collection, where, deadline):
    options = {"where": where} if where is not None else {}
    offset = 0
    while True:
        _check_time(deadline)
        page = collection.get(
            limit=PAGE_SIZE, offset=offset, include=["documents", "metadatas"], **options
        )
        ids = page["ids"]
        if len(ids) > PAGE_SIZE:
            raise RetrievalError("Chroma exceeded the requested page limit.")
        yield zip(ids, page["documents"], page["metadatas"], strict=True)
        if len(ids) < PAGE_SIZE:
            return
        offset += len(ids)


def _candidate_ranks(
    collection, query, embedding, window, lexical_weight, where, filter_text, deadline,
    persistent=None, catalog=None,
):
    match = _fts_query(query) if lexical_weight > 0 else ""
    filtered = bool(filter_text) or where is not None
    vectors = {}
    if embedding is not None and not filtered:
        vectors = _vector_hits(collection, embedding, window)
    if persistent is not None:
        return _indexed_candidates(
            collection, persistent, catalog, match, embedding, window, where, filter_text, deadline, vectors,
        )
    with _lexical_index(bool(match)) as index:
        if (filtered and embedding is not None) or index is not None:
            for page in _pages(collection, where, deadline):
                eligible_ids = []
                for chunk_id, document, metadata in page:
                    _check_chunk_id(chunk_id)
                    document = document or ""
                    if filter_text and not matches_filter(metadata, document, filter_text):
                        continue
                    if index is not None:
                        _evidence_bytes(chunk_id, document, metadata or {})
                        index.execute("INSERT INTO seen VALUES (?)", (chunk_id,))
                        index.execute("INSERT INTO evidence VALUES (?, ?)", (chunk_id, document))
                    eligible_ids.append(chunk_id)
                if filtered and embedding is not None and eligible_ids:
                    if len(set(eligible_ids)) != len(eligible_ids):
                        raise RetrievalError("Chroma returned a duplicate eligible chunk ID.")
                    vectors.update(_filtered_vector_hits(collection, embedding, eligible_ids, deadline))
                    vectors = {key: vectors[key] for key in _ordered_distances(vectors)[:window]}
        _check_time(deadline)
        lexical = {}
        if index is not None:
            lexical = {
                key: -score for key, score in index.execute(
                    "SELECT chunk_id, bm25(evidence) AS score FROM evidence "
                    "WHERE evidence MATCH ? ORDER BY score, chunk_id LIMIT ?", (match, window)
                )
            }
        _check_time(deadline)
    return vectors, lexical


def _where_ids(collection, where, total, deadline):
    """Enumerate the IDs a metadata predicate admits, through Chroma's own where evaluation."""
    if total <= WHERE_UNPAGED_ROWS:
        _check_time(deadline)
        return collection.get(where=where, include=[])["ids"]

    def paged():
        offset = 0
        while True:
            _check_time(deadline)
            page = collection.get(limit=PAGE_SIZE * 16, offset=offset, where=where, include=[])
            yield from page["ids"]
            if len(page["ids"]) < PAGE_SIZE * 16:
                return
            offset += len(page["ids"])
    return paged()


def _native_file_names(collection, where, deadline):
    """Read the native ``file_name`` metadata value of every record the predicate admits."""
    names, offset = {}, 0
    while True:
        _check_time(deadline)
        page = collection.get(limit=PAGE_SIZE, offset=offset, where=where, include=["metadatas"])
        names.update(zip(page["ids"], [(meta or {}).get("file_name") for meta in page["metadatas"]], strict=True))
        if len(page["ids"]) < PAGE_SIZE:
            return names
        offset += len(page["ids"])


def _indexed_candidates(collection, persistent, catalog, match, embedding, window, where, filter_text, deadline, vectors):
    """Read the lexical leg from the persistent index with the reference's filtered scope."""
    if not (filter_text or where is not None):
        if match and persistent.oversized:
            raise RetrievalError("A Chroma chunk exceeds the lexical text limit.")
        return vectors, (persistent.search(match, window) if match else {})
    where_ids = None
    if where is not None:
        where_ids = set(_where_ids(collection, where, persistent.count, deadline))
        if not where_ids:
            return vectors, {}
    file_names = None
    if filter_text:
        if catalog is not None:
            try:
                file_names = catalog.file_names(str(collection.id))
            except lexical.LexicalIndexError:
                file_names = None
        if file_names is None:
            file_names = _native_file_names(collection, where, deadline)
    # The reference refuses an oversized chunk while it indexes the eligible scope.
    eligible_ids = list(lexical.eligible(
        persistent, filter_text, file_names, where_ids, matches_filter, MAX_CHUNK_BYTES if match else None,
    ))
    if embedding is not None and eligible_ids:
        if len(set(eligible_ids)) != len(eligible_ids):
            raise RetrievalError("Chroma returned a duplicate eligible chunk ID.")
        vectors.update(_filtered_vector_hits(collection, embedding, eligible_ids, deadline))
        vectors = {key: vectors[key] for key in _ordered_distances(vectors)[:window]}
    ranks = {}
    if match and eligible_ids:
        # BM25 statistics stay inside the eligible scope, as in the reference.
        with _lexical_index(True) as request_index:
            request_index.executemany("INSERT INTO seen VALUES (?)", ((key,) for key in eligible_ids))
            request_index.executemany("INSERT INTO evidence VALUES (?, ?)", persistent.documents(eligible_ids))
            ranks = {
                key: -score for key, score in request_index.execute(
                    "SELECT chunk_id, bm25(evidence) AS score FROM evidence "
                    "WHERE evidence MATCH ? ORDER BY score, chunk_id LIMIT ?", (match, window),
                )
            }
    return vectors, ranks


def _hydrate(collection, vectors, lexical, include_embeddings, deadline, persistent=None):
    requested = list(dict.fromkeys([*vectors, *lexical]))
    collection_id = str(collection.id)
    evidence = {}
    remaining = MAX_EVIDENCE_BYTES
    for offset in range(0, len(requested), 32):
        _check_time(deadline)
        keys = requested[offset:offset + 32]
        for vector_group in (True, False) if include_embeddings else (False,):
            if include_embeddings:
                group = [key for key in keys if (key in vectors) == vector_group]
            else:
                group = keys
            if not group:
                continue
            include = ["documents", "metadatas"] + (["embeddings"] if vector_group else [])
            values = collection.get(ids=group, include=include)
            embeddings = values["embeddings"] if vector_group else [None] * len(values["ids"])
            for key, doc, meta, vector in zip(
                values["ids"], values["documents"], values["metadatas"], embeddings, strict=True
            ):
                if key in evidence or key not in group:
                    raise _CandidateUnavailable("Chroma returned unexpected evidence IDs.")
                doc, meta = doc or "", meta or {}
                remaining -= _evidence_bytes(key, doc, meta)
                if vector is not None:
                    remaining -= 16 * len(vector)
                if remaining < 0:
                    raise RetrievalError("The Chroma candidates exceed the evidence size limit.")
                evidence[key] = {
                    "collection_id": collection_id, "chunk_id": key, "document": doc,
                    "meta": meta, "distance": vectors.get(key),
                }
                if vector is not None:
                    evidence[key]["embedding"] = list(map(float, vector))
                if key in lexical:
                    evidence[key]["bm25_score"] = lexical[key]
            if persistent is not None:
                native_documents = {
                    key: evidence[key]["document"] for key in values["ids"]
                }
                seen = set()
                for key, indexed_document in persistent.documents(native_documents):
                    if key not in native_documents or native_documents[key] != indexed_document:
                        raise _HydratedDocumentMismatch(
                            "The persistent lexical index disagrees with Chroma documents."
                        )
                    seen.add(key)
                if seen != set(native_documents):
                    raise _HydratedDocumentMismatch(
                        "The persistent lexical index is missing a hydrated Chroma document."
                    )
    if len(evidence) != len(requested):
        raise _CandidateUnavailable("Chroma returned incomplete evidence for the captured candidate IDs.")
    _check_time(deadline)
    return evidence


def search_keywords(rewritten, synonyms):
    words = set(re.findall(r"[^\W_]+", rewritten.casefold()))
    words.difference_update("is a an and the of in on at by with for to from".split())
    for key, variants in synonyms.items():
        words.add(key.casefold())
        for values in (variants.values() if isinstance(variants, dict) else [variants]):
            if isinstance(values, list):
                words.update(value.casefold() for value in values if isinstance(value, str) and value)
    return sorted(words)


def _boost(ranked, words, phrase, keyword_weight, phrase_weight, scale=1):
    if not ranked or (keyword_weight <= 0 and phrase_weight <= 0):
        return
    keyword_patterns = [re.compile(rf"\b{re.escape(word)}\b") for word in words]
    counts = []
    for row in ranked:
        doc = row["document"].casefold()
        normalized = re.sub(r"(?<=\w)-\s*(?=\w)", "", doc)
        keywords = sum(sum(1 for _ in pattern.finditer(normalized)) for pattern in keyword_patterns)
        counts.append((keywords, doc.count(phrase) if phrase else 0))
    max_keywords = max(count[0] for count in counts) or 1
    max_phrase = max(count[1] for count in counts) or 1
    for row, (keyword_count, phrase_count) in zip(ranked, counts):
        magnitude = (keyword_weight * keyword_count / max_keywords
                     + phrase_weight * phrase_count / max_phrase)
        row["final_score"] += magnitude * scale
    ranked.sort(key=lambda row: (-row["final_score"], row["collection_id"], row["chunk_id"]))


def _source_group(row):
    meta = row["meta"]
    path = meta.get("file_path") or meta.get("file_name")
    if isinstance(path, str) and (meta.get("file_path") or "/" in path or "\\" in path):
        return row["collection_id"], "path", os.path.normcase(path)
    return row["collection_id"], "chunk", row["chunk_id"]


def _select(ranked, top_k, additional, diversity, deadline):
    selected = ranked[:top_k]
    if not additional or not ranked[top_k:]:
        return selected
    seen = {_source_group(row) for row in selected}
    remaining = [(row, _source_group(row)) for row in ranked[top_k:]]
    vectors = {
        row["chunk_id"]: np.asarray(row["embedding"])
        for row in ranked if row.get("embedding") is not None
    }
    highest_similarity = {}

    def compare_to(chosen):
        vector = vectors.get(chosen["chunk_id"])
        if vector is None:
            return
        for row, group in remaining:
            chunk = row["chunk_id"]
            if chunk in vectors and group not in seen:
                similarity = float(np.dot(vector, vectors[chunk]))
                highest_similarity[chunk] = max(
                    highest_similarity.get(chunk, -math.inf), similarity,
                )

    def score(row):
        chunk = row["chunk_id"]
        if chunk not in vectors:
            return row["final_score"]
        return diversity * row["final_score"] - (1 - diversity) * highest_similarity.get(chunk, 0)

    for row in selected:
        _check_time(deadline)
        compare_to(row)
    for _ in range(additional):
        _check_time(deadline)
        eligible = ((row, group) for row, group in remaining if group not in seen)
        best = max(eligible, key=lambda item: score(item[0]), default=None)
        if best is None:
            break
        row, group = best
        seen.add(group)
        selected.append(row)
        compare_to(row)
    return selected


def capture(
    collection, query, *, embedding=None, vector_weight=0, lexical_weight=1, where=None,
    filter_text="", top_k=5, additional=0, diversity=0.5, keyword_weight=0,
    phrase_weight=0, words=(), phrase="", exact_window=False, persistent=None, catalog=None,
    fusion="relative",
):
    """Capture and rank one collection snapshot under the caller's store lock.

    Without ``persistent`` a request-scoped index is built for this capture.
    That path is the reference for every caller that injects a collection.
    With ``persistent`` only candidate retrieval changes: the lexical leg
    reads the persistent index and ``catalog`` supplies file names for a filter.

    ``fusion`` selects how the two legs are combined: ``relative`` scales each
    leg's scores to the unit interval and ``rrf`` keeps the earlier
    reciprocal-rank fusion for comparison.
    """
    if top_k <= 0 or top_k + additional > 1000 or additional < 0:
        raise RetrievalError("The requested Chroma candidate limit is outside 1–1,000.")
    if not 0 <= diversity <= 1:
        raise RetrievalError("Chroma search diversity must be between zero and one.")
    if fusion not in FUSION_METHODS:
        raise RetrievalError("The Chroma search fusion is unknown.")
    if any(not math.isfinite(weight) or weight < 0 for weight in (
        vector_weight, lexical_weight, keyword_weight, phrase_weight
    )):
        raise RetrievalError("Chroma search weights must be finite and non-negative.")
    if vector_weight > 0 and embedding is None:
        raise RetrievalError("The embedding provider returned no query vector.")
    deadline = time.monotonic() + CAPTURE_SECONDS
    window = top_k if exact_window else max(50, top_k + additional)
    vectors, lexical = _candidate_ranks(
        collection, query, embedding, window, lexical_weight, where,
        filter_text.strip().casefold(), deadline, persistent, catalog,
    )
    evidence = _hydrate(collection, vectors, lexical, bool(additional), deadline, persistent=persistent)
    ranked = fuse_candidates(
        (evidence[key] for key in _ordered_distances(vectors)),
        (evidence[key] for key in lexical),
        vector_weight=vector_weight, lexical_weight=lexical_weight, method=fusion,
    )
    _boost(ranked, words, phrase.casefold(), keyword_weight, phrase_weight, boost_scale(fusion))
    selected = _select(ranked, top_k, additional, diversity, deadline)
    _check_time(deadline)
    return selected


def _missing_ids(collection, keys):
    present = set()
    for start in range(0, len(keys), PAGE_SIZE):
        present.update(collection.get(ids=keys[start:start + PAGE_SIZE], include=[])["ids"])
    return [key for key in keys if key not in present]


def _watcher_write(selection, embedding_model, ids, values=None):
    with store_lock(selection["path"]):
        collection = _open_selection(selection)
        validate_embedding_compatibility(collection, embedding_model, for_write=True)
        missing = _missing_ids(collection, ids)
        if values is not None and missing:
            missing_set = set(missing)
            keep = [index for index, key in enumerate(ids) if key in missing_set]
            collection.add(ids=missing, **{
                name: [items[index] for index in keep] for name, items in values.items()
            })
        return missing


def watcher_chunks(selection, embedding_model, ids, values=None):
    """Check missing IDs or add the still-missing chunks through a fresh writer."""
    return _run_operation(
        "watcher_write", selection, embedding_model=embedding_model, ids=ids, values=values,
    )


def _main():
    request = json.load(sys.stdin)
    operation = request.pop("operation")
    selection = request.pop("selection")
    operations = {
        "inspect": _inspect, "capture": _capture_selection, "watcher_write": _watcher_write,
        "list": _list_collections, "open_writer": _initialize_writer,
    }
    try:
        if operation in _INGEST_OPERATIONS:
            # Keep ingestion's native protocol in its own module.  Import it
            # only in the child branch: the long-lived retrieval process must
            # not import the writer or create a circular import during normal
            # reads. The native child uses the named module's error classes.
            from chroma_hybrid_retrieval import (
                ChromaAccessError as IngestChromaAccessError,
                RetrievalError as IngestRetrievalError,
            )
            from chroma_ingest_native import native_operation
            from ingest_documents import IngestError

            try:
                result = native_operation(operation, selection, **request)
            except IngestError as error:
                response = {"ingest_code": error.code}
            except IngestChromaAccessError as error:
                response = {"access_code": error.code}
            except IngestRetrievalError as error:
                response = {"error": str(error), "contract": False}
            else:
                response = {"result": result}
        elif operation in {"describe", "validate", "ready", "count", "get"}:
            result = _read_collection(selection, operation, **request)
            response = {"result": result}
        else:
            result = operations[operation](selection, **request)
            response = {"result": result}
    except ChromaAccessError as error:
        response = {"access_code": error.code}
    except (RetrievalError, EmbeddingContractError) as error:
        response = {"error": str(error), "contract": isinstance(error, EmbeddingContractError)}
    except PermissionError:
        response = {"access_code": "permission"}
    except Exception:
        response = {"access_code": "unavailable_store"}
    print(json.dumps(response, ensure_ascii=False))


if __name__ == "__main__":
    _main()
